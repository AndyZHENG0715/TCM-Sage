"""Standard-library, offline regression tests for release_limits; no app imports."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from release_limits import Admission, GateError, ReleaseGate
from turso_ledger import (
    InMemoryTursoTransport,
    TursoGeminiLedger,
    TursoHttpClient,
    TursoLedgerError,
    normalize_turso_http_url,
)

SECRET = "test-access-code-only"
HASH = hashlib.sha256(SECRET.encode()).hexdigest()
AUTH = "Bearer " + SECRET
IP = "198.51.100.23"


class GateTests(unittest.TestCase):
    def setUp(self):
        test_root = Path(__file__).resolve().parents[1] / "vectorstore/release-limit-tests"
        test_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=test_root)
        self.path = Path(self.temp.name) / "quota.sqlite"
        self.now = datetime(2026, 10, 24, tzinfo=timezone.utc).timestamp()

    def tearDown(self):
        resolved = Path(self.temp.name).resolve()
        expected_root = Path(__file__).resolve().parents[1] / "vectorstore/release-limit-tests"
        self.assertEqual(resolved.parent, expected_root.resolve())
        self.temp.cleanup()

    def gate(self, **limits):
        # Default test gate has durable Gemini spend enabled so coded admissions
        # exercise the Google path unless a test deliberately disables it.
        return ReleaseGate(
            self.path, HASH, enabled=True, limits=limits, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=ReleaseGate.cents_to_nanos(1000), google_key_present=True)

    def ephemeral_gate(self, **limits):
        return ReleaseGate(self.path, HASH, enabled=True, limits=limits, clock=lambda: self.now)


    def denied(self, gate, status=429, auth=AUTH, ip=IP):
        with self.assertRaises(GateError) as error:
            gate.acquire(auth, ip)
        self.assertEqual(error.exception.status_code, status)
        self.assertNotIn(SECRET, str(error.exception))
        self.assertNotIn(IP, str(error.exception))

    def count(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT COUNT(*) FROM admissions").fetchone()[0]

    def test_guest_and_invalid_code_use_separate_paths(self):
        gate = self.gate()
        self.denied(gate, 401, "Bearer incorrect")
        self.assertEqual(self.count(), 0)
        gate.acquire(None, IP).release()
        self.denied(self.gate(guest_ip_day=1), auth=None)
        self.denied(self.gate(guest_calls_day=5), auth=None, ip="other")
        gate.acquire(AUTH, IP).release()

    def test_guest_and_coded_quotas_are_isolated(self):
        # Guest admissions reserve three upstream calls and do not spend coded
        # global_day; coded admissions do not spend guest_calls_day.
        self.gate(guest_calls_day=3, global_day=1).acquire(None, IP).release()
        self.denied(self.gate(guest_calls_day=3, global_day=1), auth=None, ip="198.51.100.24")
        self.gate(guest_calls_day=3, global_day=1).acquire(AUTH, IP).release()
        self.denied(self.gate(guest_calls_day=3, global_day=1), ip="198.51.100.25")
        self.gate(guest_calls_day=6, global_day=1).acquire(None, "198.51.100.50").release()

    def test_blank_authorization_is_guest(self):
        self.gate().acquire("", IP).release()
        self.gate().acquire("   ", "198.51.100.24").release()
        with closing(sqlite3.connect(self.path)) as db:
            codes = {row[0] for row in db.execute("SELECT code FROM admissions")}
        self.assertEqual(codes, {"guest"})

    def test_provider_failure_keeps_charge_and_releases_concurrency(self):
        gate = self.gate()
        with self.assertRaises(RuntimeError):
            with gate.acquire(AUTH, IP):
                raise RuntimeError("mock provider failure")
        self.assertEqual(self.count(), 1)
        with gate.acquire(AUTH, IP):
            pass
        self.assertEqual(self.count(), 2)

    def test_minute_rate_survives_new_instance(self):
        gate = self.gate()
        gate.acquire(AUTH, IP).release()
        gate.acquire(AUTH, IP).release()
        self.denied(self.gate())
        self.now += 61
        self.gate().acquire(AUTH, IP).release()

    def test_single_code_concurrency_and_idempotent_release(self):
        gate = self.gate()
        lease = gate.acquire(AUTH, IP)
        self.denied(self.gate(), ip="198.51.100.24")
        lease.release()
        lease.release()
        self.gate().acquire(AUTH, IP).release()

    def test_atomic_competing_admissions(self):
        def reserve(_):
            try:
                return self.gate().acquire(AUTH, IP)
            except GateError:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, range(2)))
        leases = [result for result in results if result is not None]
        self.assertEqual(len(leases), 1)
        self.assertEqual(self.count(), 1)
        leases[0].release()

    def test_global_concurrency_across_distinct_codes(self):
        first = self.gate().acquire(AUTH, IP)
        second_secret = "other-test-code"
        third_secret = "third-test-code"
        shared = dict(enabled=True, clock=lambda: self.now, durable_ledger=True,
                      grant_cycle_id="pro-2026-12",
                      budget_nanos=ReleaseGate.cents_to_nanos(1000), google_key_present=True)
        second = ReleaseGate(self.path, hashlib.sha256(second_secret.encode()).hexdigest(), **shared)
        third = ReleaseGate(self.path, hashlib.sha256(third_secret.encode()).hexdigest(), **shared)
        lease = second.acquire("Bearer " + second_secret, "198.51.100.24")
        with self.assertRaises(GateError) as error:
            third.acquire("Bearer " + third_secret, "198.51.100.25")
        self.assertEqual(error.exception.status_code, 429)
        self.assertEqual(self.count(), 2)
        first.release()
        lease.release()

    def test_interrupted_active_lease_is_not_automatically_forgiven(self):
        lease = self.gate().acquire(AUTH, IP)
        self.now += 86400
        self.denied(self.gate())
        lease.release()
        self.gate().acquire(AUTH, IP).release()

    def test_daily_global_limit_and_utc_reset(self):
        gate = self.gate(global_day=1)
        gate.acquire(AUTH, IP).release()
        self.now += 61
        self.denied(self.gate(global_day=1), ip="198.51.100.24")
        self.now += 86400
        self.gate(global_day=1).acquire(AUTH, IP).release()

    def test_monthly_global_limit_survives_day_and_new_instance(self):
        self.gate(global_month=1).acquire(AUTH, IP).release()
        self.now += 86400
        self.denied(self.gate(global_month=1))
        self.now = datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp()
        self.gate(global_month=1).acquire(AUTH, IP).release()

    def test_per_ip_daily_and_code_daily(self):
        self.gate(ip_day=1, code_day=2).acquire(AUTH, IP).release()
        self.now += 61
        self.denied(self.gate(ip_day=1, code_day=2))
        self.gate(ip_day=1, code_day=2).acquire(AUTH, "198.51.100.24").release()
        self.now += 61
        self.denied(self.gate(ip_day=1, code_day=2), ip="198.51.100.25")

    def test_public_read_limit(self):
        gate = self.gate(read_minute=1)
        gate.check_read(IP)
        with self.assertRaises(GateError) as error:
            gate.check_read(IP)
        self.assertEqual(error.exception.status_code, 429)
        self.now += 61
        gate.check_read(IP)

    def test_sensitive_values_not_in_db(self):
        self.gate().acquire(AUTH, IP).release()
        data = self.path.read_bytes()
        for sensitive in (SECRET, HASH, IP, AUTH):
            self.assertNotIn(sensitive.encode(), data)

    def test_db_unavailable_fails_closed(self):
        gate = ReleaseGate(Path(self.temp.name), HASH, enabled=True)
        with self.assertRaises(GateError) as error:
            gate.acquire(AUTH, IP)
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(str(error.exception), "Live quota ledger unavailable")

    def test_disabled_switch_is_fresh_and_compatibility_secret(self):
        with patch.dict(os.environ, {"LIVE_ENABLED": "1", "LIVE_ACCESS_CODE": SECRET,
                                   "RELEASE_LEDGER_PATH": str(self.path)}, clear=True):
            gate = ReleaseGate.from_env()
            gate.acquire(AUTH, IP).release()
            os.environ["LIVE_ENABLED"] = "0"
            self.denied(gate, 503)
            self.assertEqual(self.count(), 1)

    def test_default_disabled_no_ledger(self):
        with patch.dict(os.environ, {"RELEASE_LEDGER_PATH": str(self.path)}, clear=True):
            self.denied(ReleaseGate.from_env(), 503)
        self.assertFalse(self.path.exists())

    def test_limits_cannot_be_increased(self):
        gate = self.gate(ip_minute=999, global_concurrent=99)
        self.assertEqual(gate.limits["ip_minute"], 2)
        self.assertEqual(gate.limits["global_concurrent"], 2)
        with self.assertRaises(GateError):
            self.gate(global_month=-1)

    def test_coded_uses_gemini_when_durable_budget_ready(self):
        admission = self.gate().acquire(AUTH, IP)
        self.assertIsInstance(admission, Admission)
        self.assertEqual(admission.provider, "google")
        self.assertEqual(admission.model, "gemini-4-hydrogen")
        self.assertEqual(admission.gemini_reserved_nanos, ReleaseGate.query_reserve_nanos())
        admission.release()
        with closing(sqlite3.connect(self.path)) as db:
            spent = db.execute("SELECT SUM(reserved_nanos) FROM gemini_reservations").fetchone()[0]
            active = db.execute("SELECT active FROM gemini_reservations").fetchone()[0]
        self.assertEqual(spent, ReleaseGate.query_reserve_nanos())
        self.assertEqual(active, 0)

    def test_ephemeral_ledger_never_enables_gemini_spend(self):
        admission = self.ephemeral_gate().acquire(AUTH, IP)
        self.assertEqual(admission.provider, "openrouter")
        self.assertEqual(admission.model, "openrouter/free")
        self.assertEqual(admission.gemini_reserved_nanos, 0)
        admission.release()
        with closing(sqlite3.connect(self.path)) as db:
            count = db.execute("SELECT COUNT(*) FROM gemini_reservations").fetchone()[0]
            code = db.execute("SELECT code FROM admissions").fetchone()[0]
        self.assertEqual(count, 0)
        self.assertTrue(code.startswith("fallback:"))

    def test_gemini_budget_exhaustion_falls_back_without_refund_gap(self):
        reserve = ReleaseGate.query_reserve_nanos()
        tight = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=reserve, google_key_present=True)
        first = tight.acquire(AUTH, IP)
        self.assertEqual(first.provider, "google")
        first.release()
        # Same cycle is exhausted; valid code falls back to free router.
        second = tight.acquire(AUTH, "198.51.100.24")
        self.assertEqual(second.provider, "openrouter")
        self.assertEqual(second.model, "openrouter/free")
        second.release()
        with closing(sqlite3.connect(self.path)) as db:
            spent = db.execute(
                "SELECT SUM(reserved_nanos) FROM gemini_reservations WHERE grant_cycle=?",
                ("pro-2026-12",)).fetchone()[0]
        self.assertEqual(spent, reserve)

    def test_invalid_code_rejected_before_gemini_or_fallback(self):
        self.denied(self.gate(), 401, "Bearer incorrect")
        self.denied(self.ephemeral_gate(), 401, "Bearer incorrect")
        self.assertEqual(self.count(), 0)
        with closing(sqlite3.connect(self.path)) as db:
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        # No admission means no spend; table may exist after other tests only.
        if "gemini_reservations" in tables:
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM gemini_reservations").fetchone()[0], 0)

    def test_missing_budget_or_cycle_or_key_falls_back(self):
        for kwargs in (
            {"durable_ledger": True, "grant_cycle_id": "pro-2026-12",
             "budget_nanos": 0, "google_key_present": True},
            {"durable_ledger": True, "grant_cycle_id": "",
             "budget_nanos": ReleaseGate.cents_to_nanos(1000), "google_key_present": True},
            {"durable_ledger": True, "grant_cycle_id": "pro-2026-12",
             "budget_nanos": ReleaseGate.cents_to_nanos(1000), "google_key_present": False},
            {"durable_ledger": False, "grant_cycle_id": "pro-2026-12",
             "budget_nanos": ReleaseGate.cents_to_nanos(1000), "google_key_present": True},
        ):
            with self.subTest(kwargs=kwargs):
                gate = ReleaseGate(self.path, HASH, enabled=True, clock=lambda: self.now, **kwargs)
                admission = gate.acquire(AUTH, IP)
                self.assertEqual(admission.provider, "openrouter")
                admission.release()
                self.now += 61

    def test_gemini_reservations_are_atomic_under_contention(self):
        reserve = ReleaseGate.query_reserve_nanos()
        # guest_calls_day=0 forces losers to fail closed instead of free-router fallback.
        gate = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=reserve, google_key_present=True,
            limits={"global_concurrent": 2, "code_concurrent": 2, "guest_calls_day": 0})

        def reserve_one(_):
            try:
                return gate.acquire(AUTH, IP)
            except GateError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(reserve_one, range(4)))
        winners = [item for item in results if item is not None]
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0].provider, "google")
        with closing(sqlite3.connect(self.path)) as db:
            spent = db.execute("SELECT SUM(reserved_nanos) FROM gemini_reservations").fetchone()[0]
            rows = db.execute("SELECT COUNT(*) FROM gemini_reservations").fetchone()[0]
        self.assertEqual(spent, reserve)
        self.assertEqual(rows, 1)
        winners[0].release()

    def test_new_grant_cycle_resets_budget_window(self):
        reserve = ReleaseGate.query_reserve_nanos()
        first = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-11",
            budget_nanos=reserve, google_key_present=True)
        first.acquire(AUTH, IP).release()
        next_cycle = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=reserve, google_key_present=True)
        admission = next_cycle.acquire(AUTH, "198.51.100.24")
        self.assertEqual(admission.provider, "google")
        admission.release()

    def test_fallback_and_guest_share_free_router_call_budget(self):
        # One guest (3 calls) + ephemeral coded fallback needs another 3.
        self.ephemeral_gate(guest_calls_day=6).acquire(None, IP).release()
        self.ephemeral_gate(guest_calls_day=6).acquire(AUTH, "198.51.100.24").release()
        self.denied(self.ephemeral_gate(guest_calls_day=6), auth=None, ip="198.51.100.25")

    def test_from_env_requires_durable_flag_for_gemini(self):
        env = {
            "LIVE_ENABLED": "1",
            "LIVE_ACCESS_CODE_HASH": HASH,
            "RELEASE_LEDGER_PATH": str(self.path),
            "GOOGLE_API_KEY": "fake-google-key",
            "GOOGLE_GRANT_CYCLE_ID": "pro-2026-12",
            "GOOGLE_BUDGET_USD_CENTS": "1000",
        }
        with patch.dict(os.environ, env, clear=True):
            gate = ReleaseGate.from_env()
            self.assertFalse(gate.gemini_spend_ready())
            admission = gate.acquire(AUTH, IP)
            self.assertEqual(admission.provider, "openrouter")
            admission.release()
        env["RELEASE_LEDGER_DURABLE"] = "1"
        with patch.dict(os.environ, env, clear=True):
            gate = ReleaseGate.from_env()
            self.assertTrue(gate.gemini_spend_ready())
            admission = gate.acquire(AUTH, IP)
            self.assertEqual(admission.provider, "google")
            admission.release()

    def _turso_gate(self, transport, **limits):
        ledger = TursoGeminiLedger(TursoHttpClient(
            "libsql://example.turso.io", "test-token", timeout=0.2, transport=transport))
        return ReleaseGate(
            self.path, HASH, enabled=True, limits=limits, clock=lambda: self.now,
            durable_ledger=False, grant_cycle_id="pro-2026-12",
            budget_nanos=ReleaseGate.cents_to_nanos(1000), google_key_present=True,
            turso_ledger=ledger)

    def test_turso_url_normalization_requires_tls(self):
        self.assertEqual(
            normalize_turso_http_url("libsql://demo-andy.turso.io"),
            "https://demo-andy.turso.io")
        with self.assertRaises(TursoLedgerError):
            normalize_turso_http_url("http://demo-andy.turso.io")

    def test_turso_enables_gemini_without_local_durable_flag(self):
        transport = InMemoryTursoTransport()
        self.addCleanup(transport.close)
        gate = self._turso_gate(transport)
        self.assertEqual(gate.durable_gemini_backend(), "turso")
        self.assertTrue(gate.gemini_spend_ready())
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "google")
        self.assertEqual(admission.gemini_reserved_nanos, ReleaseGate.query_reserve_nanos())
        admission.release()
        with closing(sqlite3.connect(self.path)) as db:
            local_gemini = db.execute("SELECT COUNT(*) FROM gemini_reservations").fetchone()[0]
        self.assertEqual(local_gemini, 0)

    def test_turso_budget_exhaustion_and_idempotent_lease(self):
        transport = InMemoryTursoTransport()
        self.addCleanup(transport.close)
        reserve = ReleaseGate.query_reserve_nanos()
        ledger = TursoGeminiLedger(TursoHttpClient(
            "libsql://example.turso.io", "test-token", timeout=0.2, transport=transport))
        first = ledger.try_reserve(
            lease_id="lease-a", grant_cycle="pro-2026-12", ts=self.now,
            need_nanos=reserve, budget_nanos=reserve)
        self.assertTrue(first.reserved)
        again = ledger.try_reserve(
            lease_id="lease-a", grant_cycle="pro-2026-12", ts=self.now,
            need_nanos=reserve, budget_nanos=reserve)
        self.assertTrue(again.reserved)
        self.assertTrue(again.idempotent)
        second = ledger.try_reserve(
            lease_id="lease-b", grant_cycle="pro-2026-12", ts=self.now,
            need_nanos=reserve, budget_nanos=reserve)
        self.assertFalse(second.reserved)
        gate = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            grant_cycle_id="pro-2026-12", budget_nanos=reserve, google_key_present=True,
            turso_ledger=ledger, limits={"global_concurrent": 2, "code_concurrent": 2})
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "openrouter")
        admission.release()

    def test_turso_reservations_are_atomic_under_contention(self):
        transport = InMemoryTursoTransport()
        self.addCleanup(transport.close)
        reserve = ReleaseGate.query_reserve_nanos()
        gate = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            grant_cycle_id="pro-2026-12", budget_nanos=reserve, google_key_present=True,
            turso_ledger=TursoGeminiLedger(TursoHttpClient(
                "libsql://example.turso.io", "test-token", timeout=0.5, transport=transport)),
            limits={"global_concurrent": 4, "code_concurrent": 4, "guest_calls_day": 0})

        def reserve_one(index):
            try:
                return gate.acquire(AUTH, f"198.51.100.{index}")
            except GateError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(reserve_one, range(20, 24)))
        winners = [item for item in results if item is not None]
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0].provider, "google")
        winners[0].release()

    def test_turso_timeout_or_error_fails_closed_to_free_router(self):
        transport = InMemoryTursoTransport()
        self.addCleanup(transport.close)
        shared = dict(
            enabled=True, clock=lambda: self.now, grant_cycle_id="pro-2026-12",
            budget_nanos=ReleaseGate.cents_to_nanos(1000), google_key_present=True,
            limits={"code_minute": 2, "ip_minute": 2, "global_concurrent": 2})

        transport.hang_seconds = 0.05
        timed_out = ReleaseGate(
            self.path, HASH, turso_ledger=TursoGeminiLedger(TursoHttpClient(
                "libsql://example.turso.io", "test-token",
                timeout=0.01, transport=transport)), **shared).acquire(AUTH, IP)
        self.assertEqual(timed_out.provider, "openrouter")
        timed_out.release()
        self.now += 61

        transport.hang_seconds = 0.0
        transport.force_error = TursoLedgerError("Turso request failed: boom")
        errored = ReleaseGate(
            self.path, HASH,
            turso_ledger=TursoGeminiLedger(TursoHttpClient(
                "libsql://example.turso.io", "test-token",
                timeout=0.2, transport=transport)), **shared).acquire(AUTH, "198.51.100.24")
        self.assertEqual(errored.provider, "openrouter")
        errored.release()
        self.now += 61

        transport.force_error = 503
        unavailable = ReleaseGate(
            self.path, HASH,
            turso_ledger=TursoGeminiLedger(TursoHttpClient(
                "libsql://example.turso.io", "test-token",
                timeout=0.2, transport=transport)), **shared).acquire(AUTH, "198.51.100.25")
        self.assertEqual(unavailable.provider, "openrouter")
        unavailable.release()

    def test_from_env_turso_marks_spend_ready_without_sqlite_durable(self):
        transport = InMemoryTursoTransport()
        self.addCleanup(transport.close)
        env = {
            "LIVE_ENABLED": "1",
            "LIVE_ACCESS_CODE_HASH": HASH,
            "RELEASE_LEDGER_PATH": str(self.path),
            "GOOGLE_API_KEY": "fake-google-key",
            "GOOGLE_GRANT_CYCLE_ID": "pro-2026-12",
            "GOOGLE_BUDGET_USD_CENTS": "1000",
            "TURSO_DATABASE_URL": "libsql://example.turso.io",
            "TURSO_AUTH_TOKEN": "test-token",
            "TURSO_TIMEOUT_SECONDS": "0.2",
        }
        with patch.dict(os.environ, env, clear=True):
            gate = ReleaseGate.from_env()
            gate.turso_ledger = TursoGeminiLedger(TursoHttpClient(
                env["TURSO_DATABASE_URL"], env["TURSO_AUTH_TOKEN"],
                timeout=0.2, transport=transport))
            self.assertEqual(gate.durable_gemini_backend(), "turso")
            self.assertTrue(gate.gemini_spend_ready())
            admission = gate.acquire(AUTH, IP)
            self.assertEqual(admission.provider, "google")
            admission.release()


if __name__ == "__main__":
    unittest.main()
