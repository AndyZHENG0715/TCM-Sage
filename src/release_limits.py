"""Atomic count quotas and optional durable Gemini USD reservations.

Guest traffic uses OpenRouter free-router call counts. Valid project codes use
direct Google Gemini only when a durable ledger, grant-cycle id, positive
budget, and API key are all present; otherwise coded traffic falls back to the
guest free router before any Gemini spend. Invalid codes are still rejected.

Gemini reservations are conservative worst-case USD (integer nano-USD) for
classify + answer + verify, including thinking tokens billed as output. Release
clears concurrency only and never refunds spend.

Durability for Gemini spend is provided by either:
1. Turso SQL-over-HTTP (`TURSO_DATABASE_URL` + `TURSO_AUTH_TOKEN`) — preferred
   on Render Free, which has no persistent disk; or
2. Local SQLite at `RELEASE_LEDGER_PATH` with `RELEASE_LEDGER_DURABLE=1`.

Admission/rate-limit counts may remain on ephemeral local SQLite. Unavailable or
ambiguous Turso writes fail closed to the free router before Google spend.
Interrupted leases remain active until an operator reconciles them.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import time

import budget_alert
from turso_ledger import TursoGeminiLedger, TursoHttpClient, TursoLedgerError

_BUDGET_ALERT_UNSET = object()


class GateError(RuntimeError):
    def __init__(self, status_code: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.retry_after = retry_after


class Lease:
    """Use in a finally block or with statement, including provider failures."""

    def __init__(self, gate: "ReleaseGate", lease_id: str):
        self._gate = gate
        self._id = lease_id
        self._released = False

    @property
    def id(self):
        return self._id

    def release(self):
        if not self._released:
            self._gate._release(self._id)
            self._released = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


@dataclass(frozen=True)
class Admission:
    """Admitted live route. Lease must be released by the caller."""

    lease: Lease
    provider: str
    model: str
    gemini_reserved_nanos: int = 0

    def release(self):
        self.lease.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


class ReleaseGate:
    # Guest OpenRouter free-router budget is counted in upstream chat calls.
    # One admitted question reserves classify + answer + verify (3) even if a
    # short/out-of-scope path uses fewer, so the shared free-model day cap is
    # not accidentally spent as if each admission were one call.
    UPSTREAM_CALLS_PER_QUERY = 3
    # Official gemini-4-hydrogen paid tier (USD / 1M tokens), 2026-12-06:
    # https://aistudio.google.com/docs/pricing
    # https://aistudio.google.com/docs/models/gemini-4-hydrogen
    # Input $1.50; output (including thinking tokens) $7.50. Stored as nano-USD
    # per token so reservations stay integer and atomic.
    GEMINI_INPUT_NANOS_PER_TOKEN = 1500
    GEMINI_OUTPUT_NANOS_PER_TOKEN = 7500
    # Worst-case caps sent as maxOutputTokens (thinking + visible text share the
    # same ceiling). Conservative input ceilings bound billed prompt tokens.
    GEMINI_STAGE_CAPS = (
        ("classify", 2048, 1024),
        ("answer", 12288, 8192),
        ("verify", 14336, 1024),
    )
    DEFAULTS = {"ip_minute": 2, "ip_day": 10, "code_minute": 2,
                "code_day": 20, "global_day": 50, "global_month": 500,
                "global_concurrent": 2, "code_concurrent": 1, "guest_ip_day": 5,
                "guest_calls_day": 500, "read_minute": 60}

    def __init__(self, ledger_path, code_hash: str = "", *, enabled=False,
                 limits=None, clock=None, refresh_enabled=False,
                 durable_ledger=False, grant_cycle_id="", budget_nanos=0,
                 google_key_present=False, coded_provider="google",
                 coded_model="gemini-4-hydrogen", guest_provider="openrouter",
                 guest_model="openrouter/free", turso_ledger=None,
                 turso_database_url="", turso_auth_token="", turso_timeout=3.0,
                 budget_alert_runner=_BUDGET_ALERT_UNSET):
        self.ledger_path = Path(ledger_path)
        self.code_hash = code_hash.lower()
        self.enabled = enabled
        self.refresh_enabled = refresh_enabled
        self.clock = clock or time.time
        self.durable_ledger = bool(durable_ledger)
        self.grant_cycle_id = str(grant_cycle_id or "").strip()
        self.budget_nanos = int(budget_nanos)
        self.google_key_present = bool(google_key_present)
        self.coded_provider = coded_provider
        self.coded_model = coded_model
        self.guest_provider = guest_provider
        self.guest_model = guest_model
        self.turso_ledger = turso_ledger
        self.turso_database_url = str(turso_database_url or "").strip()
        self.turso_auth_token = str(turso_auth_token or "").strip()
        self.turso_timeout = float(turso_timeout)
        # Override: unset → env; None → disabled; runner → injected (tests).
        self._budget_alert_runner_override = budget_alert_runner
        self.limits = dict(self.DEFAULTS)
        for key, value in (limits or {}).items():
            if key not in self.DEFAULTS or type(value) is not int or value < 0:
                raise GateError(503, "Live quota configuration unavailable")
            self.limits[key] = min(value, self.DEFAULTS[key])
        if self.code_hash and (len(self.code_hash) != 64 or
                               any(c not in "0123456789abcdef" for c in self.code_hash)):
            raise GateError(503, "Live access configuration unavailable")
        if self.budget_nanos < 0:
            raise GateError(503, "Live quota configuration unavailable")
        if self.turso_ledger is None and self.turso_database_url and self.turso_auth_token:
            try:
                self.turso_ledger = TursoGeminiLedger(
                    TursoHttpClient(
                        self.turso_database_url,
                        self.turso_auth_token,
                        timeout=self.turso_timeout,
                    ))
            except (TursoLedgerError, ValueError):
                # Misconfigured Turso must not take down guest/free-router admission;
                # Gemini spend simply stays disabled until the URL/token are fixed.
                self.turso_ledger = None


    @classmethod
    def query_reserve_nanos(cls):
        total = 0
        for _, inp, out in cls.GEMINI_STAGE_CAPS:
            total += inp * cls.GEMINI_INPUT_NANOS_PER_TOKEN
            total += out * cls.GEMINI_OUTPUT_NANOS_PER_TOKEN
        return total

    @staticmethod
    def cents_to_nanos(cents: int) -> int:
        return int(cents) * 10_000_000

    @staticmethod
    def _env_truthy(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}

    @classmethod
    def _turso_env(cls):
        url = (os.environ.get("TURSO_DATABASE_URL")
               or os.environ.get("RELEASE_TURSO_DATABASE_URL")
               or "").strip()
        token = (os.environ.get("TURSO_AUTH_TOKEN")
                 or os.environ.get("RELEASE_TURSO_AUTH_TOKEN")
                 or "").strip()
        timeout_raw = os.environ.get("TURSO_TIMEOUT_SECONDS", "3").strip() or "3"
        return url, token, float(timeout_raw)

    @classmethod
    def from_env(cls):
        expected = os.environ.get("LIVE_ACCESS_CODE_HASH", "").strip()
        if not expected and os.environ.get("LIVE_ACCESS_CODE"):
            expected = hashlib.sha256(os.environ["LIVE_ACCESS_CODE"].encode()).hexdigest()
        limits = {}
        try:
            for name in cls.DEFAULTS:
                raw = os.environ.get("RELEASE_" + name.upper())
                if raw is not None:
                    limits[name] = int(raw)
            budget_cents_raw = os.environ.get("GOOGLE_BUDGET_USD_CENTS")
            budget_nanos = cls.cents_to_nanos(int(budget_cents_raw)) if budget_cents_raw is not None else 0
            turso_url, turso_token, turso_timeout = cls._turso_env()
        except ValueError:
            raise GateError(503, "Live quota configuration unavailable") from None
        durable = cls._env_truthy("RELEASE_LEDGER_DURABLE")
        default_path = Path(__file__).resolve().parents[1] / "vectorstore/release-quota.sqlite"
        return cls(os.environ.get("RELEASE_LEDGER_PATH", str(default_path)), expected,
                   enabled=False, refresh_enabled=True, limits=limits,
                   durable_ledger=durable,
                   grant_cycle_id=os.environ.get("GOOGLE_GRANT_CYCLE_ID", "").strip(),
                   budget_nanos=budget_nanos,
                   google_key_present=bool(os.environ.get("GOOGLE_API_KEY", "").strip()),
                   turso_database_url=turso_url,
                   turso_auth_token=turso_token,
                   turso_timeout=turso_timeout)

    def _private_id(self, kind: str, value: str):
        # The configured hash remains server-side; raw IPs/codes never enter SQLite.
        return hmac.new((self.code_hash or "disabled").encode(),
                        (kind + ":" + value).encode(), hashlib.sha256).hexdigest()

    def turso_configured(self) -> bool:
        return self.turso_ledger is not None

    def durable_gemini_backend(self) -> str | None:
        """Return 'turso', 'sqlite', or None when Gemini spend must stay disabled."""
        if self.turso_configured():
            return "turso"
        if self.durable_ledger:
            return "sqlite"
        return None

    def gemini_spend_ready(self):
        """True only when spend is safe: durable ledger, cycle, budget, and key."""
        key_present = (bool(os.environ.get("GOOGLE_API_KEY", "").strip())
                       if self.refresh_enabled else self.google_key_present)
        return (self.durable_gemini_backend() is not None
                and bool(self.grant_cycle_id)
                and self.budget_nanos > 0 and key_present)

    @contextmanager
    def _transaction(self):
        connection = None
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.ledger_path), timeout=3, isolation_level=None)
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS admissions ("
                "lease TEXT PRIMARY KEY, ts REAL NOT NULL, ip TEXT NOT NULL, "
                "code TEXT NOT NULL, active INTEGER NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS read_hits (ts REAL NOT NULL, ip TEXT NOT NULL)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS gemini_reservations ("
                "lease TEXT PRIMARY KEY, grant_cycle TEXT NOT NULL, ts REAL NOT NULL, "
                "reserved_nanos INTEGER NOT NULL, active INTEGER NOT NULL)")
            connection.execute(budget_alert.SQLITE_ALERT_DDL)
            connection.execute("CREATE INDEX IF NOT EXISTS admissions_ts ON admissions(ts)")
            connection.execute("CREATE INDEX IF NOT EXISTS read_hits_ts ON read_hits(ts)")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS gemini_reservations_cycle ON gemini_reservations(grant_cycle)")
            yield connection
            connection.commit()
        except GateError:
            if connection is not None:
                connection.rollback()
            raise
        except (sqlite3.Error, OSError, ValueError):
            if connection is not None:
                connection.rollback()
            raise GateError(503, "Live quota ledger unavailable") from None
        finally:
            if connection is not None:
                connection.close()

    def check_read(self, client_ip: str):
        """Call on public read routes and denied attempts as well as query routes."""
        now = float(self.clock())
        identity = self._private_id("ip", str(client_ip))
        with self._transaction() as db:
            db.execute("DELETE FROM read_hits WHERE ts <= ?", (now - 60,))
            count = db.execute("SELECT COUNT(*) FROM read_hits WHERE ip=? AND ts>?",
                               (identity, now - 60)).fetchone()[0]
            if count >= self.limits["read_minute"]:
                raise GateError(429, "Request rate limit reached", 60)
            db.execute("INSERT INTO read_hits VALUES (?,?)", (now, identity))

    def _guest_calls_available(self, db, day_start):
        guest_count = db.execute(
            "SELECT COUNT(*) FROM admissions WHERE code='guest' AND ts>=?",
            (day_start,)).fetchone()[0]
        # Coded free-router fallbacks also spend the shared OpenRouter free budget.
        fallback_count = db.execute(
            "SELECT COUNT(*) FROM admissions WHERE code!='guest' AND code LIKE 'fallback:%' AND ts>=?",
            (day_start,)).fetchone()[0]
        reserved = (guest_count + fallback_count + 1) * self.UPSTREAM_CALLS_PER_QUERY
        return reserved <= self.limits["guest_calls_day"]

    def _gemini_can_reserve_local(self, db, need_nanos):
        spent = db.execute(
            "SELECT COALESCE(SUM(reserved_nanos), 0) FROM gemini_reservations WHERE grant_cycle=?",
            (self.grant_cycle_id,)).fetchone()[0]
        return spent + need_nanos <= self.budget_nanos

    def _try_reserve_gemini_turso(self, *, lease_id: str, now: float, need_nanos: int):
        """Remote atomic reserve. (False, 0) = exhausted/unavailable/ambiguous (fail closed)."""
        try:
            result = self.turso_ledger.try_reserve(
                lease_id=lease_id,
                grant_cycle=self.grant_cycle_id,
                ts=now,
                need_nanos=need_nanos,
                budget_nanos=self.budget_nanos,
            )
        except TursoLedgerError:
            return False, 0
        if not result.reserved:
            return False, 0
        return True, int(result.cycle_spent_nanos)

    def _try_reserve_gemini_sqlite(self, db, *, lease_id: str, now: float, need_nanos: int):
        if not self._gemini_can_reserve_local(db, need_nanos):
            return False, 0
        db.execute("INSERT INTO gemini_reservations VALUES (?,?,?,?,1)",
                   (lease_id, self.grant_cycle_id, now, need_nanos))
        spent = db.execute(
            "SELECT COALESCE(SUM(reserved_nanos), 0) FROM gemini_reservations WHERE grant_cycle=?",
            (self.grant_cycle_id,)).fetchone()[0]
        return True, int(spent)

    def _budget_alert_runner_or_none(self):
        if self._budget_alert_runner_override is not _BUDGET_ALERT_UNSET:
            return self._budget_alert_runner_override
        # Production gates (from_env) refresh from environment; unit tests stay quiet
        # unless they inject a runner explicitly.
        if self.refresh_enabled:
            return budget_alert.runner_from_env()
        return None

    def _safe_low_budget_alert(self, *, spent_nanos: int, now: float) -> None:
        """Best-effort owner email after a confirmed Gemini reservation. Never raises."""
        try:
            runner = self._budget_alert_runner_or_none()
            if runner is None:
                return
            backend = self.durable_gemini_backend()
            if backend == "turso" and self.turso_ledger is not None:
                runner.maybe_notify(
                    grant_cycle=self.grant_cycle_id,
                    budget_nanos=self.budget_nanos,
                    spent_nanos=spent_nanos,
                    now=now,
                    store=self.turso_ledger,
                )
                return
            if backend == "sqlite":
                with self._transaction() as db:
                    store = budget_alert.SqliteBudgetAlertStore(db)
                    runner.maybe_notify(
                        grant_cycle=self.grant_cycle_id,
                        budget_nanos=self.budget_nanos,
                        spent_nanos=spent_nanos,
                        now=now,
                        store=store,
                    )
        except Exception:
            return

    def _coded_limit_checks(self, db, *, ip, code, now, day_start, month_start):
        # Coded quotas ignore pure guest admissions so public free-router
        # traffic cannot exhaust tester/code day/month counters. Include
        # coded free-router fallbacks in the same coded ceilings.
        checks = [
            ("ip_minute", "code!='guest' AND ip=? AND ts>?", (ip, now - 60), 60),
            ("code_minute", "code!='guest' AND (code=? OR code=?) AND ts>?",
             (code, "fallback:" + code, now - 60), 60),
            ("ip_day", "code!='guest' AND ip=? AND ts>=?", (ip, day_start), 86400),
            ("code_day", "code!='guest' AND (code=? OR code=?) AND ts>=?",
             (code, "fallback:" + code, day_start), 86400),
            ("global_day", "code!='guest' AND ts>=?", (day_start,), 86400),
            ("global_month", "code!='guest' AND ts>=?", (month_start,), 2678400),
            ("global_concurrent", "active=1", (), 1),
            ("code_concurrent", "code!='guest' AND (code=? OR code=?) AND active=1",
             (code, "fallback:" + code), 1),
        ]
        for limit, where, values, retry in checks:
            count = db.execute("SELECT COUNT(*) FROM admissions WHERE " + where, values).fetchone()[0]
            if count >= self.limits[limit]:
                raise GateError(429, "Live usage limit reached", retry)

    def _admit_coded(self, db, *, lease_id, now, ip, code, day_start, use_gemini, reserve_nanos):
        if use_gemini:
            db.execute("INSERT INTO admissions VALUES (?,?,?,?,1)", (lease_id, now, ip, code))
            return Admission(Lease(self, lease_id), self.coded_provider, self.coded_model, reserve_nanos)
        if not self._guest_calls_available(db, day_start):
            raise GateError(
                429,
                "Coded Gemini budget unavailable and free-router daily limit reached; try a recorded example",
                86400,
            )
        db.execute("INSERT INTO admissions VALUES (?,?,?,?,1)",
                   (lease_id, now, ip, "fallback:" + code))
        return Admission(Lease(self, lease_id), self.guest_provider, self.guest_model, 0)

    def acquire(self, authorization: str | None, client_ip: str) -> Admission:
        live = (os.environ.get("LIVE_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}
                if self.refresh_enabled else self.enabled)
        if not live:
            raise GateError(503, "Live access is disabled")
        authorization = None if authorization is None or not str(authorization).strip() else str(authorization).strip()
        guest = authorization is None
        if not guest and not self.code_hash:
            raise GateError(503, "Live access configuration unavailable")
        self.check_read(client_ip)
        prefix, _, token = (authorization or "").partition(" ")
        supplied = hashlib.sha256(token.encode()).hexdigest()
        if not guest and (prefix.lower() != "bearer" or not token or not hmac.compare_digest(supplied, self.code_hash)):
            raise GateError(401, "Valid live access code required")
        now = float(self.clock())
        moment = datetime.fromtimestamp(now, timezone.utc)
        day_start = moment.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        month_start = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
        ip = self._private_id("ip", str(client_ip))
        code = "guest" if guest else self._private_id("code", "configured-code")
        want_gemini = (not guest) and self.gemini_spend_ready()
        reserve_nanos = self.query_reserve_nanos() if want_gemini else 0
        backend = self.durable_gemini_backend() if want_gemini else None

        if guest:
            with self._transaction() as db:
                if not self._guest_calls_available(db, day_start):
                    raise GateError(429, "Guest daily limit reached; use an access code or a recorded example")
                checks = [
                    ("guest_ip_day", "code='guest' AND ip=? AND ts>=?", (ip, day_start), 86400),
                    ("ip_minute", "code='guest' AND ip=? AND ts>?", (ip, now - 60), 60),
                    ("global_concurrent", "active=1", (), 1),
                ]
                for limit, where, values, retry in checks:
                    count = db.execute("SELECT COUNT(*) FROM admissions WHERE " + where, values).fetchone()[0]
                    if count >= self.limits[limit]:
                        raise GateError(429, "Live usage limit reached", retry)
                lease_id = secrets.token_hex(24)
                db.execute("INSERT INTO admissions VALUES (?,?,?,?,1)", (lease_id, now, ip, "guest"))
                return Admission(Lease(self, lease_id), self.guest_provider, self.guest_model, 0)

        lease_id = secrets.token_hex(24)
        spent_nanos = 0
        if backend == "turso":
            # Keep the local SQLite lock off the network path. Re-check coded
            # ceilings after the remote reserve before inserting the admission.
            with self._transaction() as db:
                self._coded_limit_checks(
                    db, ip=ip, code=code, now=now, day_start=day_start, month_start=month_start)
            use_gemini, spent_nanos = self._try_reserve_gemini_turso(
                lease_id=lease_id, now=now, need_nanos=reserve_nanos)
            with self._transaction() as db:
                self._coded_limit_checks(
                    db, ip=ip, code=code, now=now, day_start=day_start, month_start=month_start)
                admission = self._admit_coded(
                    db, lease_id=lease_id, now=now, ip=ip, code=code,
                    day_start=day_start, use_gemini=use_gemini, reserve_nanos=reserve_nanos)
            if use_gemini:
                self._safe_low_budget_alert(spent_nanos=spent_nanos, now=now)
            return admission

        with self._transaction() as db:
            self._coded_limit_checks(
                db, ip=ip, code=code, now=now, day_start=day_start, month_start=month_start)
            use_gemini = False
            if backend == "sqlite":
                use_gemini, spent_nanos = self._try_reserve_gemini_sqlite(
                    db, lease_id=lease_id, now=now, need_nanos=reserve_nanos)
            admission = self._admit_coded(
                db, lease_id=lease_id, now=now, ip=ip, code=code,
                day_start=day_start, use_gemini=use_gemini, reserve_nanos=reserve_nanos)
        if use_gemini:
            self._safe_low_budget_alert(spent_nanos=spent_nanos, now=now)
        return admission

    def _release(self, lease_id):
        with self._transaction() as db:
            db.execute("UPDATE admissions SET active=0 WHERE lease=?", (lease_id,))
            db.execute("UPDATE gemini_reservations SET active=0 WHERE lease=?", (lease_id,))
        if self.turso_ledger is not None:
            self.turso_ledger.mark_inactive(lease_id)
