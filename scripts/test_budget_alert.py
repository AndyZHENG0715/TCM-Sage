"""Offline mock tests for event-driven Gemini low-budget owner email."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from email.message import Message
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import budget_alert
from release_limits import GateError, ReleaseGate
from turso_ledger import InMemoryTursoTransport, TursoGeminiLedger, TursoHttpClient

SECRET = "test-access-code-only"
HASH = hashlib.sha256(SECRET.encode()).hexdigest()
AUTH = "Bearer " + SECRET
IP = "198.51.100.23"
WEBHOOK_URL = "https://script.google.com/macros/s/mock-deploy/exec"
WEBHOOK_SECRET = "webhook-secret-test"


class FakeWebhookTransport:
    def __init__(self):
        self.calls = []
        self.status = 200
        self.body = b'{"ok":true}'
        self.error = None

    def __call__(self, url, body, headers, timeout):
        if self.error is not None:
            raise self.error
        self.calls.append({
            "url": url,
            "body": json.loads(body.decode("utf-8")),
            "headers": dict(headers),
            "timeout": timeout,
        })
        return self.status, self.body


class FakeRedirectOpen:
    """Simulates Apps Script: POST → 302 → GET body without forwarding secrets."""

    def __init__(self):
        self.calls = []
        self.final_body = b'{"ok":true}'
        self.final_status = 200

    def __call__(self, request, timeout=None):
        method = request.get_method()
        url = request.full_url
        headers = {k: v for k, v in request.header_items()}
        data = request.data
        self.calls.append({
            "method": method,
            "url": url,
            "headers": headers,
            "data": data,
            "timeout": timeout,
        })
        if method == "POST" and "script.google.com" in url:
            hdrs = Message()
            hdrs["Location"] = (
                "https://script.googleusercontent.com/macros/echo?user_content_key=abc"
            )
            raise HTTPError(
                url, 302, "Found", hdrs, io.BytesIO(b""),
            )
        if method == "GET" and "script.googleusercontent.com" in url:
            return _FakeResponse(self.final_status, self.final_body)
        raise AssertionError(f"unexpected request {method} {url}")


class _FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body
        self.headers = Message()

    def getcode(self):
        return self.status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class BudgetAlertUnitTests(unittest.TestCase):
    def test_config_requires_https_webhook_and_secret(self):
        self.assertIsNone(budget_alert.load_budget_alert_config({}))
        self.assertIsNone(budget_alert.load_budget_alert_config({
            "BUDGET_ALERT_WEBHOOK_URL": WEBHOOK_URL,
        }))
        self.assertIsNone(budget_alert.load_budget_alert_config({
            "BUDGET_ALERT_WEBHOOK_URL": "http://insecure.example/exec",
            "BUDGET_ALERT_WEBHOOK_SECRET": WEBHOOK_SECRET,
        }))
        config = budget_alert.load_budget_alert_config({
            "BUDGET_ALERT_WEBHOOK_URL": WEBHOOK_URL,
            "BUDGET_ALERT_WEBHOOK_SECRET": WEBHOOK_SECRET,
        })
        self.assertTrue(config.ready)
        self.assertEqual(config.threshold_nanos, budget_alert.cents_to_nanos(500))

    def test_sender_posts_secret_in_body_not_headers(self):
        transport = FakeWebhookTransport()
        sender = budget_alert.AppsScriptMailSender(
            WEBHOOK_URL, WEBHOOK_SECRET, transport=transport)
        sender.send(subject="hello", text="body", idempotency_key="claim-1")
        self.assertEqual(len(transport.calls), 1)
        call = transport.calls[0]
        self.assertEqual(call["url"], WEBHOOK_URL)
        self.assertEqual(call["body"]["secret"], WEBHOOK_SECRET)
        self.assertEqual(call["body"]["subject"], "hello")
        self.assertEqual(call["body"]["text"], "body")
        self.assertEqual(call["body"]["idempotency_key"], "claim-1")
        self.assertNotIn("Authorization", call["headers"])
        self.assertNotIn("to", call["body"])
        self.assertNotIn("from", call["body"])

    def test_sender_rejects_non_ok_json(self):
        transport = FakeWebhookTransport()
        transport.body = b'{"ok":false,"error":"unauthorized","retryable":false}'
        sender = budget_alert.AppsScriptMailSender(
            WEBHOOK_URL, WEBHOOK_SECRET, transport=transport)
        with self.assertRaises(budget_alert.BudgetAlertDeliveryError) as error:
            sender.send(subject="hello", text="body")
        self.assertIn("unauthorized", str(error.exception))
        self.assertNotIn("retryable", str(error.exception))

    def test_sender_retryable_statuses_and_payload(self):
        transport = FakeWebhookTransport()
        transport.status = 503
        transport.body = b'{"message":"busy"}'
        sender = budget_alert.AppsScriptMailSender(
            WEBHOOK_URL, WEBHOOK_SECRET, transport=transport)
        with self.assertRaises(budget_alert.BudgetAlertDeliveryError) as error:
            sender.send(subject="hello", text="body")
        self.assertIn("retryable", str(error.exception))

        transport.status = 200
        transport.body = b'{"ok":false,"error":"send_failed","retryable":true}'
        with self.assertRaises(budget_alert.BudgetAlertDeliveryError) as error:
            sender.send(subject="hello", text="body")
        self.assertIn("retryable", str(error.exception))

    def test_redirect_follow_strips_secrets_and_uses_get(self):
        open_url = FakeRedirectOpen()
        # Inject Authorization to prove redirect hop strips it.
        status, raw = budget_alert.post_json_no_secret_redirect(
            WEBHOOK_URL,
            json.dumps({"secret": WEBHOOK_SECRET, "subject": "s", "text": "t"}).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer should-not-forward",
                "Cookie": "session=nope",
            },
            3.0,
            open_url=open_url,
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw.decode())["ok"], True)
        self.assertEqual(len(open_url.calls), 2)
        first, second = open_url.calls
        self.assertEqual(first["method"], "POST")
        self.assertIn(WEBHOOK_SECRET, first["data"].decode("utf-8"))
        self.assertEqual(second["method"], "GET")
        self.assertIsNone(second["data"])
        self.assertNotIn("Authorization", second["headers"])
        self.assertNotIn("Cookie", second["headers"])
        self.assertNotIn(WEBHOOK_SECRET, second["url"])

    def test_apps_script_source_fixes_owner_server_side(self):
        source = budget_alert.APPS_SCRIPT_MAIL_WEBHOOK
        self.assertIn("MailApp.sendEmail(owner", source)
        self.assertIn("BUDGET_ALERT_WEBHOOK_SECRET", source)
        self.assertIn("BUDGET_ALERT_TO", source)
        self.assertIn("ignore any body.to", source.lower())


class GateBudgetAlertTests(unittest.TestCase):
    def setUp(self):
        test_root = Path(__file__).resolve().parents[1] / "vectorstore/release-limit-tests"
        test_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=test_root)
        self.path = Path(self.temp.name) / "quota.sqlite"
        self.now = 1_700_000_000.0
        self.transport = FakeWebhookTransport()
        self.config = budget_alert.BudgetAlertConfig(
            webhook_url=WEBHOOK_URL,
            webhook_secret=WEBHOOK_SECRET,
            threshold_nanos=budget_alert.cents_to_nanos(500),
        )
        self.runner = budget_alert.BudgetAlertRunner(
            config=self.config,
            sender=budget_alert.AppsScriptMailSender(
                WEBHOOK_URL, WEBHOOK_SECRET, transport=self.transport),
        )

    def tearDown(self):
        self.temp.cleanup()

    def _sqlite_gate(self, *, budget_cents, **limits):
        return ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=ReleaseGate.cents_to_nanos(budget_cents),
            google_key_present=True, budget_alert_runner=self.runner,
            limits=limits or None)

    def _turso_gate(self, *, budget_cents, turso_transport, **limits):
        ledger = TursoGeminiLedger(TursoHttpClient(
            "libsql://example.turso.io", "test-token", timeout=0.5,
            transport=turso_transport))
        return ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=False, grant_cycle_id="pro-2026-12",
            budget_nanos=ReleaseGate.cents_to_nanos(budget_cents),
            google_key_present=True, turso_ledger=ledger,
            budget_alert_runner=self.runner, limits=limits or None)

    def test_sqlite_crossing_including_jump_sends_once(self):
        reserve = ReleaseGate.query_reserve_nanos()
        budget_cents = 510
        gate = self._sqlite_gate(
            budget_cents=budget_cents,
            global_concurrent=4, code_concurrent=4)
        before_remaining = gate.budget_nanos
        self.assertGreater(before_remaining, self.config.threshold_nanos)
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "google")
        admission.release()
        self.assertEqual(len(self.transport.calls), 1)
        remaining_after = gate.budget_nanos - reserve
        self.assertLessEqual(remaining_after, self.config.threshold_nanos)

        admission = gate.acquire(AUTH, "198.51.100.24")
        admission.release()
        self.assertEqual(len(self.transport.calls), 1)

        with closing(sqlite3.connect(self.path)) as db:
            status = db.execute(
                "SELECT status FROM gemini_budget_alerts "
                "WHERE grant_cycle=? AND threshold_nanos=?",
                ("pro-2026-12", self.config.threshold_nanos)).fetchone()[0]
        self.assertEqual(status, "sent")

    def test_delivery_failure_does_not_break_admission_and_retries(self):
        self.transport.status = 503
        self.transport.body = b'{"message":"unavailable"}'
        gate = self._sqlite_gate(
            budget_cents=510, global_concurrent=4, code_concurrent=4)
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "google")
        admission.release()
        self.assertEqual(len(self.transport.calls), 1)

        with closing(sqlite3.connect(self.path)) as db:
            status = db.execute(
                "SELECT status FROM gemini_budget_alerts").fetchone()[0]
        self.assertEqual(status, "failed")

        self.transport.status = 200
        self.transport.body = b'{"ok":true}'
        admission = gate.acquire(AUTH, "198.51.100.24")
        self.assertEqual(admission.provider, "google")
        admission.release()
        self.assertEqual(len(self.transport.calls), 2)

    def test_replenishment_above_threshold_rearms(self):
        gate = self._sqlite_gate(
            budget_cents=510, global_concurrent=4, code_concurrent=4)
        gate.acquire(AUTH, IP).release()
        self.assertEqual(len(self.transport.calls), 1)

        self.now += 61
        one_reserve = ReleaseGate.query_reserve_nanos()
        rearmed = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=one_reserve + budget_alert.cents_to_nanos(600),
            google_key_present=True, budget_alert_runner=self.runner,
            limits={"global_concurrent": 4, "code_concurrent": 4})
        rearmed.acquire(AUTH, "198.51.100.24").release()
        self.assertEqual(len(self.transport.calls), 1)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT COUNT(*) FROM gemini_budget_alerts").fetchone()[0]
        self.assertEqual(rows, 0)

        self.now += 61
        with closing(sqlite3.connect(self.path)) as db:
            spent_now = db.execute(
                "SELECT COALESCE(SUM(reserved_nanos), 0) FROM gemini_reservations "
                "WHERE grant_cycle=?",
                ("pro-2026-12",)).fetchone()[0]
        low_again = ReleaseGate(
            self.path, HASH, enabled=True, clock=lambda: self.now,
            durable_ledger=True, grant_cycle_id="pro-2026-12",
            budget_nanos=int(spent_now) + budget_alert.cents_to_nanos(510),
            google_key_present=True, budget_alert_runner=self.runner,
            limits={"global_concurrent": 4, "code_concurrent": 4})
        self.assertGreater(
            low_again.budget_nanos - int(spent_now), self.config.threshold_nanos)
        low_again.acquire(AUTH, "198.51.100.30").release()
        self.assertEqual(len(self.transport.calls), 2)

    def test_concurrent_claims_send_only_one_email(self):
        turso_transport = InMemoryTursoTransport()
        self.addCleanup(turso_transport.close)
        gate = self._turso_gate(
            budget_cents=510,
            turso_transport=turso_transport,
            global_concurrent=4, code_concurrent=4, guest_calls_day=0)

        def one(index):
            try:
                admission = gate.acquire(AUTH, f"198.51.100.{index}")
            except GateError:
                return None
            admission.release()
            return admission.provider

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, range(40, 44)))
        self.assertEqual(len(self.transport.calls), 1)

    def test_turso_confirmed_reserve_triggers_email(self):
        turso_transport = InMemoryTursoTransport()
        self.addCleanup(turso_transport.close)
        gate = self._turso_gate(
            budget_cents=510, turso_transport=turso_transport,
            global_concurrent=2, code_concurrent=2)
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "google")
        admission.release()
        self.assertEqual(len(self.transport.calls), 1)
        body = self.transport.calls[0]["body"]
        self.assertIn("pro-2026-12", body["text"])
        self.assertEqual(body["secret"], WEBHOOK_SECRET)
        self.assertNotIn("to", body)

    def test_sender_exception_never_surfaces_to_acquire(self):
        self.transport.error = budget_alert.BudgetAlertDeliveryError("boom")
        gate = self._sqlite_gate(budget_cents=510)
        admission = gate.acquire(AUTH, IP)
        self.assertEqual(admission.provider, "google")
        admission.release()

    def test_inactive_without_mail_env(self):
        env = {
            "LIVE_ENABLED": "1",
            "LIVE_ACCESS_CODE_HASH": HASH,
            "RELEASE_LEDGER_PATH": str(self.path),
            "GOOGLE_API_KEY": "fake-google-key",
            "GOOGLE_GRANT_CYCLE_ID": "pro-2026-12",
            "GOOGLE_BUDGET_USD_CENTS": "510",
            "RELEASE_LEDGER_DURABLE": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            gate = ReleaseGate.from_env()
            # from_env sets refresh_enabled; without webhook secrets, alerts stay off.
            admission = gate.acquire(AUTH, IP)
            self.assertEqual(admission.provider, "google")
            admission.release()
        self.assertEqual(len(self.transport.calls), 0)


if __name__ == "__main__":
    unittest.main()
