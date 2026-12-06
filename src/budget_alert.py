"""Event-driven owner email when Gemini remaining budget crosses a low threshold.

Turso has no documented native webhook→email product for app tables; this module
runs in-process after a confirmed reservation. Delivery is best-effort: failures
never raise into admission/inference. Durable claim rows prevent duplicate sends
across concurrency and restarts; raising the ceiling until remaining is above
the threshold clears the claim so the next crossing can notify again. Recoverable
delivery failures leave a retryable claim for later activity.

Mail goes through a personal Google Apps Script web app (MailApp). The owner
recipient is fixed in Script Properties; Render only holds the web-app URL and
shared secret. The secret travels in the JSON body (Apps Script cannot read
request headers) and is never attached to redirect URLs or forwarded on the
ContentService follow-up GET.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import secrets
import sqlite3
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import (
    HTTPDefaultErrorHandler,
    HTTPErrorProcessor,
    HTTPHandler,
    HTTPSHandler,
    OpenerDirector,
    Request,
)


DEFAULT_THRESHOLD_USD_CENTS = 500  # US$5.00
SEND_TIMEOUT_SECONDS = 3.0
STALE_CLAIM_SECONDS = 120.0
MAX_REDIRECTS = 5
_SENSITIVE_HEADERS = frozenset({
    "authorization",
    "proxy-authorization",
    "cookie",
    "cookie2",
})


class BudgetAlertDeliveryError(RuntimeError):
    """Mail webhook rejected the send or was unreachable (retryable)."""


@dataclass(frozen=True)
class BudgetAlertConfig:
    webhook_url: str
    webhook_secret: str
    threshold_nanos: int
    timeout_seconds: float = SEND_TIMEOUT_SECONDS

    @property
    def ready(self) -> bool:
        return bool(
            self.webhook_url
            and self.webhook_secret
            and self.threshold_nanos > 0
            and self.webhook_url.lower().startswith("https://")
        )


def cents_to_nanos(cents: int) -> int:
    return int(cents) * 10_000_000


def nanos_to_usd_string(nanos: int) -> str:
    dollars = int(nanos) / 1_000_000_000
    return f"${dollars:.2f}"


def load_budget_alert_config(environ=None) -> BudgetAlertConfig | None:
    env = environ if environ is not None else os.environ
    webhook_url = (env.get("BUDGET_ALERT_WEBHOOK_URL") or "").strip()
    webhook_secret = (env.get("BUDGET_ALERT_WEBHOOK_SECRET") or "").strip()
    raw_threshold = (
        env.get("BUDGET_ALERT_THRESHOLD_USD_CENTS") or str(DEFAULT_THRESHOLD_USD_CENTS)
    ).strip()
    try:
        threshold_cents = int(raw_threshold)
    except ValueError:
        return None
    if threshold_cents <= 0:
        return None
    config = BudgetAlertConfig(
        webhook_url=webhook_url,
        webhook_secret=webhook_secret,
        threshold_nanos=cents_to_nanos(threshold_cents),
    )
    return config if config.ready else None


def build_alert_message(*, grant_cycle: str, budget_nanos: int, remaining_nanos: int,
                        threshold_nanos: int) -> tuple[str, str]:
    subject = "TCM-Sage Gemini budget at or below US$5"
    if threshold_nanos != cents_to_nanos(DEFAULT_THRESHOLD_USD_CENTS):
        subject = (
            "TCM-Sage Gemini budget at or below "
            + nanos_to_usd_string(threshold_nanos)
        )
    body = (
        "TCM-Sage Gemini remaining budget crossed the low-balance threshold.\n\n"
        f"Grant cycle: {grant_cycle}\n"
        f"Configured ceiling: {nanos_to_usd_string(budget_nanos)}\n"
        f"Remaining after reservation: {nanos_to_usd_string(remaining_nanos)}\n"
        f"Threshold: {nanos_to_usd_string(threshold_nanos)}\n\n"
        "When you allocate more credit to this site, raise GOOGLE_BUDGET_USD_CENTS "
        "on Render (keep the same GOOGLE_GRANT_CYCLE_ID to preserve spend history). "
        "After remaining rises above the threshold, the next crossing will email again.\n"
    )
    return subject, body


def _headers_without_secrets(headers: dict) -> dict:
    cleaned = {}
    for key, value in (headers or {}).items():
        if str(key).lower() in _SENSITIVE_HEADERS:
            continue
        cleaned[key] = value
    return cleaned


def _assert_https(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise BudgetAlertDeliveryError("webhook URL must be https")


def _opener_without_redirects() -> OpenerDirector:
    """Opener that surfaces 3xx as HTTPError instead of auto-following."""
    opener = OpenerDirector()
    opener.add_handler(HTTPHandler())
    opener.add_handler(HTTPSHandler())
    opener.add_handler(HTTPDefaultErrorHandler())
    opener.add_handler(HTTPErrorProcessor())
    return opener


def post_json_no_secret_redirect(
    url: str,
    body: bytes,
    headers: dict,
    timeout: float,
    *,
    open_url: Callable | None = None,
) -> tuple[int, bytes]:
    """POST JSON, follow Apps Script ContentService redirects without forwarding secrets.

    Google Apps Script web apps run doPost on the first POST, then answer with
    HTTP 302 to a one-time googleusercontent URL that must be fetched with GET.
    Sensitive headers are stripped on every hop; the JSON body (including the
    shared secret) is sent only on the initial POST, never rewritten onto the
    redirect URL.
    """
    _assert_https(url)
    open_response = open_url or _opener_without_redirects().open
    current_url = url
    method = "POST"
    current_body: bytes | None = body
    current_headers = dict(headers)
    for _ in range(MAX_REDIRECTS + 1):
        request = Request(
            current_url,
            data=current_body,
            headers=current_headers,
            method=method,
        )
        try:
            with open_response(request, timeout=timeout) as response:
                status = int(getattr(response, "status", None) or response.getcode())
                if 200 <= status < 300:
                    return status, response.read()
                location = response.headers.get("Location") or ""
                if status not in {301, 302, 303, 307, 308}:
                    return status, response.read() if hasattr(response, "read") else b""
        except HTTPError as error:
            status = int(error.code)
            if status not in {301, 302, 303, 307, 308}:
                raw = error.read() if hasattr(error, "read") else b""
                return status, raw
            location = error.headers.get("Location") if error.headers else ""
        except (URLError, TimeoutError, OSError, ValueError) as error:
            raise BudgetAlertDeliveryError(f"webhook request failed: {error}") from None

        if not location:
            raise BudgetAlertDeliveryError(f"webhook HTTP {status} without Location")
        next_url = urljoin(current_url, location)
        _assert_https(next_url)
        # Apps Script ContentService: follow with GET, never re-POST body/secret
        # and never place the secret on the redirect URL.
        current_url = next_url
        method = "GET"
        current_body = None
        current_headers = _headers_without_secrets(current_headers)
        current_headers.pop("Content-Type", None)
        current_headers.pop("Content-Length", None)
    raise BudgetAlertDeliveryError("webhook exceeded redirect limit")


class AppsScriptMailSender:
    """POST subject/text to a personal Apps Script MailApp webhook (stdlib only)."""

    def __init__(self, webhook_url: str, webhook_secret: str, *,
                 timeout=SEND_TIMEOUT_SECONDS, transport=None):
        self.webhook_url = str(webhook_url or "").strip()
        self.webhook_secret = str(webhook_secret or "").strip()
        if not self.webhook_url or not self.webhook_secret:
            raise BudgetAlertDeliveryError("webhook URL/secret missing")
        if not self.webhook_url.lower().startswith("https://"):
            raise BudgetAlertDeliveryError("webhook URL must be https")
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise BudgetAlertDeliveryError("webhook timeout must be positive")
        self._transport = transport or post_json_no_secret_redirect

    def send(self, *, subject: str, text: str,
             idempotency_key: str | None = None) -> None:
        payload = {
            "secret": self.webhook_secret,
            "subject": subject,
            "text": text,
        }
        if idempotency_key:
            payload["idempotency_key"] = idempotency_key[:256]
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        status, raw = self._transport(
            self.webhook_url,
            json.dumps(payload).encode("utf-8"),
            headers,
            self.timeout,
        )
        if status in {408, 425, 429, 500, 502, 503, 504}:
            raise BudgetAlertDeliveryError(f"webhook HTTP {status} (retryable)")
        if status != 200:
            raise BudgetAlertDeliveryError(f"webhook HTTP {status}")
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BudgetAlertDeliveryError("webhook returned non-JSON body") from None
        if not isinstance(parsed, dict) or parsed.get("ok") is not True:
            retryable = bool(isinstance(parsed, dict) and parsed.get("retryable"))
            detail = ""
            if isinstance(parsed, dict) and parsed.get("error"):
                detail = f": {parsed.get('error')}"
            suffix = " (retryable)" if retryable else ""
            raise BudgetAlertDeliveryError(f"webhook rejected send{detail}{suffix}")


SQLITE_ALERT_DDL = (
    "CREATE TABLE IF NOT EXISTS gemini_budget_alerts ("
    "grant_cycle TEXT NOT NULL, "
    "threshold_nanos INTEGER NOT NULL, "
    "budget_nanos INTEGER NOT NULL, "
    "remaining_nanos INTEGER NOT NULL, "
    "status TEXT NOT NULL, "
    "claim_id TEXT, "
    "updated_ts REAL NOT NULL, "
    "PRIMARY KEY (grant_cycle, threshold_nanos))"
)


class SqliteBudgetAlertStore:
    """Local durable alert claims for RELEASE_LEDGER_DURABLE SQLite ledgers."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.connection.execute(SQLITE_ALERT_DDL)

    def clear_if_rearmed(self, *, grant_cycle: str, threshold_nanos: int) -> None:
        self.connection.execute(
            "DELETE FROM gemini_budget_alerts WHERE grant_cycle=? AND threshold_nanos=?",
            (grant_cycle, int(threshold_nanos)))

    def try_claim(self, *, grant_cycle: str, threshold_nanos: int, budget_nanos: int,
                  remaining_nanos: int, now: float, claim_id: str,
                  stale_after: float = STALE_CLAIM_SECONDS) -> bool:
        self.connection.execute(
            "INSERT OR IGNORE INTO gemini_budget_alerts "
            "(grant_cycle, threshold_nanos, budget_nanos, remaining_nanos, status, claim_id, updated_ts) "
            "VALUES (?, ?, ?, ?, 'pending', NULL, ?)",
            (grant_cycle, int(threshold_nanos), int(budget_nanos), int(remaining_nanos), float(now)))
        stale_before = float(now) - float(stale_after)
        cursor = self.connection.execute(
            "UPDATE gemini_budget_alerts "
            "SET status='sending', claim_id=?, budget_nanos=?, remaining_nanos=?, updated_ts=? "
            "WHERE grant_cycle=? AND threshold_nanos=? AND ("
            "status IN ('pending', 'failed') OR "
            "(status='sending' AND updated_ts < ?))",
            (claim_id, int(budget_nanos), int(remaining_nanos), float(now),
             grant_cycle, int(threshold_nanos), stale_before))
        if cursor.rowcount == 1:
            return True
        row = self.connection.execute(
            "SELECT status, claim_id FROM gemini_budget_alerts "
            "WHERE grant_cycle=? AND threshold_nanos=?",
            (grant_cycle, int(threshold_nanos))).fetchone()
        return bool(row and row[0] == "sending" and row[1] == claim_id)

    def mark_sent(self, *, grant_cycle: str, threshold_nanos: int, claim_id: str, now: float) -> None:
        self.connection.execute(
            "UPDATE gemini_budget_alerts SET status='sent', updated_ts=? "
            "WHERE grant_cycle=? AND threshold_nanos=? AND claim_id=?",
            (float(now), grant_cycle, int(threshold_nanos), claim_id))

    def mark_failed(self, *, grant_cycle: str, threshold_nanos: int, claim_id: str, now: float) -> None:
        self.connection.execute(
            "UPDATE gemini_budget_alerts SET status='failed', claim_id=NULL, updated_ts=? "
            "WHERE grant_cycle=? AND threshold_nanos=? AND claim_id=?",
            (float(now), grant_cycle, int(threshold_nanos), claim_id))


@dataclass
class BudgetAlertRunner:
    """Coordinates threshold check, durable claim, and Apps Script delivery."""

    config: BudgetAlertConfig
    sender: AppsScriptMailSender

    def maybe_notify(self, *, grant_cycle: str, budget_nanos: int, spent_nanos: int,
                     now: float, store) -> str | None:
        """Return 'sent', 'skipped', 'claimed_failed', or None when inactive.

        `store` must provide clear_if_rearmed / try_claim / mark_sent / mark_failed.
        """
        if not self.config.ready or not grant_cycle or budget_nanos <= 0:
            return None
        remaining = int(budget_nanos) - int(spent_nanos)
        threshold = self.config.threshold_nanos
        if remaining > threshold:
            store.clear_if_rearmed(grant_cycle=grant_cycle, threshold_nanos=threshold)
            return "skipped"
        claim_id = secrets.token_hex(16)
        claimed = store.try_claim(
            grant_cycle=grant_cycle,
            threshold_nanos=threshold,
            budget_nanos=budget_nanos,
            remaining_nanos=remaining,
            now=now,
            claim_id=claim_id,
        )
        if not claimed:
            return "skipped"
        subject, body = build_alert_message(
            grant_cycle=grant_cycle,
            budget_nanos=budget_nanos,
            remaining_nanos=remaining,
            threshold_nanos=threshold,
        )
        try:
            self.sender.send(
                subject=subject,
                text=body,
                idempotency_key=f"{grant_cycle}:{threshold}:{claim_id}",
            )
        except BudgetAlertDeliveryError:
            store.mark_failed(
                grant_cycle=grant_cycle, threshold_nanos=threshold,
                claim_id=claim_id, now=now)
            return "claimed_failed"
        store.mark_sent(
            grant_cycle=grant_cycle, threshold_nanos=threshold,
            claim_id=claim_id, now=now)
        return "sent"


def runner_from_env(environ=None, *, transport=None) -> BudgetAlertRunner | None:
    config = load_budget_alert_config(environ)
    if config is None:
        return None
    return BudgetAlertRunner(
        config=config,
        sender=AppsScriptMailSender(
            config.webhook_url,
            config.webhook_secret,
            timeout=config.timeout_seconds,
            transport=transport,
        ),
    )


# Minimal Apps Script (copy into a personal script.google.com project). Owner
# recipient is fixed in Script Properties — request bodies cannot change it.
APPS_SCRIPT_MAIL_WEBHOOK = r'''
function doPost(e) {
  var props = PropertiesService.getScriptProperties();
  var expected = props.getProperty('BUDGET_ALERT_WEBHOOK_SECRET');
  var owner = props.getProperty('BUDGET_ALERT_TO');
  function json(obj) {
    return ContentService
      .createTextOutput(JSON.stringify(obj))
      .setMimeType(ContentService.MimeType.JSON);
  }
  try {
    if (!expected || !owner) {
      return json({ok: false, error: 'misconfigured', retryable: false});
    }
    if (!e || !e.postData || !e.postData.contents) {
      return json({ok: false, error: 'bad_request', retryable: false});
    }
    var body = JSON.parse(e.postData.contents);
    if (!body || body.secret !== expected) {
      return json({ok: false, error: 'unauthorized', retryable: false});
    }
    var subject = String(body.subject || 'TCM-Sage alert');
    var text = String(body.text || '');
    // Recipient is fixed server-side; ignore any body.to / body.from.
    MailApp.sendEmail(owner, subject, text);
    return json({ok: true});
  } catch (err) {
    return json({ok: false, error: 'send_failed', retryable: true});
  }
}
'''.strip() + "\n"
