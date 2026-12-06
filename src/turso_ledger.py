"""Turso SQL-over-HTTP durable Gemini USD reservation store.

Uses the official Turso/libSQL HTTP pipeline API (POST /v2/pipeline) with a
stdlib-only client so Render Free can keep Gemini spend durable without a
persistent local disk. See https://docs.turso.tech/sdk/http/reference

Reservation writes are atomic conditional INSERT...SELECT under BEGIN IMMEDIATE.
Unavailable, timed-out, or ambiguous writes raise TursoLedgerError so callers
fail closed (no Gemini spend). Idempotent retries of the same lease succeed
only when the stored reservation matches.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import urllib.error
import urllib.request


class TursoLedgerError(RuntimeError):
    """Turso is unavailable, timed out, or returned an ambiguous write result."""


@dataclass(frozen=True)
class ReserveResult:
    reserved: bool
    reserved_nanos: int = 0
    idempotent: bool = False
    cycle_spent_nanos: int = 0


def normalize_turso_http_url(database_url: str) -> str:
    raw = str(database_url or "").strip().rstrip("/")
    if not raw:
        raise TursoLedgerError("Turso database URL missing")
    if raw.startswith("libsql://"):
        return "https://" + raw[len("libsql://"):]
    if raw.startswith("turso://"):
        return "https://" + raw[len("turso://"):]
    if raw.startswith("https://"):
        return raw
    if raw.startswith("http://"):
        # Reject cleartext remote ledgers; spend safety depends on authenticated HTTPS.
        raise TursoLedgerError("Turso database URL must use HTTPS")
    raise TursoLedgerError("Turso database URL must be libsql://, turso://, or https://")


def _arg(value):
    if value is None:
        return {"type": "null", "value": None}
    if isinstance(value, bool):
        raise TursoLedgerError("boolean bind args are unsupported")
    if isinstance(value, int) and not isinstance(value, bool):
        return {"type": "integer", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, str):
        return {"type": "text", "value": value}
    raise TursoLedgerError("unsupported Turso bind arg type")


def _cell_value(cell):
    if cell is None:
        return None
    if isinstance(cell, dict):
        kind = cell.get("type")
        if kind == "null":
            return None
        if kind == "integer":
            return int(cell.get("value"))
        if kind == "float":
            return float(cell.get("value"))
        if kind == "text":
            return str(cell.get("value"))
        if kind == "blob":
            return cell.get("base64")
        if "value" in cell:
            return cell["value"]
    return cell


class TursoHttpClient:
    """Minimal authenticated client for Turso/libSQL POST /v2/pipeline."""

    def __init__(self, database_url: str, auth_token: str, *, timeout=3.0, transport=None):
        self.base_url = normalize_turso_http_url(database_url)
        self.auth_token = str(auth_token or "").strip()
        if not self.auth_token:
            raise TursoLedgerError("Turso auth token missing")
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise TursoLedgerError("Turso timeout must be positive")
        self._transport = transport or self._default_transport

    def _default_transport(self, url: str, body: bytes, headers: dict, timeout: float):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.getcode(), response.read()
        except urllib.error.HTTPError as error:
            payload = error.read() if hasattr(error, "read") else b""
            return int(error.code), payload
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            raise TursoLedgerError(f"Turso request failed: {error}") from None

    def pipeline(self, requests, *, baton=None):
        payload = {"requests": list(requests)}
        if baton:
            payload["baton"] = baton
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.auth_token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        status, raw = self._transport(
            self.base_url + "/v2/pipeline", body, headers, self.timeout)
        if status != 200:
            raise TursoLedgerError(f"Turso HTTP {status}")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TursoLedgerError("Turso returned non-JSON body") from error
        if not isinstance(parsed, dict) or "results" not in parsed:
            raise TursoLedgerError("Turso pipeline response missing results")
        results = parsed.get("results")
        if not isinstance(results, list) or len(results) != len(requests):
            raise TursoLedgerError("Turso pipeline result count mismatch")
        return parsed

    @staticmethod
    def execute(sql: str, args=None):
        stmt = {"sql": sql}
        if args is not None:
            stmt["args"] = [_arg(item) for item in args]
        return {"type": "execute", "stmt": stmt}

    @staticmethod
    def close():
        return {"type": "close"}

    @staticmethod
    def require_ok(result, *, label="statement"):
        if not isinstance(result, dict) or result.get("type") != "ok":
            message = "unknown"
            if isinstance(result, dict):
                error = result.get("error") or {}
                if isinstance(error, dict):
                    message = error.get("message") or message
            raise TursoLedgerError(f"Turso {label} failed: {message}")
        response = result.get("response") or {}
        if response.get("type") == "close":
            return {"affected_row_count": 0, "rows": [], "cols": []}
        if response.get("type") != "execute":
            raise TursoLedgerError(f"Turso {label} missing execute result")
        payload = response.get("result")
        if not isinstance(payload, dict):
            raise TursoLedgerError(f"Turso {label} missing result payload")
        return payload


class TursoGeminiLedger:
    """Durable Gemini nano-USD reservations backed by Turso HTTP SQL."""

    SCHEMA_STATEMENTS = (
        "CREATE TABLE IF NOT EXISTS gemini_reservations ("
        "lease TEXT PRIMARY KEY, grant_cycle TEXT NOT NULL, ts REAL NOT NULL, "
        "reserved_nanos INTEGER NOT NULL, active INTEGER NOT NULL)",
        "CREATE INDEX IF NOT EXISTS gemini_reservations_cycle "
        "ON gemini_reservations(grant_cycle)",
        "CREATE TABLE IF NOT EXISTS gemini_budget_alerts ("
        "grant_cycle TEXT NOT NULL, "
        "threshold_nanos INTEGER NOT NULL, "
        "budget_nanos INTEGER NOT NULL, "
        "remaining_nanos INTEGER NOT NULL, "
        "status TEXT NOT NULL, "
        "claim_id TEXT, "
        "updated_ts REAL NOT NULL, "
        "PRIMARY KEY (grant_cycle, threshold_nanos))",
    )

    STALE_CLAIM_SECONDS = 120.0

    def __init__(self, client: TursoHttpClient):
        self.client = client
        self._schema_lock = threading.Lock()
        self._schema_ready = False

    def _ensure_schema(self):
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            requests = [self.client.execute(sql) for sql in self.SCHEMA_STATEMENTS]
            requests.append(self.client.close())
            payload = self.client.pipeline(requests)
            for index, result in enumerate(payload["results"][:-1]):
                self.client.require_ok(result, label=f"schema[{index}]")
            self.client.require_ok(payload["results"][-1], label="close")
            self._schema_ready = True

    def _existing_reservation(self, lease_id: str):
        payload = self.client.pipeline([
            self.client.execute(
                "SELECT grant_cycle, reserved_nanos FROM gemini_reservations WHERE lease=?",
                (lease_id,)),
            self.client.close(),
        ])
        result = self.client.require_ok(payload["results"][0], label="idempotency select")
        self.client.require_ok(payload["results"][1], label="close")
        rows = result.get("rows") or []
        if not rows:
            return None
        row = rows[0]
        if not isinstance(row, list) or len(row) < 2:
            raise TursoLedgerError("Turso idempotency row shape invalid")
        return str(_cell_value(row[0])), int(_cell_value(row[1]))

    def cycle_spent_nanos(self, grant_cycle: str) -> int:
        if not grant_cycle:
            raise TursoLedgerError("grant cycle required")
        self._ensure_schema()
        payload = self.client.pipeline([
            self.client.execute(
                "SELECT COALESCE(SUM(reserved_nanos), 0) FROM gemini_reservations "
                "WHERE grant_cycle=?",
                (grant_cycle,)),
            self.client.close(),
        ])
        result = self.client.require_ok(payload["results"][0], label="cycle spent")
        self.client.require_ok(payload["results"][1], label="close")
        rows = result.get("rows") or []
        if not rows or not isinstance(rows[0], list) or not rows[0]:
            raise TursoLedgerError("Turso cycle spent row missing")
        return int(_cell_value(rows[0][0]) or 0)

    def try_reserve(self, *, lease_id: str, grant_cycle: str, ts: float,
                    need_nanos: int, budget_nanos: int) -> ReserveResult:
        if need_nanos <= 0 or budget_nanos <= 0 or not grant_cycle or not lease_id:
            raise TursoLedgerError("invalid Gemini reservation request")
        self._ensure_schema()

        existing = self._existing_reservation(lease_id)
        if existing is not None:
            cycle, nanos = existing
            if cycle == grant_cycle and nanos == need_nanos:
                spent = self.cycle_spent_nanos(grant_cycle)
                return ReserveResult(True, need_nanos, idempotent=True, cycle_spent_nanos=spent)
            raise TursoLedgerError("Turso reservation lease conflict")

        # One pipeline connection: BEGIN IMMEDIATE + conditional INSERT + COMMIT.
        # INSERT...SELECT only writes when current cycle spend + need <= budget.
        # SELECT spent in the same transaction after insert so callers can detect
        # threshold crossings (including jumps) without a racey second round-trip.
        requests = [
            self.client.execute("BEGIN IMMEDIATE"),
            self.client.execute(
                "INSERT INTO gemini_reservations "
                "(lease, grant_cycle, ts, reserved_nanos, active) "
                "SELECT ?, ?, ?, ?, 1 WHERE ("
                "SELECT COALESCE(SUM(reserved_nanos), 0) "
                "FROM gemini_reservations WHERE grant_cycle=?) + ? <= ?",
                (lease_id, grant_cycle, float(ts), int(need_nanos),
                 grant_cycle, int(need_nanos), int(budget_nanos)),
            ),
            self.client.execute(
                "SELECT COALESCE(SUM(reserved_nanos), 0) FROM gemini_reservations "
                "WHERE grant_cycle=?",
                (grant_cycle,)),
            self.client.execute("COMMIT"),
            self.client.close(),
        ]
        try:
            payload = self.client.pipeline(requests)
        except TursoLedgerError:
            # Ambiguous after a possible write: do not invent success; caller fails closed.
            raise

        self.client.require_ok(payload["results"][0], label="begin")
        insert = self.client.require_ok(payload["results"][1], label="conditional insert")
        spent_result = self.client.require_ok(payload["results"][2], label="cycle spent")
        self.client.require_ok(payload["results"][3], label="commit")
        self.client.require_ok(payload["results"][4], label="close")
        affected = int(insert.get("affected_row_count") or 0)
        spent_rows = spent_result.get("rows") or []
        spent = 0
        if spent_rows and isinstance(spent_rows[0], list) and spent_rows[0]:
            spent = int(_cell_value(spent_rows[0][0]) or 0)
        if affected == 1:
            return ReserveResult(True, need_nanos, idempotent=False, cycle_spent_nanos=spent)
        if affected == 0:
            return ReserveResult(False, 0, idempotent=False, cycle_spent_nanos=spent)
        raise TursoLedgerError("Turso reservation affected_row_count ambiguous")

    def clear_budget_alert_if_rearmed(self, *, grant_cycle: str, threshold_nanos: int) -> None:
        self._ensure_schema()
        payload = self.client.pipeline([
            self.client.execute(
                "DELETE FROM gemini_budget_alerts WHERE grant_cycle=? AND threshold_nanos=?",
                (grant_cycle, int(threshold_nanos))),
            self.client.close(),
        ])
        self.client.require_ok(payload["results"][0], label="clear alert")
        self.client.require_ok(payload["results"][1], label="close")

    def try_claim_budget_alert(self, *, grant_cycle: str, threshold_nanos: int,
                               budget_nanos: int, remaining_nanos: int, now: float,
                               claim_id: str,
                               stale_after: float = STALE_CLAIM_SECONDS) -> bool:
        """Atomically claim the low-budget alert for this cycle/threshold.

        Returns True only when this claim_id owns a 'sending' row and should deliver.
        """
        if not grant_cycle or not claim_id or threshold_nanos <= 0:
            raise TursoLedgerError("invalid budget alert claim")
        self._ensure_schema()
        stale_before = float(now) - float(stale_after)
        requests = [
            self.client.execute("BEGIN IMMEDIATE"),
            self.client.execute(
                "INSERT OR IGNORE INTO gemini_budget_alerts "
                "(grant_cycle, threshold_nanos, budget_nanos, remaining_nanos, "
                "status, claim_id, updated_ts) VALUES (?, ?, ?, ?, 'pending', NULL, ?)",
                (grant_cycle, int(threshold_nanos), int(budget_nanos),
                 int(remaining_nanos), float(now)),
            ),
            self.client.execute(
                "UPDATE gemini_budget_alerts "
                "SET status='sending', claim_id=?, budget_nanos=?, remaining_nanos=?, "
                "updated_ts=? WHERE grant_cycle=? AND threshold_nanos=? AND ("
                "status IN ('pending', 'failed') OR "
                "(status='sending' AND updated_ts < ?))",
                (claim_id, int(budget_nanos), int(remaining_nanos), float(now),
                 grant_cycle, int(threshold_nanos), stale_before),
            ),
            self.client.execute(
                "SELECT status, claim_id FROM gemini_budget_alerts "
                "WHERE grant_cycle=? AND threshold_nanos=?",
                (grant_cycle, int(threshold_nanos)),
            ),
            self.client.execute("COMMIT"),
            self.client.close(),
        ]
        payload = self.client.pipeline(requests)
        self.client.require_ok(payload["results"][0], label="alert begin")
        self.client.require_ok(payload["results"][1], label="alert insert")
        self.client.require_ok(payload["results"][2], label="alert claim update")
        select = self.client.require_ok(payload["results"][3], label="alert claim select")
        self.client.require_ok(payload["results"][4], label="alert commit")
        self.client.require_ok(payload["results"][5], label="close")
        rows = select.get("rows") or []
        if not rows or not isinstance(rows[0], list) or len(rows[0]) < 2:
            return False
        status = str(_cell_value(rows[0][0]) or "")
        owned = str(_cell_value(rows[0][1]) or "")
        return status == "sending" and owned == claim_id

    def mark_budget_alert_sent(self, *, grant_cycle: str, threshold_nanos: int,
                               claim_id: str, now: float) -> None:
        self._ensure_schema()
        payload = self.client.pipeline([
            self.client.execute(
                "UPDATE gemini_budget_alerts SET status='sent', updated_ts=? "
                "WHERE grant_cycle=? AND threshold_nanos=? AND claim_id=?",
                (float(now), grant_cycle, int(threshold_nanos), claim_id)),
            self.client.close(),
        ])
        self.client.require_ok(payload["results"][0], label="alert sent")
        self.client.require_ok(payload["results"][1], label="close")

    def mark_budget_alert_failed(self, *, grant_cycle: str, threshold_nanos: int,
                                 claim_id: str, now: float) -> None:
        self._ensure_schema()
        payload = self.client.pipeline([
            self.client.execute(
                "UPDATE gemini_budget_alerts SET status='failed', claim_id=NULL, updated_ts=? "
                "WHERE grant_cycle=? AND threshold_nanos=? AND claim_id=?",
                (float(now), grant_cycle, int(threshold_nanos), claim_id)),
            self.client.close(),
        ])
        self.client.require_ok(payload["results"][0], label="alert failed")
        self.client.require_ok(payload["results"][1], label="close")

    def mark_inactive(self, lease_id: str) -> None:
        """Best-effort concurrency bookkeeping; spend is never refunded."""
        if not lease_id:
            return
        try:
            self._ensure_schema()
            payload = self.client.pipeline([
                self.client.execute(
                    "UPDATE gemini_reservations SET active=0 WHERE lease=?",
                    (lease_id,)),
                self.client.close(),
            ])
            self.client.require_ok(payload["results"][0], label="release update")
            self.client.require_ok(payload["results"][1], label="close")
        except TursoLedgerError:
            # Release must not reopen spend; ignore remote release failures.
            return

    # Adapter surface used by BudgetAlertRunner (same names as SqliteBudgetAlertStore).
    def clear_if_rearmed(self, *, grant_cycle: str, threshold_nanos: int) -> None:
        self.clear_budget_alert_if_rearmed(
            grant_cycle=grant_cycle, threshold_nanos=threshold_nanos)

    def try_claim(self, *, grant_cycle: str, threshold_nanos: int, budget_nanos: int,
                  remaining_nanos: int, now: float, claim_id: str,
                  stale_after: float = STALE_CLAIM_SECONDS) -> bool:
        return self.try_claim_budget_alert(
            grant_cycle=grant_cycle, threshold_nanos=threshold_nanos,
            budget_nanos=budget_nanos, remaining_nanos=remaining_nanos,
            now=now, claim_id=claim_id, stale_after=stale_after)

    def mark_sent(self, *, grant_cycle: str, threshold_nanos: int, claim_id: str,
                  now: float) -> None:
        self.mark_budget_alert_sent(
            grant_cycle=grant_cycle, threshold_nanos=threshold_nanos,
            claim_id=claim_id, now=now)

    def mark_failed(self, *, grant_cycle: str, threshold_nanos: int, claim_id: str,
                    now: float) -> None:
        self.mark_budget_alert_failed(
            grant_cycle=grant_cycle, threshold_nanos=threshold_nanos,
            claim_id=claim_id, now=now)


class InMemoryTursoTransport:
    """Thread-safe fake Turso /v2/pipeline used by offline concurrency tests."""

    def __init__(self):
        import sqlite3
        self._sqlite3 = sqlite3
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.isolation_level = None
        self._txn = False
        self.force_error = None
        self.hang_seconds = 0.0
        self.calls = 0

    def close(self):
        with self._lock:
            self._conn.close()

    def __call__(self, url: str, body: bytes, headers: dict, timeout: float):
        import time
        self.calls += 1
        if self.hang_seconds:
            time.sleep(float(self.hang_seconds))
            if self.hang_seconds > timeout:
                raise TursoLedgerError("Turso request failed: timed out")
        if self.force_error is not None:
            if isinstance(self.force_error, Exception):
                raise self.force_error
            return int(self.force_error), b'{"error":"forced"}'
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, b'{"error":"bad json"}'
        requests = payload.get("requests") or []
        results = []
        with self._lock:
            for item in requests:
                results.append(self._run_one(item))
        return 200, json.dumps({"baton": None, "base_url": None, "results": results}).encode()

    def _run_one(self, item):
        kind = item.get("type")
        if kind == "close":
            if self._txn:
                self._conn.execute("ROLLBACK")
                self._txn = False
            return {"type": "ok", "response": {"type": "close"}}
        if kind != "execute":
            return {"type": "error", "error": {"message": "unsupported"}}
        sql = ((item.get("stmt") or {}).get("sql") or "").strip()
        args = []
        for raw in ((item.get("stmt") or {}).get("args") or []):
            args.append(_cell_value(raw) if isinstance(raw, dict) else raw)
        try:
            if sql.upper() == "BEGIN IMMEDIATE":
                self._conn.execute("BEGIN IMMEDIATE")
                self._txn = True
                return self._ok_execute(0, [], [])
            if sql.upper() == "COMMIT":
                self._conn.execute("COMMIT")
                self._txn = False
                return self._ok_execute(0, [], [])
            if sql.upper() == "ROLLBACK":
                self._conn.execute("ROLLBACK")
                self._txn = False
                return self._ok_execute(0, [], [])
            cursor = self._conn.execute(sql, args)
            rows = []
            cols = [{"name": description[0], "decltype": None}
                    for description in (cursor.description or [])]
            if cursor.description:
                for row in cursor.fetchall():
                    encoded = []
                    for value in row:
                        if value is None:
                            encoded.append({"type": "null", "value": None})
                        elif isinstance(value, int):
                            encoded.append({"type": "integer", "value": str(value)})
                        elif isinstance(value, float):
                            encoded.append({"type": "float", "value": value})
                        else:
                            encoded.append({"type": "text", "value": str(value)})
                    rows.append(encoded)
            return self._ok_execute(cursor.rowcount if cursor.rowcount >= 0 else 0, cols, rows)
        except self._sqlite3.Error as error:
            return {"type": "error", "error": {"message": str(error)}}

    @staticmethod
    def _ok_execute(affected, cols, rows):
        return {
            "type": "ok",
            "response": {
                "type": "execute",
                "result": {
                    "cols": cols,
                    "rows": rows,
                    "affected_row_count": affected,
                    "last_insert_rowid": None,
                },
            },
        }
