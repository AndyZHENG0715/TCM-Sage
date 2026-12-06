# Public release operations

Goal: a public HTTPS replay with optional guest live research via OpenRouter `openrouter/free`, optional code-gated Gemini (`gemini-4-hydrogen`) research bounded by a durable USD ledger (Turso on Render Free, or local durable SQLite), original citations and graph navigation. Acceptance means replay/source/graph routes work, invalid access codes are denied before provider calls, guest free-router and coded Gemini quotas stay correctly isolated, coded traffic falls back to the free router when Gemini spend is unsafe, exhausted, or the durable ledger is unavailable/ambiguous, and live output completes with valid source IDs or retrieved-excerpt fallback. Free hosts and model quotas can interrupt availability.

## Current deployment

- Frontend: https://tcm-sage-sandy.vercel.app , Vercel Hobby project `tcm-sage`, root `web`, build `npm run build`. Server-only `BACKEND_URL=https://tcm-sage-api.onrender.com`. No provider credentials belong in Vercel or NEXT_PUBLIC variables.
- Backend: https://tcm-sage-api.onrender.com , Render Free service `srv-dbe2k47b9u1s73bvd3ng`, Python3.13.15, one worker. Build: `pip install -r requirements-release.txt && python scripts/restore_bge_index.py --source deploy/bge-m3 --destination vectorstore/release-bge`. Start: `uvicorn release_api:app --app-dir src --host 0.0.0.0 --port $PORT --workers 1`.
- Both follow main. Provider credentials were uploaded only to the explicitly authorized Render service using a service-only file; original .env was not uploaded. Local ignored `.env.release-access` contains the project access code. Share it privately with intended testers; never commit it or put it in a URL.

## Live controls

Backend environment:

| Variable | Purpose |
| --- | --- |
| `SILICONFLOW_API_KEY` | Embeddings/rerank |
| `OPENROUTER_API_KEY` | Guest + coded free-router fallback |
| `GOOGLE_API_KEY` | Coded Gemini path |
| `BGE_INDEX_PATH` | `vectorstore/release-bge` |
| `LIVE_ENABLED` | `1` to admit live queries |
| `LIVE_ACCESS_CODE_HASH` | SHA-256 of the access code |
| `GOOGLE_GRANT_CYCLE_ID` | Local budget window id for the claimed Pro credit grant |
| `GOOGLE_BUDGET_USD_CENTS` | TCM-Sage USD ceiling in cents for that grant cycle |
| `TURSO_DATABASE_URL` | Turso/libSQL URL (`libsql://…` / `https://…`) for durable Gemini USD reservations |
| `TURSO_AUTH_TOKEN` | Turso DB auth token |
| `TURSO_TIMEOUT_SECONDS` | Optional Turso HTTP timeout seconds (default `3`) |
| `RELEASE_LEDGER_PATH` | Local SQLite admissions/rate limits (and Gemini only without Turso + durable flag) |
| `RELEASE_LEDGER_DURABLE` | `1` only when the local SQLite path is on persistent storage (alternative to Turso) |
| `BUDGET_ALERT_WEBHOOK_URL` | Optional. Personal Google Apps Script web-app `/exec` URL for owner low-budget email |
| `BUDGET_ALERT_WEBHOOK_SECRET` | Optional. Shared secret (same value as Apps Script property `BUDGET_ALERT_WEBHOOK_SECRET`) |
| `BUDGET_ALERT_THRESHOLD_USD_CENTS` | Optional. Default `500` (US$5). Alert when remaining <= this after a confirmed reservation |
| `RELEASE_*` | Optional tighter count caps |
| `ALLOWED_ORIGINS` | CORS allowlist |

Fixed IDs: retrieval `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`; guest chat `openrouter/free`; coded chat `gemini-4-hydrogen`. OpenRouter request provider price ceilings remain zero. Gemini paid-tier rates used for reservations (2026-12-06): input **US$1.50 / 1M**, output including thinking **US$7.50 / 1M** ([pricing](https://aistudio.google.com/docs/pricing), [model](https://aistudio.google.com/docs/models/gemini-4-hydrogen), [thinking](https://aistudio.google.com/docs/thinking)).

### Two-tier admission

- Guests: separate `guest_ip_day` (default 5) and `guest_calls_day` (default 500 upstream OpenRouter calls, reserved at 3 calls per admitted question).
- Valid codes: when a durable Gemini backend is ready (`TURSO_DATABASE_URL`+`TURSO_AUTH_TOKEN`, or `RELEASE_LEDGER_DURABLE=1`), plus `GOOGLE_GRANT_CYCLE_ID`, `GOOGLE_BUDGET_USD_CENTS>0`, and `GOOGLE_API_KEY`, admit Gemini and atomically reserve a conservative nano-USD worst-case for classify+answer+verify (including thinking headroom). Reservations are never refunded.
- If Gemini is not safely configured, the grant-cycle budget is exhausted, or Turso is unavailable/ambiguous, valid codes fall back to `openrouter/free` and consume the shared free-router call budget. Invalid codes still return 401.
- Coded count ceilings ignore pure guest admissions. Shared `global_concurrent` still applies across guest and coded traffic.

### Owner low-budget email (event-driven)

After a **confirmed** Gemini reservation (Turso or durable SQLite), if remaining grant-cycle budget is **at or below US$5** (including a single reservation that jumps across the line), the API best-effort POSTs `{secret,subject,text}` to a **personal Google Apps Script** web app that sends mail with `MailApp` from your Google account. Delivery failures never block or fail inference; recoverable failures leave a durable claim so a later coded query can retry. One successful email per low episode: the Turso/SQLite `gemini_budget_alerts` row stays `sent` until remaining rises **above** the threshold again (typically after raising `GOOGLE_BUDGET_USD_CENTS`), which clears the row and re-arms the next crossing.

Turso does **not** document a native app-table webhook→email product for this. Official surfaces cover SQL-over-HTTP, optional `/beta/listen` change streams (not on all Free/AWS plans), and CDC for self-hosted tursoDB — none send owner mail by themselves ([HTTP reference](https://docs.turso.tech/sdk/http/reference), [CDC](https://docs.turso.tech/tursodb/cdc)). This path is therefore in-process after reservation.

No Resend account, custom domain, or SMTP setup is required. The owner inbox is **fixed in Apps Script Script Properties** (`BUDGET_ALERT_TO`); the API never chooses the recipient. The shared secret lives only in Script Properties and Render — never in git, Vercel, or chat. Apps Script cannot read HTTP headers, so the secret is in the JSON body; the Python client follows ContentService `302` with a bare GET and does **not** forward `Authorization` / `Cookie` or rewrite the secret onto the redirect URL. Success requires HTTP 200 and JSON `{"ok":true}`; `ok:false` / non-JSON / 5xx leave a retryable claim.

**One-time personal Google account setup:**

1. Sign into your personal Google account → [script.google.com](https://script.google.com) → **New project**.
2. Replace the stub with the minimal `doPost` in [`src/budget_alert.py`](../src/budget_alert.py) (`APPS_SCRIPT_MAIL_WEBHOOK`), or paste:

```javascript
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
```

3. **Project Settings → Script properties** → add:
   - `BUDGET_ALERT_TO` = your inbox (the only recipient; must be an address `MailApp` may send to from this account — typically that same Gmail).
   - `BUDGET_ALERT_WEBHOOK_SECRET` = a long random string (password manager). Same value will go on Render.
4. **Deploy → New deployment → Web app**:
   - Execute as: **Me**
   - Who has access: **Anyone** (Render has no Google login; auth is the shared secret in the JSON body)
   - Deploy, approve the MailApp permission prompt once, copy the `/exec` URL.
5. Set Render secrets only (never Vercel / git / chat): `BUDGET_ALERT_WEBHOOK_URL` = that `/exec` URL, `BUDGET_ALERT_WEBHOOK_SECRET` = the same Script property value. Optional: `BUDGET_ALERT_THRESHOLD_USD_CENTS=500`.
6. Deploy a build that includes this alert hook. Until both secrets are present, alerts stay inactive; keep any external scheduled reminder as fallback until one real low-budget email arrives.

### Durability and shared billing

Render Free filesystems are ephemeral. **Preferred:** store Gemini USD reservations in Turso Free over HTTPS using the official SQL-over-HTTP pipeline ([HTTP reference](https://docs.turso.tech/sdk/http/reference), [libSQL](https://docs.turso.tech/libsql)). Local SQLite at `RELEASE_LEDGER_PATH` still holds admission/rate-limit counts and may reset on instance replacement; that does not re-open the Gemini ceiling when Turso is configured.

**Do not set `RELEASE_LEDGER_DURABLE=1` on ephemeral storage.** That flag is only for hosts with a persistent local SQLite volume when Turso is not used. Without Turso or a durable local ledger, coded users automatically stay on the free-router fallback.

The ledger cannot see other projects on the same Google Cloud billing account. Google AI Pro promotional credits are drawn before prepaid balance once billing is linked ([plan credits](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio)). Set `GOOGLE_BUDGET_USD_CENTS` to the share allocated to TCM-Sage for the current `GOOGLE_GRANT_CYCLE_ID`, and rotate the cycle id when a new monthly grant should start a fresh local budget.

### Stop / rotate

To stop new live admission, set `LIVE_ENABLED=0` in Render and apply the environment deployment. Existing streams may finish. Removing provider keys fails the corresponding inference path closed. Rotate a leaked tester code by replacing `LIVE_ACCESS_CODE_HASH` and privately distributing the new code. Never disable TLS or remove the gate to troubleshoot availability.

## Index portability

The committed portable artifact has12204float32vectors (1024dimensions), original source IDs/text/metadata and SHA256 manifests. Restore builds native Linux HNSW offline with network denied; it never uses a provider key. Do not copy Windows HNSW binaries. Original raw corpus hashes are preserved, with a declared canonical JSON hash for Git file-line-ending normalization. Content/metadata changes still fail integrity checks. If resuming a partially written destination, use `--resume` only for the matching portable manifest; it verifies existing records before adding missing ones.

## Expected limitations

Render Free sleeps after inactivity; first live requests can take50seconds or more. Frontend proxy allows240seconds; provider/stream limits are shorter and failures show a safe message. Replay stays independent. A verifier badge is fallible source-faithfulness feedback, not clinical validation. Six selected sources may contain contraindications and historical dosage language; preserve negation and inspect originals. Use only non-identifying historical research questions. See RELEASE_VERIFICATION.md for observed tests and remaining checks.

## Deploy steps for two-tier Gemini (when authorized)

1. Restore/build from the intended release branch; keep Vercel free of provider secrets.
2. Create a Turso Free database + DB token. Put `TURSO_DATABASE_URL` and `TURSO_AUTH_TOKEN` only in Render secrets (not chat, git, or Vercel).
3. Set `LIVE_ENABLED=0` while configuring secrets: `SILICONFLOW_API_KEY`, `OPENROUTER_API_KEY`, `GOOGLE_API_KEY`, `LIVE_ACCESS_CODE_HASH`, `BGE_INDEX_PATH`, `GOOGLE_GRANT_CYCLE_ID`, `GOOGLE_BUDGET_USD_CENTS`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, optional `TURSO_TIMEOUT_SECONDS`, `RELEASE_LEDGER_PATH` (ephemeral OK for admissions), `ALLOWED_ORIGINS`. Leave `RELEASE_LEDGER_DURABLE` unset on Render Free.
4. Apply env, confirm `/health` and `/config` (`coded_model=gemini-4-hydrogen`, `guest_model=openrouter/free`, `gemini_spend_ready` true, `gemini_ledger_backend`=`turso`).
5. Set `LIVE_ENABLED=1`. Verify: guest question → free router; valid code → Gemini; exhausted budget → free-router fallback; Turso down/timeout → free-router fallback; invalid code → 401; replay still works with live off.
