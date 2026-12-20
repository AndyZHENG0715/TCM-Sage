# Handoff

## Production rollout verified — 2026-12-07 HKT

Public stack is live with two-tier routing, durable Gemini spend via Turso, and event-driven low-budget owner email configured.

- Frontend: https://tcm-sage-sandy.vercel.app
- Backend: https://tcm-sage-api.onrender.com
- Render deploy `dep-dcaqt897lnhs73ch9gm0` → **live** on commit `1681bfa930ee88dbe686e3dc4b7b4437cb0b47b1` (`origin/main`)
- Budget: `GOOGLE_GRANT_CYCLE_ID=tcm-sage-allocation-001`, `GOOGLE_BUDGET_USD_CENTS=2989` (US$29.89 cumulative allocation; unchanged). Low-budget alert threshold defaults to `500` cents (US$5.00). When exhausted, coded traffic auto-falls back to `openrouter/free`.

## Confirmed in production (this verification pass)

| Check | Result |
| --- | --- |
| `/health` (Render + Vercel proxy) | HTTP 200, `status: ok`, `live_enabled: true` |
| Guest model / Coded model / Fallback | `openrouter/free` / `gemini-4-hydrogen` / `openrouter/free` |
| `gemini_spend_ready` | **true** (Render `/config` and Vercel `/api/backend/config`) |
| `gemini_ledger_backend` | **turso** |
| Render env | cycle id + 2989 cents unchanged; `BUDGET_ALERT_WEBHOOK_URL` + `BUDGET_ALERT_WEBHOOK_SECRET` added (existing keys preserved; `RELEASE_LEDGER_DURABLE` unset) |
| Invalid bearer `/query` | HTTP **401** (`Valid live access code required`) on Render and Vercel proxy |
| Public UI & graph search | `/` HTTP 200, `/system` HTTP 200, `/graph/search` HTTP 200 |
| Apps Script webhook (`TCM-Sage Budget Alert`) | Authorized (`MailApp`), Script Properties set, one labeled `[TEST]` email sent via `AppsScriptMailSender` (`{"ok":true}`) without modifying real budget or Turso alert state |
| Temp secret delivery files | deleted after rollout |

## Untested in this pass (by design)

- Valid-code end-to-end Gemini live query (would consume paid budget)
- Fresh guest OpenRouter live query
- Actual recipient inbox receipt of the `[TEST]` email (awaiting Andy's confirmation; T3 daily reminder preserved until confirmed)
- Real low-budget threshold crossing in production against Turso `gemini_budget_alerts`
- Exhausted Google credit vs local ledger divergence (shared billing caveat remains)

## Routing (unchanged)

- **Guest (no/blank Authorization):** `openrouter/free`
- **Valid code + Gemini ready:** direct `gemini-4-hydrogen` with Turso USD reservation against the grant cycle
- **Valid code + unsafe/exhausted/ledger failure:** fall back to `openrouter/free`
- **Invalid code:** HTTP 401 before any provider call

## Preserve

Local worktree remains on `feat/modernize-ui-ux` (with `HANDOFF.md` updated locally; backend alert commit `1681bfa` is pushed to `origin/main`). Reading-room UI redesign preserved. Do not disable the T3 daily fallback reminder until Andy confirms inbox delivery. Do not share access codes; rotate by replacing `LIVE_ACCESS_CODE_HASH`.

## Next (Andy)

1. Check `zian.zheng0715@gmail.com` for `[TEST] TCM-Sage owner budget alert verification (no budget change)` (and confirm it is not in Spam), then retire the T3 daily scheduled reminder.
2. Revoke/rotate the Render API key used during this rollout.
3. When a new US$10 credit is claimed and allocated here, raise `GOOGLE_BUDGET_USD_CENTS` (e.g. 2989 → 3989) without rotating `GOOGLE_GRANT_CYCLE_ID` if keeping the same cumulative ledger.
