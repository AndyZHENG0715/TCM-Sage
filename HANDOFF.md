# Handoff

## Two-tier guest free + coded Gemini — 2026-12-06 HKT

Local worktree on `feat/modernize-ui-ux`. Guests (no access code) use OpenRouter `openrouter/free`. Valid project codes use direct Google Gemini API `gemini-4-hydrogen` for classification, generation and verification when a **durable** USD ledger and grant-cycle budget are configured. If Gemini spend is unsafe or the cycle budget is exhausted, coded users fall back to `openrouter/free` before any Google spend; invalid codes are still rejected. Reading-room UI redesign remains in the same checkout and is preserved.

## Authorization and current goal

Andy confirmed the monthly Google AI Pro **US$10** promotional credit is claimed, and chose **Turso** for the durable Gemini budget ledger so Render Free can stay without a paid persistent disk. This pass implements Turso SQL-over-HTTP reservations (stdlib client, official `/v2/pipeline`), atomic conditional + idempotent writes, fail-closed free-router fallback on unavailable/ambiguous Turso results, mocked tests and ops docs only. Do not publish, push, deploy, make real provider calls, read secrets, or change billing accounts from this sub-agent turn.

## Official Gemini pricing cited (2026-12-06)

Paid-tier `gemini-4-hydrogen` (Standard):

| Feature | Paid USD / 1M tokens |
| --- | --- |
| Input | **$1.50** |
| Output (including thinking tokens) | **$7.50** |
| Implicit context caching | $0.075 (explicit caching not supported) |

Sources: [Gemini Developer API pricing](https://aistudio.google.com/docs/pricing), [gemini-4-hydrogen model card](https://aistudio.google.com/docs/models/gemini-4-hydrogen), [Thinking guide](https://aistudio.google.com/docs/thinking) (thinking tokens bill as output; `maxOutputTokens` includes thought + visible text). Google AI Pro monthly **US$10** Cloud credits: [plan credits](https://aistudio.google.com/learn/use-google-ai-plan-credits-in-ai-studio), [Google AI plans](https://aistudio.google.com/docs/google-ai-plans). Credits apply after a prepaid billing balance is active; promotional credits are drawn before prepaid funds; each monthly grant lasts 12 months and can accumulate.

## Routing

- **Guest (no/blank Authorization):** `openrouter/free`; reserves 3 upstream OpenRouter calls against `guest_calls_day` (default 500). `guest_ip_day` default 5.
- **Valid code + Gemini ready:** direct `GOOGLE_API_KEY` → `gemini-4-hydrogen` for classify/answer/verify. Reserves conservative nano-USD for all three stages (input + max output including thinking) against `GOOGLE_BUDGET_USD_CENTS` for `GOOGLE_GRANT_CYCLE_ID`. No refund on errors/interrupts.
- **Valid code + Gemini not ready or budget exhausted:** fall back to `openrouter/free` and also reserve against the shared free-router call budget. Still counts toward coded rate/day/month ceilings.
- **Invalid code:** HTTP 401 before any provider call.

## Gemini spend safety (mandatory)

Gemini spend is enabled only when **all** of these are true:

1. A durable Gemini backend is configured:
   - **Preferred on Render Free:** `TURSO_DATABASE_URL` + `TURSO_AUTH_TOKEN` (SQL over HTTPS; no local persistent disk), or
   - **Alternative:** `RELEASE_LEDGER_DURABLE=1` with `RELEASE_LEDGER_PATH` on persistent storage
2. `GOOGLE_GRANT_CYCLE_ID` non-empty (e.g. `pro-2026-12` for the current credit grant window)
3. `GOOGLE_BUDGET_USD_CENTS` > 0 (TCM-Sage share of the Pro credit; `1000` = US$10.00)
4. `GOOGLE_API_KEY` present in the process environment

Without that set, coded traffic uses the free-router fallback and **does not** call Google. Do **not** set `RELEASE_LEDGER_DURABLE=1` on Render Free ephemeral disk. Turso remote reservations survive instance replacement; local SQLite admission/rate counts may still reset and that is acceptable.

Turso writes use an atomic conditional `INSERT...SELECT` under `BEGIN IMMEDIATE` via the official HTTP pipeline ([SQL over HTTP](https://docs.turso.tech/sdk/http/reference)). Same-lease retries are idempotent when the stored cycle/nanos match. Unavailable, timed-out, or ambiguous Turso results **fail closed** to `openrouter/free` before any Google spend.

Shared-billing caveat: the local/Turso ledger only bounds TCM-Sage reservations. Other apps on the same Google Cloud billing account can still consume the Pro credit. Set `GOOGLE_BUDGET_USD_CENTS` to the amount you are willing to allocate to this service for the grant cycle.

## Exact environment names

| Name | Role |
| --- | --- |
| `LIVE_ENABLED` | `1` to admit live queries |
| `LIVE_ACCESS_CODE_HASH` | SHA-256 hex of the project access code |
| `OPENROUTER_API_KEY` | Guest + coded free-router fallback |
| `SILICONFLOW_API_KEY` | Embedding/rerank (unchanged) |
| `BGE_INDEX_PATH` | Restored BGE index directory |
| `GOOGLE_API_KEY` | Direct Gemini for coded path |
| `GOOGLE_GRANT_CYCLE_ID` | Current credit grant window id (rotate when a new monthly grant should start a fresh local budget) |
| `GOOGLE_BUDGET_USD_CENTS` | Local ceiling in USD cents for that grant cycle |
| `TURSO_DATABASE_URL` | Turso/libSQL DB URL (`libsql://…` or `https://…`); enables durable Gemini ledger |
| `TURSO_AUTH_TOKEN` | Turso DB token (Bearer) |
| `TURSO_TIMEOUT_SECONDS` | Optional Turso HTTP timeout (default `3`) |
| `RELEASE_LEDGER_DURABLE` | `1` only when local SQLite path is on persistent storage (alternative to Turso) |
| `RELEASE_LEDGER_PATH` | Local SQLite for admissions/rate limits (+ Gemini only if durable flag set without Turso) |
| `RELEASE_*` | Optional tighter count caps (`GUEST_CALLS_DAY`, `IP_DAY`, …) |
| `ALLOWED_ORIGINS` | CORS allowlist |

Fixed model IDs in code: guest `openrouter/free`; coded `gemini-4-hydrogen`. OpenRouter requests keep `max_price` prompt/completion at 0.

## Current state

- Full real BGE index COMPLETE: `vectorstore/bge-m3/20261024T015651Z-223a0f34`, 12,204/12,204 verified. Portable exports in `deploy/bge-m3`.
- Isolated backend: `src/release_api.py`, `release_runtime.py`, `release_limits.py`, `turso_ledger.py`. Public Arena disabled. Frontend reading-room UI preserved; access code remains optional.
- Deployed baseline (pre-Gemini coded path): Render `https://tcm-sage-api.onrender.com`, Vercel `https://tcm-sage-sandy.vercel.app`. Two-tier Gemini + Turso changes are local until a later deploy.

## Verification (this pass)

- Backend mocked tests (no provider calls/secrets/real Turso): **85 PASS** (`test_release_limits` 33, `test_release_runtime` 34, `test_release_api` 18) — includes Turso concurrency, timeout/error fail-closed fallback, idempotent lease, and local SQLite durable path regression.
- Frontend: TypeScript, ESLint, and proxy tests when touched; unrelated UI work preserved.
- Conservative Gemini reservation ≈ **US$0.1198 / query** (three stages, thinking included in maxOutputTokens). No real Google/OpenRouter/SiliconFlow/Turso calls and no publish/push/deploy in this turn.

## Preserve

Unrelated reading-room UI redesign and earlier presentation-layer files remain. Do not revert corpus/graph. Do not include secrets.

## Next (Andy / deploy)

1. Create a Turso Free database and DB token (keep token out of chat; put it only in Render secrets). Official: [Turso](https://docs.turso.tech/), [SQL over HTTP](https://docs.turso.tech/sdk/http/reference).
2. Confirm the Google Cloud project behind `GOOGLE_API_KEY` is the one linked to the claimed Pro credits.
3. Choose `GOOGLE_GRANT_CYCLE_ID` and `GOOGLE_BUDGET_USD_CENTS` for TCM-Sage’s share.
4. On Render Free: set `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`, grant/budget/key envs; leave `RELEASE_LEDGER_DURABLE` unset/`0`. Confirm `/config` shows `gemini_spend_ready: true` and `gemini_ledger_backend: "turso"`.
5. Deploy from the intended release branch; re-check guest free, coded Gemini, exhausted-budget fallback, Turso-down free-router fallback, and invalid-code 401.
