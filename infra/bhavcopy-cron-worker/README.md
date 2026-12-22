# NiftyPulse Bhavcopy Cron Worker (`nse-rl-bhavcopy-cron`)

Lightweight, zero-dependency Cloudflare Worker that reliably triggers the GitHub Actions workflow [`deploy-pages.yml`](../../.github/workflows/deploy-pages.yml) every weekday after NSE market close via the GitHub `workflow_dispatch` REST API.

This bypasses GitHub Actions' public-repo `on: schedule` cron queue (which frequently lags 4.5–17 hours) while keeping the repository's existing `on: schedule` slots as a zero-dependency safety net.

## Architecture

1. **Single Cron Trigger** (`15,45 11-15 * * 1-5` — uses only **1 of 5** free-tier Cloudflare account Cron Triggers).
2. **Fast Precheck (`bootstrap.json`)**: Fetches `https://katic5.github.io/nse_rl/static-data/bootstrap.json?t=<ms>`. If `health.latest_date >= todayIst`, exits immediately with **0 GitHub API calls**.
3. **Overlap & Holiday Guards**: Queries the last 10 runs of `deploy-pages.yml`:
   - Skips if any run is `queued`, `in_progress`, `waiting`, `requested`, or `pending`.
   - Caps post-market dispatches per IST trading day (`4` pre-fallback NSE-only runs, `2` late fallback runs) so NSE market holidays (e.g., Dec 25) never spam Actions.
4. **Exact Workflow Dispatch**: Calls `POST /repos/katic5/nse_rl/actions/workflows/deploy-pages.yml/dispatches` with `date: ""` (so `deploy-pages.yml` and `bhavcopy.py` still honor NSE holidays automatically) and `force: "false"`.
5. **Read-Only Health Endpoint**: `GET /` and `GET /health` return JSON status (`configured: true|false`) with zero secret exposure; all non-`GET` methods return `405`.

## Cron Schedule (`15,45 11-15 * * 1-5`, Mon–Fri)

| UTC | IST (UTC+5:30) | Mode | `wait_seconds` | `allow_yfinance_fallback` |
| --- | --- | --- | ---: | --- |
| `11:15` | `16:45` | NSE-only primary | `600` | `false` |
| `11:45` | `17:15` | NSE-only retry | `600` | `false` |
| `12:15` | `17:45` | NSE-only retry | `600` | `false` |
| `12:45` | `18:15` | NSE-only retry | `600` | `false` |
| `13:15` | `18:45` | Capped if 4 ran | `600` | `false` |
| `13:45` | `19:15` | Capped if 4 ran | `600` | `false` |
| `14:15` | `19:45` | Capped if 4 ran | `600` | `false` |
| `14:45` | `20:15` | Late fallback #1 | `120` | `true` |
| `15:15` | `20:45` | Late fallback #2 | `120` | `true` |
| `15:45` | `21:15` | Capped if 2 ran | `120` | `true` |

On normal trading days, the `11:15 UTC` (`16:45 IST`) trigger fetches the official NSE CM-UDiFF Bhavcopy (published ~16:33–16:50 IST) and deploys GitHub Pages; every subsequent slot sees `latest_date >= todayIst` and short-circuits in `<50 ms`.

## Configuration & Bindings

Non-secret `plain_text` environment variables (all optional; built-in defaults target `katic5/nse_rl`):

| Variable | Default |
| --- | --- |
| `GITHUB_OWNER` | `katic5` |
| `GITHUB_REPO` | `nse_rl` |
| `GITHUB_WORKFLOW` | `deploy-pages.yml` |
| `GITHUB_REF` | `main` |
| `BOOTSTRAP_URL` | `https://katic5.github.io/nse_rl/static-data/bootstrap.json` |
| `FALLBACK_AFTER_UTC_MINUTES` | `870` (`14:30 UTC` / `20:00 IST`) |
| `POLL_WAIT_SECONDS` | `600` |
| `FALLBACK_WAIT_SECONDS` | `120` |
| `MAX_PRE_FALLBACK_DISPATCHES` | `4` |
| `MAX_FALLBACK_DISPATCHES` | `2` |

### Setting the `GITHUB_PAT` Secret

Create a **Fine-Grained Personal Access Token** on GitHub with strictly minimal scope:
- **Repository access**: Only select repositories → `katic5/nse_rl`
- **Repository permissions**: **Actions** → **Read and write** (no other permissions required; Contents/Pages permissions are NOT needed by the Worker).

Attach it as a Cloudflare Worker secret (never commit tokens to git):

- **Cloudflare Dashboard**: **Workers & Pages** → **`nse-rl-bhavcopy-cron`** → **Settings** → **Variables and Secrets** → **Add** → Type: **Secret**, Name: `GITHUB_PAT`, Value: `<your fine-grained PAT>`.
- **Wrangler CLI**:
  ```bash
  npx wrangler secret put GITHUB_PAT --name nse-rl-bhavcopy-cron
  ```

After saving `GITHUB_PAT`, open `https://nse-rl-bhavcopy-cron.<subdomain>.workers.dev/health` and confirm `"configured": true`.

## Local Tests

Requires Node.js 22+ (zero npm dependencies):

```bash
node --test infra/bhavcopy-cron-worker/test/index.test.mjs
```

## Monitoring & Logs

- **Cloudflare Dashboard**: **Workers & Pages** → **`nse-rl-bhavcopy-cron`** → **Logs** (or **Triggers** → **Cron Triggers** → **View past events**).
- Every execution emits structured JSON events: `already_synced`, `dispatched`, `run_in_progress`, `pre_fallback_cap_reached`, `fallback_cap_reached`, `skipped_weekend`, `missing_secret`, `bootstrap_check_failed`, `github_runs_error`, or `dispatch_failed`.
