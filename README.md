# NSE Chart Similarity and Preference-Learning Trading App

**Live Demo (GitHub Pages):** [https://katic5.github.io/nse_rl/](https://katic5.github.io/nse_rl/)

This application helps a trader find structurally similar NSE charts and discover personalized setups across the Nifty 500 universe and major Indian benchmark indices.

## GitHub Pages Static Mode

The hosted site at [https://katic5.github.io/nse_rl/](https://katic5.github.io/nse_rl/) runs as a static client-side application with zero backend server requirements.

- **Precomputed Market Bundles:** The workflow exports compact OHLCV binary buffers and structural chart features from `backend/db/` into `frontend/public/static-data/` during CI builds.
- **Client-Side Similarity and Learning:** The browser computes indicators, indicator-aware candlestick similarity, multi-modal clusters, and exploration probes locally in TypeScript. Guest watchlist stocks, feedback snapshots, and saved layouts persist in `localStorage`.
- **Automated Weekday Updates:** `.github/workflows/deploy-pages.yml` rebuilds and deploys on every push to `main`, on manual `workflow_dispatch`, and on eight off-peak weekday UTC schedules (`11:07`, `11:23`, `11:47`, `12:13`, `12:47`, `13:23`, `14:43`, and `15:47 UTC`, equal to `16:37` through `21:17 IST`, Monday through Friday). Early slots (`11:07` through `13:23 UTC`) poll official NSE CM-UDiFF Bhavcopy for up to `10` minutes with `--no-yfinance-fallback`. Late slots (`14:43` and `15:47 UTC`) permit `yfinance` fallback if NSE stays unavailable. A fast SQLite precheck inspects `official_bhavcopy_latest_date` in `backend/db/market_meta.sqlite` before Python setup so already-synced slots exit in seconds. Scheduled runs pass `--skip-hourly-during-market` and `--skip-export-if-unchanged`, commit updated `backend/db/` files back to `main` (`[skip ci]`), and deploy GitHub Pages only when data changes. Local FastAPI servers also run a weekday `19:30 IST` Bhavcopy sync (`NIFTY_DAILY_BHAVCOPY_SYNC=0` disables it).
- **Manual Workflow Dispatch Inputs:** Manual `workflow_dispatch` runs accept four optional inputs: `date` (`YYYY-MM-DD` in IST, bypasses holiday checks for backfills or special sessions), `force` (`true` to resync an existing date), `wait_seconds` (`0` to `900` seconds of NSE poll time), and `allow_yfinance_fallback` (`true` or `false`).
- **Weekly Fundamentals Refresh:** `.github/workflows/refresh-fundamentals.yml` runs on Sunday at `02:37 UTC` (`08:07 IST`) and on manual `workflow_dispatch` (`force`, `symbols`, and `deploy_pages` inputs). It fetches free-tier company overviews and 8 key ratios with throttled `yfinance` (`.BO` fallback for REITs) into `backend/db/market_meta.sqlite` and commits updates to `main` (`[skip ci]`). When `market_meta.sqlite` changes, it calls `.github/workflows/deploy-pages.yml` through `workflow_call` with the new commit SHA to export `fundamentals.json` and deploy GitHub Pages. During weekday Bhavcopy runs, `export_static.py` reads cached fundamentals with zero external requests. It scales Market Cap, P/E, P/B, and Dividend Yield daily from official NSE Bhavcopy closes when the price ratio stays in `[0.65, 1.50]`.
- **GitHub 60-Day Schedule Inactivity Note:** On public repositories, GitHub disables `schedule` workflows automatically after 60 consecutive days with no repository commits. Daily `github-actions[bot]` commits to `backend/db/` reset this 60-day clock during normal operation. If persistent failures stop commits for 60 days, re-enable the workflow in the **Actions** tab or run `gh workflow enable deploy-pages.yml`.

## Firebase Authentication and Cloud Firestore

Signed-in users sync watchlisted stocks, frozen feedback snapshots, saved chart layouts, and UI preferences across devices through Firebase project `nserl-a894e` (Cloud Firestore Standard edition, `(default)` database in `asia-south1`).

- **Supported Providers:** Email/Password, Google Sign-In, and Phone Authentication (with reCAPTCHA and 6-digit OTP verification). Guest mode stays available without sign-in.
- **Firestore Paths:** Per-user documents reside under `users/{uid}`, `users/{uid}/snapshots/{snapshotId}`, `users/{uid}/layouts/{layoutId}`, and `users/{uid}/watchlist/{watchlistId}`, enforced by `firestore.rules`.
- **CLI Configuration:** Project configuration lives in `.firebaserc`, `firebase.json`, `firestore.rules`, and `firestore.indexes.json`. Deploy rules and Auth config with `npx -y firebase-tools@latest deploy --only auth,firestore --project nserl-a894e`.
- **Local Environment Setup:** Copy `frontend/.env.example` to `frontend/.env.local` (ignored by git) and fill in the 7 `VITE_FIREBASE_*` values from your Firebase Web App config. Without `frontend/.env.local`, the app runs cleanly in guest mode.
- **GitHub Pages Secrets:** Configure all 7 `VITE_FIREBASE_*` repository secrets (`VITE_FIREBASE_API_KEY`, `VITE_FIREBASE_AUTH_DOMAIN`, `VITE_FIREBASE_PROJECT_ID`, `VITE_FIREBASE_STORAGE_BUCKET`, `VITE_FIREBASE_MESSAGING_SENDER_ID`, `VITE_FIREBASE_APP_ID`, `VITE_FIREBASE_MEASUREMENT_ID`) in GitHub Actions so `.github/workflows/deploy-pages.yml` injects them at build time.
- **Console Checks:** Verify that Phone Authentication is enabled and `katic5.github.io` is listed under Authorized Domains in the Firebase Console Authentication settings.

## Core Capabilities

- **Market Data Layer (`backend/data/`):** Stores historical OHLCV data for Nifty 500 stocks, `GOLDBEES`, and 11 benchmark and sector indices (`NIFTY 50`, `NIFTY BANK`, `SENSEX`, `NIFTY NEXT 50`, `NIFTY MIDCAP 50`, `NIFTY SMLCAP 50`, `NIFTY IT`, `NIFTY AUTO`, `NIFTY REALTY`, `NIFTY PHARMA`, `NIFTY METAL`) across `1H`, `1D`, and `1W` timeframes. Includes an official NSE Bhavcopy fetcher for EOD updates and vectorized indicator calculations. Stores weekly `yfinance` company overviews and 8 key ratios in `backend/db/market_meta.sqlite`, with split-guarded (`[0.65, 1.50]`) daily Bhavcopy valuation updates.
- **Similarity and Preference Engine (`backend/engine/`):** Computes scale-invariant candlestick similarity with optional indicator-aware weighting. Keeps candlesticks as the majority weight when indicators are active. Learns multi-modal preferences across 18 human-readable structural factors with near-miss contrastive learning, active exploration probes, and full-universe ranked Feed pagination.
- **FastAPI Backend and Persistence (`backend/api/`):** Exposes REST endpoints on port `8000` with in-memory cache warmup at startup. Persists watchlisted stocks, frozen chart feedback snapshots, and saved chart layouts in `backend/db/app_state.db`.
- **Interactive Frontend (`frontend/`):** Uses React, TypeScript, Vite, and TradingView `lightweight-charts` on port `5173`. Provides a full-width 12-symbol looping index strip, interactive candlestick charts, indicator overlays, saved layouts, Similar Setups previews, a stocks-only full-universe infinite `Feed` with live TradingView canvases on desktop and mobile, persistent tab state with browser Back navigation, and a `Watchlist` tab. The `Feed` includes `Technical` and `Fundamental` tabs (`#feed/<tf>` and `#feed/fundamental`) that switch between live TradingView charts and lazy-loaded company overviews with 8 fundamental metrics.

## Quick Start

Run both the backend server and the frontend server from the repository root:

```bash
./start.sh
```

Then open `http://localhost:5173` in a browser. API documentation is available at `http://127.0.0.1:8000/docs`.

`start.sh` uses `BACKEND_PORT` (default `8000`) and `FRONTEND_PORT` (default `5173`). If `BACKEND_PORT` is unset and port `8000` is in use, `start.sh` selects the first free port between `8000` and `8020` and sets `VITE_API_PROXY_TARGET` for Vite automatically.

Example with custom ports:

```bash
BACKEND_PORT=8010 FRONTEND_PORT=5174 ./start.sh
```

## Manual Startup

### Backend (Port 8000)

```bash
backend/.venv/bin/python backend/run.py --host 127.0.0.1 --port 8000
```

### Frontend (Port 5173)

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

## REST API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Return service health, universe coverage, latest date, and cache status. |
| `GET` | `/api/universe` | Search Nifty 500 stocks and indices by query, sector, or asset type. |
| `GET` | `/api/chart/{symbol}` | Return OHLCV bars, active indicator series, 52W stats, and current feedback. |
| `GET` | `/api/fundamentals` | Return all cached company overviews and 8 key ratios, or filter by `?symbols=`. |
| `GET` | `/api/fundamentals/{symbol}` | Return the overview and fundamental ratios for one normalized NSE symbol. |
| `POST` | `/api/similar` | Rank structurally similar charts for a symbol, timeframe, and active indicators. |
| `POST` | `/api/feedback` | Save a frozen Like or Dislike chart snapshot and update the taste profile. |
| `POST` | `/api/snapshot-preview` | Extract a frozen chart snapshot without writing to local SQLite. |
| `GET` | `/api/feedback` | List all saved feedback snapshots in reverse chronological order. |
| `DELETE` | `/api/feedback/{id}` | Delete a saved feedback snapshot and return the updated taste profile. |
| `GET` | `/api/feed` (`/api/for-you`) | Return paginated Feed setups (`offset`, `limit`, `total_eligible`, `has_more`) with taste profile data. |
| `POST` | `/api/feed` (`/api/for-you`) | Return paginated Feed setups from caller-supplied snapshots without reading SQLite. |
| `POST` | `/api/taste-profile` | Compute a taste profile from caller-supplied snapshots without reading SQLite. |
| `GET` | `/api/layouts` | List all saved chart layouts. |
| `POST` | `/api/layouts` | Create a saved chart layout. |
| `PUT` | `/api/layouts/{id}` | Update a saved chart layout. |
| `DELETE` | `/api/layouts/{id}` | Delete a saved chart layout. |
| `GET` | `/api/watchlist` | List all watchlisted stocks in reverse chronological order with live prices. |
| `POST` | `/api/watchlist` | Add or update a stock in the user watchlist. |
| `DELETE` | `/api/watchlist/{symbol}` | Remove a symbol from the user watchlist. |
| `POST` | `/api/data/refresh-bhavcopy` | Fetch the latest NSE Bhavcopy archive and clear feature caches. |

## Verification Commands

Run backend tests and lint checks:

```bash
backend/.venv/bin/python -m pytest
backend/.venv/bin/ruff check backend/
```

Run frontend typecheck and production build:

```bash
cd frontend
npx tsc --noEmit
npm run build
```
