# NSE Chart Similarity and Preference-Learning Trading App

**Live Demo (GitHub Pages):** [https://katic5.github.io/nse_rl/](https://katic5.github.io/nse_rl/)

This application helps a trader find structurally similar NSE charts and discover personalized setups across the Nifty 500 universe and major Indian benchmark indices.

## GitHub Pages Static Mode

The hosted site at [https://katic5.github.io/nse_rl/](https://katic5.github.io/nse_rl/) runs as a static client-side application with zero backend server requirements.

- **Precomputed Market Bundles:** The workflow exports compact OHLCV binary buffers and structural chart features from `backend/db/` into `frontend/public/static-data/` during CI builds.
- **Client-Side Similarity and Learning:** The browser computes indicators, indicator-aware candlestick similarity, multi-modal clusters, and exploration probes locally in TypeScript. Guest watchlist stocks, feedback snapshots, and saved layouts persist in `localStorage`.
- **Automated Weekday Updates:** `.github/workflows/deploy-pages.yml` rebuilds and deploys on every push to `main`, on manual dispatch, and every Monday through Friday at `14:00 UTC` (`7:30 PM IST`) and `15:30 UTC` (`9:00 PM IST` safety retry) with `--refresh-bhavcopy --refresh-hourly`. When market data updates, the workflow commits the refreshed `backend/db/` files back to `main` (`[skip ci]`) and deploys the updated site. Local FastAPI servers also run a background weekday `19:30 IST` Bhavcopy sync (`NIFTY_DAILY_BHAVCOPY_SYNC=0` disables it).

## Firebase Authentication and Cloud Firestore

Signed-in users sync watchlisted stocks, frozen feedback snapshots, saved chart layouts, and UI preferences across devices through Firebase project `nserl-a894e` (Cloud Firestore Standard edition, `(default)` database in `asia-south1`).

- **Supported Providers:** Email/Password, Google Sign-In, and Phone Authentication (with reCAPTCHA and 6-digit OTP verification). Guest mode stays available without sign-in.
- **Firestore Paths:** Per-user documents reside under `users/{uid}`, `users/{uid}/snapshots/{snapshotId}`, `users/{uid}/layouts/{layoutId}`, and `users/{uid}/watchlist/{watchlistId}`, enforced by `firestore.rules`.
- **CLI Configuration:** Project configuration lives in `.firebaserc`, `firebase.json`, `firestore.rules`, and `firestore.indexes.json`. Deploy rules and Auth config with `npx -y firebase-tools@latest deploy --only auth,firestore --project nserl-a894e`.
- **Local Environment Setup:** Copy `frontend/.env.example` to `frontend/.env.local` (ignored by git) and fill in the 7 `VITE_FIREBASE_*` values from your Firebase Web App config. Without `frontend/.env.local`, the app runs cleanly in guest mode.
- **GitHub Pages Secrets:** Configure all 7 `VITE_FIREBASE_*` repository secrets (`VITE_FIREBASE_API_KEY`, `VITE_FIREBASE_AUTH_DOMAIN`, `VITE_FIREBASE_PROJECT_ID`, `VITE_FIREBASE_STORAGE_BUCKET`, `VITE_FIREBASE_MESSAGING_SENDER_ID`, `VITE_FIREBASE_APP_ID`, `VITE_FIREBASE_MEASUREMENT_ID`) in GitHub Actions so `.github/workflows/deploy-pages.yml` injects them at build time.
- **Console Checks:** Verify that Phone Authentication is enabled and `katic5.github.io` is listed under Authorized Domains in the Firebase Console Authentication settings.

## Core Capabilities

- **Market Data Layer (`backend/data/`):** Stores historical OHLCV data for Nifty 500 stocks, `GOLDBEES`, and 11 benchmark and sector indices (`NIFTY 50`, `NIFTY BANK`, `SENSEX`, `NIFTY NEXT 50`, `NIFTY MIDCAP 50`, `NIFTY SMLCAP 50`, `NIFTY IT`, `NIFTY AUTO`, `NIFTY REALTY`, `NIFTY PHARMA`, `NIFTY METAL`) across `1H`, `1D`, and `1W` timeframes. Includes an official NSE Bhavcopy fetcher for EOD updates and vectorized indicator calculations.
- **Similarity and Preference Engine (`backend/engine/`):** Computes scale-invariant candlestick similarity with optional indicator-aware weighting. Keeps candlesticks as the majority weight when indicators are active. Learns multi-modal preferences across 18 human-readable structural factors with near-miss contrastive learning, active exploration probes, and full-universe ranked Feed pagination.
- **FastAPI Backend and Persistence (`backend/api/`):** Exposes REST endpoints on port `8000` with in-memory cache warmup at startup. Persists watchlisted stocks, frozen chart feedback snapshots, and saved chart layouts in `backend/db/app_state.db`.
- **Interactive Frontend (`frontend/`):** Uses React, TypeScript, Vite, and TradingView `lightweight-charts` on port `5173`. Provides a full-width 12-symbol looping index strip, interactive candlestick charts, indicator overlays, saved layouts, Similar Setups previews, a stocks-only full-universe infinite `Feed` with live TradingView canvases on desktop and mobile, persistent tab state with browser Back navigation, and a `Watchlist` tab.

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
