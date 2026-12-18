"""SQLite persistence layer for feedback snapshots, saved layouts, and app metadata."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.api.schemas import (
    CandleBar,
    ChartLayout,
    CurrentFeedback,
    FeedbackSnapshot,
    IndicatorConfig,
    LayoutCreateRequest,
    LayoutUpdateRequest,
    MiniIndicatorSeries,
    WatchlistItem,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "db" / "app_state.db"


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class AppStateDB:
    """Thread-safe SQLite store for user feedback snapshots and chart layouts."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._lock = threading.RLock()
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and seed default layouts if the database is empty."""
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_snapshots (
                    id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    asset_type TEXT NOT NULL DEFAULT 'stock',
                    timeframe TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('like', 'dislike')),
                    window_end TEXT NOT NULL,
                    last_close REAL NOT NULL,
                    change_pct REAL NOT NULL DEFAULT 0.0,
                    active_indicators TEXT NOT NULL,
                    ohlcv_snapshot TEXT NOT NULL,
                    indicator_snapshot TEXT NOT NULL,
                    feature_vector TEXT NOT NULL,
                    factor_scores TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_created
                    ON feedback_snapshots (created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_feedback_lookup
                    ON feedback_snapshots (symbol, timeframe, window_end);

                CREATE TABLE IF NOT EXISTS saved_layouts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    timeframe TEXT NOT NULL DEFAULT '1D',
                    indicators TEXT NOT NULL,
                    chart_options TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    asset_type TEXT NOT NULL DEFAULT 'stock',
                    timeframe TEXT NOT NULL DEFAULT '1D',
                    last_close REAL NOT NULL DEFAULT 0.0,
                    change_pct REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_watchlist_created
                    ON watchlist (created_at DESC);
                """
            )
            self._seed_default_layouts(conn)

    def _seed_default_layouts(self, conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) FROM saved_layouts").fetchone()[0]
        if count > 0:
            return

        now = _utc_now_iso()
        standard_indicators: list[dict[str, Any]] = []
        swing_indicators = [
            {
                "id": "sma_20",
                "type": "sma",
                "params": {"period": 20},
                "visible": True,
                "color": "#38bdf8",
                "label": "MA20",
            },
            {
                "id": "sma_50",
                "type": "sma",
                "params": {"period": 50},
                "visible": True,
                "color": "#f59e0b",
                "label": "MA50",
            },
            {
                "id": "volume_20",
                "type": "volume",
                "params": {"ma_period": 20},
                "visible": True,
                "color": "#64748b",
                "label": "Volume",
            },
            {
                "id": "rsi_14",
                "type": "rsi",
                "params": {"period": 14},
                "visible": True,
                "color": "#a855f7",
                "label": "RSI(14)",
            },
        ]

        conn.execute(
            """
            INSERT INTO saved_layouts
                (id, name, is_default, timeframe, indicators, chart_options, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "layout-standard-candlesticks",
                "Standard Candlesticks",
                1,
                "1D",
                json.dumps(standard_indicators),
                json.dumps({"showGrid": True}),
                now,
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO saved_layouts
                (id, name, is_default, timeframe, indicators, chart_options, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "layout-swing-ma-vol-rsi",
                "Swing MA20/50 + Vol + RSI",
                0,
                "1D",
                json.dumps(swing_indicators),
                json.dumps({"showGrid": True}),
                now,
                now,
            ),
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    # ------------------------------------------------------------------
    # Feedback Snapshots
    # ------------------------------------------------------------------

    def _row_to_snapshot(self, row: sqlite3.Row) -> FeedbackSnapshot:
        return FeedbackSnapshot(
            id=row["id"],
            symbol=row["symbol"],
            name=row["name"],
            sector=row["sector"],
            asset_type=row["asset_type"],
            timeframe=row["timeframe"],
            action=row["action"],
            window_end=row["window_end"],
            last_close=float(row["last_close"]),
            change_pct=float(row["change_pct"]),
            active_indicators=[
                IndicatorConfig.model_validate(item)
                for item in json.loads(row["active_indicators"])
            ],
            ohlcv_snapshot=[
                CandleBar.model_validate(item) for item in json.loads(row["ohlcv_snapshot"])
            ],
            indicator_snapshot=[
                MiniIndicatorSeries.model_validate(item)
                for item in json.loads(row["indicator_snapshot"])
            ],
            feature_vector=[float(v) for v in json.loads(row["feature_vector"])],
            factor_scores={
                str(k): float(v) for k, v in json.loads(row["factor_scores"]).items()
            },
            created_at=row["created_at"],
        )

    def save_feedback_snapshot(self, snapshot: FeedbackSnapshot) -> FeedbackSnapshot:
        """Persist a feedback snapshot, replacing any prior rating for the exact moment."""
        now = snapshot.created_at or _utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM feedback_snapshots
                WHERE symbol = ? AND timeframe = ? AND window_end = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (snapshot.symbol, snapshot.timeframe, snapshot.window_end),
            ).fetchone()

            record_id = existing["id"] if existing else (snapshot.id or str(uuid.uuid4()))
            saved = snapshot.model_copy(update={"id": record_id, "created_at": now})

            payload = (
                saved.id,
                saved.symbol,
                saved.name,
                saved.sector,
                saved.asset_type,
                saved.timeframe,
                saved.action,
                saved.window_end,
                saved.last_close,
                saved.change_pct,
                json.dumps([ind.model_dump() for ind in saved.active_indicators]),
                json.dumps([bar.model_dump() for bar in saved.ohlcv_snapshot]),
                json.dumps([ind.model_dump() for ind in saved.indicator_snapshot]),
                json.dumps(saved.feature_vector),
                json.dumps(saved.factor_scores),
                saved.created_at,
            )

            if existing:
                conn.execute(
                    """
                    UPDATE feedback_snapshots
                    SET symbol = ?, name = ?, sector = ?, asset_type = ?,
                        timeframe = ?, action = ?, window_end = ?,
                        last_close = ?, change_pct = ?,
                        active_indicators = ?, ohlcv_snapshot = ?, indicator_snapshot = ?,
                        feature_vector = ?, factor_scores = ?, created_at = ?
                    WHERE id = ?
                    """,
                    payload[1:] + (saved.id,),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO feedback_snapshots (
                        id, symbol, name, sector, asset_type, timeframe, action, window_end,
                        last_close, change_pct, active_indicators, ohlcv_snapshot,
                        indicator_snapshot, feature_vector, factor_scores, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload,
                )
            return saved

    def list_feedback_snapshots(self) -> list[FeedbackSnapshot]:
        """Return all feedback snapshots sorted newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback_snapshots ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return [self._row_to_snapshot(row) for row in rows]

    def get_feedback_for_moment(
        self, symbol: str, timeframe: str, window_end: str
    ) -> CurrentFeedback | None:
        """Return feedback for the exact (symbol, timeframe, window_end) if present."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, action, created_at FROM feedback_snapshots
                WHERE symbol = ? AND timeframe = ? AND window_end = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (symbol, timeframe, window_end),
            ).fetchone()
            if not row:
                return None
            return CurrentFeedback(
                id=row["id"],
                action=row["action"],
                created_at=row["created_at"],
            )

    def get_feedback_lookup_map(
        self, timeframe: str | None = None
    ) -> dict[tuple[str, str, str], CurrentFeedback]:
        """Return a map from (symbol, timeframe, window_end) to CurrentFeedback."""
        with self._lock, self._connect() as conn:
            if timeframe:
                rows = conn.execute(
                    """
                    SELECT id, symbol, timeframe, window_end, action, created_at
                    FROM feedback_snapshots
                    WHERE timeframe = ?
                    ORDER BY created_at ASC
                    """,
                    (timeframe,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, symbol, timeframe, window_end, action, created_at
                    FROM feedback_snapshots
                    ORDER BY created_at ASC
                    """
                ).fetchall()
            result: dict[tuple[str, str, str], CurrentFeedback] = {}
            for row in rows:
                key = (row["symbol"], row["timeframe"], row["window_end"])
                result[key] = CurrentFeedback(
                    id=row["id"],
                    action=row["action"],
                    created_at=row["created_at"],
                )
            return result

    def delete_feedback_snapshot(self, snapshot_id: str) -> bool:
        """Delete a feedback snapshot by id. Returns True if a row was deleted."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM feedback_snapshots WHERE id = ?",
                (snapshot_id,),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Saved Layouts
    # ------------------------------------------------------------------

    def _row_to_layout(self, row: sqlite3.Row) -> ChartLayout:
        return ChartLayout(
            id=row["id"],
            name=row["name"],
            is_default=bool(row["is_default"]),
            timeframe=row["timeframe"],
            indicators=[
                IndicatorConfig.model_validate(item) for item in json.loads(row["indicators"])
            ],
            chart_options=json.loads(row["chart_options"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_layouts(self) -> list[ChartLayout]:
        """Return all saved chart layouts with default first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM saved_layouts
                ORDER BY is_default DESC, updated_at DESC, name ASC
                """
            ).fetchall()
            return [self._row_to_layout(row) for row in rows]

    def get_layout(self, layout_id: str) -> ChartLayout | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM saved_layouts WHERE id = ?", (layout_id,)
            ).fetchone()
            return self._row_to_layout(row) if row else None

    def create_layout(self, req: LayoutCreateRequest) -> ChartLayout:
        now = _utc_now_iso()
        layout_id = str(uuid.uuid4())
        with self._lock, self._connect() as conn:
            if req.is_default:
                conn.execute("UPDATE saved_layouts SET is_default = 0")
            conn.execute(
                """
                INSERT INTO saved_layouts
                    (id, name, is_default, timeframe, indicators, chart_options, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    layout_id,
                    req.name.strip(),
                    1 if req.is_default else 0,
                    req.timeframe,
                    json.dumps([ind.model_dump() for ind in req.indicators]),
                    json.dumps(req.chart_options),
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM saved_layouts WHERE id = ?", (layout_id,)
            ).fetchone()
            return self._row_to_layout(row)

    def update_layout(self, layout_id: str, req: LayoutUpdateRequest) -> ChartLayout | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM saved_layouts WHERE id = ?", (layout_id,)
            ).fetchone()
            if not row:
                return None

            existing = self._row_to_layout(row)
            name = req.name.strip() if req.name is not None else existing.name
            is_default = req.is_default if req.is_default is not None else existing.is_default
            timeframe = req.timeframe if req.timeframe is not None else existing.timeframe
            indicators = req.indicators if req.indicators is not None else existing.indicators
            chart_options = (
                req.chart_options if req.chart_options is not None else existing.chart_options
            )
            updated_at = _utc_now_iso()

            if is_default:
                conn.execute("UPDATE saved_layouts SET is_default = 0 WHERE id != ?", (layout_id,))

            conn.execute(
                """
                UPDATE saved_layouts
                SET name = ?, is_default = ?, timeframe = ?, indicators = ?,
                    chart_options = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    name,
                    1 if is_default else 0,
                    timeframe,
                    json.dumps([ind.model_dump() for ind in indicators]),
                    json.dumps(chart_options),
                    updated_at,
                    layout_id,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM saved_layouts WHERE id = ?", (layout_id,)
            ).fetchone()
            return self._row_to_layout(updated_row)

    def delete_layout(self, layout_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT is_default FROM saved_layouts WHERE id = ?", (layout_id,)
            ).fetchone()
            if not row:
                return False
            was_default = bool(row["is_default"])
            conn.execute("DELETE FROM saved_layouts WHERE id = ?", (layout_id,))
            if was_default:
                fallback = conn.execute(
                    "SELECT id FROM saved_layouts ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if fallback:
                    conn.execute(
                        "UPDATE saved_layouts SET is_default = 1 WHERE id = ?",
                        (fallback["id"],),
                    )
            return True

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------

    def _row_to_watchlist_item(self, row: sqlite3.Row) -> WatchlistItem:
        return WatchlistItem(
            symbol=row["symbol"],
            name=row["name"],
            sector=row["sector"],
            asset_type=row["asset_type"],
            timeframe=row["timeframe"],
            last_close=float(row["last_close"]),
            change_pct=float(row["change_pct"]),
            created_at=row["created_at"],
        )

    def list_watchlist(self) -> list[WatchlistItem]:
        """Return all watchlisted symbols sorted newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM watchlist ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return [self._row_to_watchlist_item(row) for row in rows]

    def upsert_watchlist_item(self, item: WatchlistItem) -> WatchlistItem:
        """Insert or update a watchlisted symbol."""
        now = item.created_at or _utc_now_iso()
        saved = item.model_copy(update={"created_at": now})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO watchlist (
                    symbol, name, sector, asset_type, timeframe,
                    last_close, change_pct, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name = excluded.name,
                    sector = excluded.sector,
                    asset_type = excluded.asset_type,
                    timeframe = excluded.timeframe,
                    last_close = excluded.last_close,
                    change_pct = excluded.change_pct,
                    created_at = excluded.created_at
                """,
                (
                    saved.symbol,
                    saved.name,
                    saved.sector,
                    saved.asset_type,
                    saved.timeframe,
                    saved.last_close,
                    saved.change_pct,
                    saved.created_at,
                ),
            )
            return saved

    def delete_watchlist_item(self, symbol: str) -> bool:
        """Delete a watchlisted symbol. Returns True if a row was removed."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,))
            return cursor.rowcount > 0
