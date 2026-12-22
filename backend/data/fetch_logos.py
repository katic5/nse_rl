"""Fetch, validate, normalize, and manifest company logos for all stocks in market_meta.sqlite.

Tiered high-resolution source cascade:
  0. Verified per-symbol source overrides (known rebrands / misattributed parent marks).
  1. TradingView Scanner API (NSE + BSE fallback) -> 600x600 official studio brand tiles.
  2. Dhan NSE symbol CDN (160x160-256x256 curated Indian stock logos).
  3. Official company website high-res icons (apple-touch-icon / large <link rel="icon">).
  4. Google s2 high-res favicons (sz=128) with strict size & placeholder rejection.

Every verified logo is normalized to a crisp square WebP tile (default 96x96) so logos
render razor-sharp at 20px-28px on 1x/2x/3x Retina displays across both dark and light
themes while keeping the full 501-stock directory around ~1-2 MB.

Usage:
    backend/.venv/bin/python -m backend.data.fetch_logos
    backend/.venv/bin/python backend/data/fetch_logos.py --force --contact-sheet /tmp/logos.png
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import logging
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, FeatureNotFound
from PIL import Image, ImageDraw, ImageStat, UnidentifiedImageError

__all__ = [
    "DEFAULT_DB_PATH",
    "DEFAULT_LOGO_SIZE",
    "DEFAULT_OUT_DIR",
    "DEFAULT_WEBP_QUALITY",
    "LogoResult",
    "StockInfo",
    "fetch_all_logos",
    "normalize_logo_image",
    "safe_logo_filename",
]

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = _REPO_ROOT / "backend" / "db" / "market_meta.sqlite"
DEFAULT_OUT_DIR = _REPO_ROOT / "frontend" / "public" / "logos"
DEFAULT_LOGO_SIZE = 96
DEFAULT_WEBP_QUALITY = 90
DEFAULT_WORKERS = 12
MIN_SOURCE_DIM = 48
MAX_ASPECT_RATIO = 3.5

# TradingView's light tile surface & dark surface for white transparent marks.
_LIGHT_TILE_BG = (240, 243, 250)  # #F0F3FA
_WHITE_TILE_BG = (255, 255, 255)  # #FFFFFF
_DARK_TILE_BG = (26, 31, 44)  # #1A1F2C

_TV_SCANNER_URL = "https://scanner.tradingview.com/india/scan"
_TV_CDN_TEMPLATE = "https://s3-symbol-logo.tradingview.com/{slug}--600.png"
_DHAN_CDN_TEMPLATE = "https://images.dhan.co/symbol/{symbol}.png"
_GOOGLE_S2_TEMPLATE = "https://www.google.com/s2/favicons?domain={domain}&sz=128"

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/png,image/*,*/*;q=0.8",
}

# Verified per-symbol source overrides where TradingView either lacks a recent demerger
# entity or still serves a legacy/generic parent-group mark while a sharper, specific
# official brand mark is available.
PREFERRED_SOURCE_OVERRIDES: dict[str, tuple[str, str]] = {
    # Rebranded from IIFL Wealth -> 360 ONE; TradingView still serves legacy IIFL mandala.
    "360ONE": ("dhan", "360ONE"),
    # Rebranded from Century Textiles -> Aditya Birla Real Estate; Dhan has ABG logo.
    "ABREL": ("dhan", "ABREL"),
    # Rebranded from Ami Organics -> Acutaas Chemicals; Dhan has new Acutaas mark.
    "ACUTAAS": ("dhan", "ACUTAAS"),
    # TradingView maps both BCCL and CMPDI to generic Coal India; Dhan has distinct logos.
    "BHARATCOAL": ("dhan", "BHARATCOAL"),
    "CMPDI": ("dhan", "CMPDI"),
    # TradingView maps ICICI Prudential AMC to ICICI Prudential Life Insurance logo.
    "ICICIAMC": ("dhan", "ICICIAMC"),
    # Rebranded from ABB Power Products -> Hitachi Energy India; Dhan has Hitachi mark.
    "POWERINDIA": ("dhan", "POWERINDIA"),
    # Vedanta Oil & Gas demerger: website only exposes a 22x22 favicon of the Vedanta globe
    # and a wide wordmark; use TradingView's crisp 600x600 Vedanta globe mark.
    "VOGL": ("tradingview_slug", "vedanta"),
}

# Known conglomerate parent slugs legitimately shared across group companies on TradingView.
_KNOWN_SHARED_GROUPS: frozenset[str] = frozenset(
    {
        "tata",
        "adani",
        "jsw",
        "jsw-energy",
        "bajaj-finance",
        "larsen-and-toubro",
        "vedanta",
        "nippon-life-india-asset",
        "welspun",
        "welspun-india",
    }
)

# Known generic placeholder raw SHA-256 digests (e.g. default globe / blank icons).
_KNOWN_PLACEHOLDER_SHA256: set[str] = set()

SourceKind = Literal["tradingview", "dhan", "website", "google_s2", "cached"]


@dataclass(frozen=True)
class StockInfo:
    """Minimal stock metadata loaded from market_meta.sqlite."""

    symbol: str
    name: str
    isin: str
    website: str | None


@dataclass(frozen=True)
class RawCandidate:
    """Downloaded and validated raw logo candidate before normalization."""

    source: SourceKind
    source_detail: str
    image: Image.Image
    raw_sha256: str
    already_tiled: bool


@dataclass(frozen=True)
class LogoResult:
    """Outcome of fetching and normalizing one stock logo."""

    symbol: str
    filename: str | None
    source: SourceKind | None
    source_detail: str | None
    raw_sha256: str | None
    dhash: str | None
    width: int = 0
    height: int = 0
    file_bytes: int = 0
    error: str | None = None


def safe_logo_filename(symbol: str, ext: str = "webp") -> str:
    """Return a URL- and filesystem-safe filename for an NSE symbol.

    Preserves standard alphanumeric/hyphen symbols verbatim (e.g. RELIANCE.webp,
    BAJAJ-AUTO.webp) and replaces special characters like '&' with '_' (e.g. M&M -> M_M.webp)
    so static hosts and URLs never need special escaping.
    """
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", symbol.strip().upper())
    return f"{safe_stem}.{ext.lstrip('.')}"


def load_stocks(db_path: Path, symbols_filter: set[str] | None = None) -> list[StockInfo]:
    """Load all non-index stocks from market_meta.sqlite."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT s.symbol, s.name, COALESCE(s.isin, ''), f.website
            FROM symbols s
            LEFT JOIN fundamentals f ON s.symbol = f.symbol
            WHERE s.asset_type != 'index'
            ORDER BY s.symbol ASC
            """
        ).fetchall()
    finally:
        conn.close()

    stocks = [
        StockInfo(symbol=r[0], name=r[1], isin=r[2], website=r[3] or None)
        for r in rows
    ]
    if symbols_filter is not None:
        stocks = [s for s in stocks if s.symbol in symbols_filter]
    return stocks


def _tv_ticker_variants(symbol: str) -> list[str]:
    """Return TradingView ticker candidates for an NSE symbol."""
    normalized = symbol.replace("&", "_").replace("-", "_")
    variants = [normalized]
    if symbol != normalized:
        variants.append(symbol)
    return variants


def fetch_tradingview_logoids(
    stocks: list[StockInfo], client: httpx.Client
) -> dict[str, str]:
    """Batch-resolve TradingView `logoid` slugs for Indian equities via NSE + BSE scanner."""
    logoids: dict[str, str] = {}

    def _query_exchange(exchange: str, subset: list[StockInfo]) -> None:
        ticker_to_symbol: dict[str, str] = {}
        tickers: list[str] = []
        for st in subset:
            for variant in _tv_ticker_variants(st.symbol):
                full = f"{exchange}:{variant}"
                if full not in ticker_to_symbol:
                    ticker_to_symbol[full] = st.symbol
                    tickers.append(full)
        if not tickers:
            return
        try:
            resp = client.post(
                _TV_SCANNER_URL,
                json={"symbols": {"tickers": tickers}, "columns": ["name", "logoid"]},
                timeout=20.0,
            )
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("TradingView %s scanner batch query failed: %s", exchange, exc)
            return

        for entry in payload.get("data", []):
            tv_sym = entry.get("s")
            vals = entry.get("d") or []
            slug = vals[1] if len(vals) > 1 and isinstance(vals[1], str) else ""
            if tv_sym in ticker_to_symbol and slug.strip():
                orig_sym = ticker_to_symbol[tv_sym]
                logoids.setdefault(orig_sym, slug.strip())

    _query_exchange("NSE", stocks)
    missing = [st for st in stocks if st.symbol not in logoids]
    if missing:
        _query_exchange("BSE", missing)
    return logoids


def _validate_and_decode_image(
    data: bytes,
    content_type: str | None,
    min_dim: int = MIN_SOURCE_DIM,
) -> Image.Image | None:
    """Decode and strictly validate raster image bytes."""
    if not data or len(data) < 100:
        return None

    ct = (content_type or "").lower()
    if any(bad in ct for bad in ("text/html", "application/json", "text/plain", "xml", "svg")):
        return None

    # Reject HTML/XML error pages disguised with missing or wrong Content-Type.
    head = data[:64].lstrip().lower()
    if head.startswith((b"<!doctype", b"<html", b"<svg", b"<?xml", b"{")):
        return None

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None

    # For multi-frame ICOs, Pillow selects the largest frame automatically on open;
    # ensure RGBA for uniform inspection.
    rgba = img.convert("RGBA")
    w, h = rgba.size
    if w < min_dim or h < min_dim:
        return None
    aspect = max(w, h) / max(1, min(w, h))
    if aspect > MAX_ASPECT_RATIO:
        return None

    # Reject completely transparent or flat single-color images.
    alpha = rgba.getchannel("A")
    alpha_extrema = alpha.getextrema()
    if alpha_extrema[1] < 16:
        return None

    # Check visual variance over visible pixels (composite on neutral gray).
    flat_check = Image.new("RGB", rgba.size, (128, 128, 128))
    flat_check.paste(rgba, (0, 0), rgba)
    stat = ImageStat.Stat(flat_check)
    if max(stat.stddev) < 4.0:
        return None

    return rgba


def _download_image(
    client: httpx.Client,
    url: str,
    *,
    min_dim: int = MIN_SOURCE_DIM,
    timeout: float = 12.0,
) -> tuple[Image.Image, str] | None:
    """Fetch a single URL and return (RGBA Image, raw_sha256) if valid."""
    try:
        resp = client.get(url, timeout=timeout)
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    raw = resp.content
    sha = hashlib.sha256(raw).hexdigest()
    if sha in _KNOWN_PLACEHOLDER_SHA256:
        return None
    img = _validate_and_decode_image(raw, resp.headers.get("content-type"), min_dim=min_dim)
    if img is None:
        return None
    return img, sha


def _fetch_tradingview_candidate(
    client: httpx.Client, slug: str
) -> RawCandidate | None:
    url = _TV_CDN_TEMPLATE.format(slug=slug)
    result = _download_image(client, url, min_dim=64)
    if result is None:
        return None
    img, sha = result
    # TradingView --600.png logos are full-bleed curated square tiles.
    w, h = img.size
    alpha_min = img.getchannel("A").getextrema()[0]
    already_tiled = abs(w - h) <= 2 and alpha_min >= 250
    return RawCandidate(
        source="tradingview",
        source_detail=slug,
        image=img,
        raw_sha256=sha,
        already_tiled=already_tiled,
    )


def _fetch_dhan_candidate(client: httpx.Client, symbol: str) -> RawCandidate | None:
    url = _DHAN_CDN_TEMPLATE.format(symbol=symbol)
    result = _download_image(client, url, min_dim=64)
    if result is None:
        return None
    img, sha = result
    return RawCandidate(
        source="dhan",
        source_detail=symbol,
        image=img,
        raw_sha256=sha,
        already_tiled=False,
    )


def _parse_icon_size(sizes_attr: str | None) -> int:
    if not sizes_attr:
        return 0
    best = 0
    for token in sizes_attr.lower().split():
        m = re.match(r"^(\d+)x(\d+)$", token.strip())
        if m:
            best = max(best, min(int(m.group(1)), int(m.group(2))))
    return best


def _make_soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _fetch_website_candidate(client: httpx.Client, website: str) -> RawCandidate | None:
    """Scrape high-resolution apple-touch-icon / <link rel='icon'> from the official website."""
    try:
        resp = client.get(
            website,
            timeout=10.0,
            headers={**_HTTP_HEADERS, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
        )
        if resp.status_code != 200 or "html" not in resp.headers.get("content-type", "").lower():
            return None
        base_url = str(resp.url)
        soup = _make_soup(resp.text)
    except (httpx.HTTPError, ValueError):
        return None

    scored_urls: list[tuple[int, str]] = []
    seen: set[str] = set()
    for link in soup.find_all("link"):
        rel_tokens = [t.lower() for t in (link.get("rel") or [])]
        rel_str = " ".join(rel_tokens)
        if "icon" not in rel_str:
            continue
        href = (link.get("href") or "").strip()
        if not href or href.startswith("data:"):
            continue
        abs_url = urljoin(base_url, href)
        if abs_url in seen or abs_url.lower().endswith(".svg"):
            continue
        seen.add(abs_url)

        declared = _parse_icon_size(link.get("sizes"))
        # Prefer explicit high-res icons and apple-touch-icons over legacy shortcut icons.
        score = declared
        if "apple-touch-icon" in rel_str:
            score = max(score, 180)
        elif score == 0:
            score = 64 if abs_url.lower().endswith((".png", ".webp")) else 32
        scored_urls.append((score, abs_url))

    # Also try standard /apple-touch-icon.png at domain root.
    parsed = urlparse(base_url)
    if parsed.scheme and parsed.netloc:
        root_ati = f"{parsed.scheme}://{parsed.netloc}/apple-touch-icon.png"
        if root_ati not in seen:
            scored_urls.append((120, root_ati))

    scored_urls.sort(key=lambda item: -item[0])

    best: tuple[int, Image.Image, str, str] | None = None
    for _, url in scored_urls[:6]:
        res = _download_image(client, url, min_dim=MIN_SOURCE_DIM, timeout=8.0)
        if res is None:
            continue
        img, sha = res
        dim = min(img.size)
        if best is None or dim > best[0]:
            best = (dim, img, sha, url)
        if dim >= 180:
            break

    if best is None:
        return None
    _, img, sha, chosen_url = best
    return RawCandidate(
        source="website",
        source_detail=chosen_url,
        image=img,
        raw_sha256=sha,
        already_tiled=False,
    )


def _fetch_google_s2_candidate(client: httpx.Client, website: str) -> RawCandidate | None:
    domain = urlparse(website).netloc.strip().lower()
    if not domain:
        return None
    url = _GOOGLE_S2_TEMPLATE.format(domain=domain)
    # Require at least 64x64 so we never accept blurry 16x16 / 32x32 favicons.
    res = _download_image(client, url, min_dim=64, timeout=8.0)
    if res is None:
        return None
    img, sha = res
    return RawCandidate(
        source="google_s2",
        source_detail=domain,
        image=img,
        raw_sha256=sha,
        already_tiled=False,
    )


def _choose_tile_background(trimmed: Image.Image) -> tuple[int, int, int]:
    """Pick a clean square tile backing color for a trimmed transparent logo.

    - If opaque pixels near the outer boundary of the trimmed mark are white/near-white
      (e.g. circular white badge or boxed logo), use pure white (#FFFFFF) so there is no
      visible seam between the mark's white badge and the tile.
    - If the visible mark itself is predominantly very bright/white (e.g. white text/glyph
      on transparency), use crisp dark slate (#1A1F2C) for high contrast.
    - Otherwise (colorful/dark mark on transparency), use TradingView's soft light tile
      (#F0F3FA) so it blends harmoniously with all other tiles in dark and light modes.
    """
    rgba = trimmed.convert("RGBA")
    pixels = rgba.load()
    w, h = rgba.size

    lum_sum = 0.0
    lum_count = 0
    edge_white_count = 0
    edge_opaque_count = 0

    for y in range(h):
        for x in range(w):
            r, g, b, a = pixels[x, y]
            if a < 40:
                continue
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            lum_sum += lum
            lum_count += 1
            # Check if this pixel sits near the outer edge of the opaque mask.
            is_border = x < 2 or y < 2 or x >= w - 2 or y >= h - 2
            if not is_border and (
                pixels[x - 1, y][3] < 40
                or pixels[x + 1, y][3] < 40
                or pixels[x, y - 1][3] < 40
                or pixels[x, y + 1][3] < 40
            ):
                is_border = True
            if is_border and a >= 180:
                edge_opaque_count += 1
                if lum >= 242:
                    edge_white_count += 1

    if lum_count == 0:
        return _LIGHT_TILE_BG

    # Pure-white outer badge (like Dhan circular white badges or boxed white marks).
    if edge_opaque_count > 0 and (edge_white_count / edge_opaque_count) >= 0.65:
        mean_lum = lum_sum / lum_count
        # Make sure it actually has darker foreground ink inside the white badge,
        # rather than being an all-white transparent glyph!
        if mean_lum < 245:
            return _WHITE_TILE_BG

    mean_lum = lum_sum / lum_count
    if mean_lum >= 225:
        return _DARK_TILE_BG

    return _LIGHT_TILE_BG


def normalize_logo_image(
    img: Image.Image,
    *,
    size: int = DEFAULT_LOGO_SIZE,
    already_tiled: bool = False,
) -> Image.Image:
    """Normalize a validated RGBA image into a crisp square RGB tile of `size x size`."""
    rgba = img.convert("RGBA")

    if already_tiled:
        return rgba.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)

    alpha = rgba.getchannel("A")
    alpha_min, _ = alpha.getextrema()

    if alpha_min < 250:
        # Trim empty transparent borders using a light alpha threshold to drop fringe noise.
        mask = alpha.point(lambda a: 255 if a >= 16 else 0)
        bbox = mask.getbbox()
        trimmed = rgba.crop(bbox) if bbox else rgba
        bg_rgb = _choose_tile_background(trimmed)
    else:
        # Fully opaque image (may be non-square); sample corner median as seamless backing.
        trimmed = rgba
        corners = [
            rgba.getpixel((0, 0))[:3],
            rgba.getpixel((rgba.width - 1, 0))[:3],
            rgba.getpixel((0, rgba.height - 1))[:3],
            rgba.getpixel((rgba.width - 1, rgba.height - 1))[:3],
        ]
        # If corners agree closely, use corner color so non-square logos pad seamlessly.
        spread = max(
            abs(c[ch] - corners[0][ch]) for c in corners[1:] for ch in range(3)
        )
        bg_rgb = corners[0] if spread <= 18 else _WHITE_TILE_BG
        # Already opaque and square -> direct full-bleed downscale preserves full mark size.
        if abs(trimmed.width - trimmed.height) <= 2:
            return trimmed.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)

    # Composite centered with ~10% breathing room on each side (78px inside 96px).
    pad = max(4, round(size * 0.095))
    inner = size - 2 * pad
    scale = min(inner / trimmed.width, inner / trimmed.height)
    new_w = max(1, round(trimmed.width * scale))
    new_h = max(1, round(trimmed.height * scale))
    resized = trimmed.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (*bg_rgb, 255))
    offset = ((size - new_w) // 2, (size - new_h) // 2)
    canvas.alpha_composite(resized, offset)
    return canvas.convert("RGB")


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for visual duplicate/placeholder auditing."""
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    if hasattr(small, "get_flattened_data"):
        pixels = list(small.get_flattened_data())
    else:
        pixels = list(small.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return f"{bits:016x}"


def _fetch_one_stock(
    stock: StockInfo,
    tv_logoids: dict[str, str],
    out_dir: Path,
    *,
    size: int,
    quality: int,
    force: bool,
    dry_run: bool,
) -> LogoResult:
    filename = safe_logo_filename(stock.symbol, "webp")
    out_path = out_dir / filename

    if not force and out_path.exists() and out_path.stat().st_size > 100:
        try:
            with Image.open(out_path) as existing:
                existing.load()
                dhash = compute_dhash(existing)
                w, h = existing.size
            return LogoResult(
                symbol=stock.symbol,
                filename=filename,
                source="cached",
                source_detail="existing",
                raw_sha256=None,
                dhash=dhash,
                width=w,
                height=h,
                file_bytes=out_path.stat().st_size,
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.debug("Re-fetching corrupt cached logo for %s: %s", stock.symbol, exc)

    candidate: RawCandidate | None = None
    with httpx.Client(headers=_HTTP_HEADERS, follow_redirects=True, timeout=12.0) as client:
        # Tier 0: Verified explicit source overrides.
        override = PREFERRED_SOURCE_OVERRIDES.get(stock.symbol)
        if override is not None:
            kind, value = override
            if kind == "dhan":
                candidate = _fetch_dhan_candidate(client, value)
            elif kind == "tradingview_slug":
                candidate = _fetch_tradingview_candidate(client, value)

        # Tier 1: TradingView 600x600 studio brand tile.
        if candidate is None:
            slug = tv_logoids.get(stock.symbol)
            if slug:
                candidate = _fetch_tradingview_candidate(client, slug)

        # Tier 2: Dhan curated Indian stock CDN.
        if candidate is None:
            candidate = _fetch_dhan_candidate(client, stock.symbol)

        # Tier 3: Official company website high-res apple-touch-icon / icon.
        if candidate is None and stock.website:
            candidate = _fetch_website_candidate(client, stock.website)

        # Tier 4: Google s2 high-res favicon (strictly >= 64px).
        if candidate is None and stock.website:
            candidate = _fetch_google_s2_candidate(client, stock.website)

    if candidate is None:
        return LogoResult(
            symbol=stock.symbol,
            filename=None,
            source=None,
            source_detail=None,
            raw_sha256=None,
            dhash=None,
            error="no_valid_logo_found",
        )

    normalized = normalize_logo_image(
        candidate.image,
        size=size,
        already_tiled=candidate.already_tiled,
    )
    dhash = compute_dhash(normalized)

    buf = io.BytesIO()
    normalized.save(buf, format="WEBP", quality=quality, method=6)
    webp_bytes = buf.getvalue()

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(webp_bytes)

    return LogoResult(
        symbol=stock.symbol,
        filename=filename,
        source=candidate.source,
        source_detail=candidate.source_detail,
        raw_sha256=candidate.raw_sha256,
        dhash=dhash,
        width=normalized.width,
        height=normalized.height,
        file_bytes=len(webp_bytes),
    )


def _detect_suspicious_duplicates(results: list[LogoResult]) -> list[tuple[str, list[LogoResult]]]:
    """Identify identical raw downloads shared across unrelated stocks (possible placeholders)."""
    by_raw_hash: dict[str, list[LogoResult]] = defaultdict(list)
    for res in results:
        if res.filename and res.raw_sha256:
            by_raw_hash[res.raw_sha256].append(res)

    suspicious: list[tuple[str, list[LogoResult]]] = []
    for sha, group in by_raw_hash.items():
        if len(group) <= 1:
            continue
        # Ignore legitimate TradingView conglomerate group marks.
        slugs = {g.source_detail for g in group if g.source == "tradingview"}
        if slugs and slugs.issubset(_KNOWN_SHARED_GROUPS):
            continue
        suspicious.append((sha, group))
    return suspicious


def build_contact_sheet(
    out_dir: Path,
    manifest: dict[str, str],
    dest_path: Path,
    *,
    symbols: list[str] | None = None,
    cols: int = 10,
    tile_size: int = 48,
) -> Path:
    """Render a visual QA contact sheet PNG showing logos on both dark and light backing."""
    chosen = symbols if symbols is not None else sorted(manifest.keys())
    chosen = [s for s in chosen if s in manifest]
    if not chosen:
        raise ValueError("No logos available to render contact sheet")

    cell_w = tile_size + 52
    cell_h = tile_size + 24
    rows = (len(chosen) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w + 16, rows * cell_h + 16), (19, 23, 32))
    draw = ImageDraw.Draw(sheet)

    for idx, sym in enumerate(chosen):
        r, c = divmod(idx, cols)
        x = 8 + c * cell_w
        y = 8 + r * cell_h
        logo_path = out_dir / manifest[sym]
        with Image.open(logo_path) as im:
            thumb = im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        # Subtle card frame around tile.
        draw.rectangle(
            [x + 2, y + 2, x + cell_w - 4, y + cell_h - 4],
            fill=(28, 33, 46),
            outline=(45, 53, 72),
        )
        sheet.paste(thumb, (x + (cell_w - tile_size) // 2, y + 6))
        label = sym if len(sym) <= 11 else f"{sym[:10]}."
        draw.text((x + 6, y + tile_size + 8), label, fill=(215, 222, 235))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest_path)
    return dest_path


def fetch_all_logos(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    size: int = DEFAULT_LOGO_SIZE,
    quality: int = DEFAULT_WEBP_QUALITY,
    workers: int = DEFAULT_WORKERS,
    symbols_filter: set[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[list[LogoResult], dict[str, str]]:
    """Fetch, normalize, validate, and write logos + manifest.json for all stocks."""
    stocks = load_stocks(db_path, symbols_filter=symbols_filter)
    logger.info("Loaded %d non-index stocks from %s", len(stocks), db_path)

    with httpx.Client(headers=_HTTP_HEADERS, follow_redirects=True, timeout=20.0) as client:
        tv_logoids = fetch_tradingview_logoids(stocks, client)
    logger.info("Resolved %d/%d TradingView logoids", len(tv_logoids), len(stocks))

    results: list[LogoResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(
                _fetch_one_stock,
                stock,
                tv_logoids,
                out_dir,
                size=size,
                quality=quality,
                force=force,
                dry_run=dry_run,
            )
            for stock in stocks
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: r.symbol)

    # Audit duplicate hashes across unrelated stocks.
    suspicious = _detect_suspicious_duplicates(results)
    if suspicious:
        for sha, grp in suspicious:
            logger.warning(
                "Duplicate raw image hash %s shared across %d stocks: %s",
                sha[:12],
                len(grp),
                [(g.symbol, g.source, g.source_detail) for g in grp],
            )

    # Build/merge manifest.json ONLY for verified logos present on disk.
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, str] = {}
    if symbols_filter is not None and manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing_manifest, dict):
                manifest.update(existing_manifest)
        except (OSError, ValueError) as exc:
            logger.debug("Ignoring unreadable manifest %s: %s", manifest_path, exc)

    for res in results:
        if res.filename:
            manifest[res.symbol] = res.filename
        else:
            manifest.pop(res.symbol, None)

    manifest = dict(sorted(manifest.items()))

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Clean up orphaned logo files on full runs.
        if symbols_filter is None:
            keep_files = set(manifest.values()) | {"manifest.json"}
            for child in out_dir.iterdir():
                if child.is_file() and child.name not in keep_files:
                    child.unlink()
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return results, manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and normalize company logos for all Nifty Pulse stocks."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to market_meta.sqlite")
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for logos & manifest.json"
    )
    parser.add_argument("--size", type=int, default=DEFAULT_LOGO_SIZE, help="Square output size in px")
    parser.add_argument("--quality", type=int, default=DEFAULT_WEBP_QUALITY, help="WebP quality (1-100)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Concurrent download threads")
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated NSE symbols to refresh (default: all non-index stocks)",
    )
    parser.add_argument("--force", action="store_true", help="Re-fetch and overwrite existing logo files")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=None,
        help="Optional PNG path to render a visual QA contact sheet of fetched logos",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    symbols_filter = (
        {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        if args.symbols
        else None
    )

    results, manifest = fetch_all_logos(
        db_path=args.db,
        out_dir=args.out_dir,
        size=args.size,
        quality=args.quality,
        workers=args.workers,
        symbols_filter=symbols_filter,
        force=args.force,
        dry_run=args.dry_run,
    )

    by_source: dict[str, int] = defaultdict(int)
    failed: list[LogoResult] = []
    total_bytes = 0
    for r in results:
        if r.filename:
            by_source[r.source or "unknown"] += 1
            total_bytes += r.file_bytes
        else:
            failed.append(r)

    manifest_bytes = (
        (args.out_dir / "manifest.json").stat().st_size
        if not args.dry_run and (args.out_dir / "manifest.json").exists()
        else 0
    )

    print(f"Coverage: {len(results) - len(failed)}/{len(results)} stocks verified")
    print(f"Manifest entries: {len(manifest)}")
    print("Source breakdown:")
    for src, cnt in sorted(by_source.items(), key=lambda item: -item[1]):
        print(f"  {src:14s}: {cnt}")
    print(
        f"Total WebP payload: {(total_bytes + manifest_bytes) / (1024 * 1024):.2f} MB "
        f"({total_bytes + manifest_bytes:,} bytes incl. manifest.json)"
    )
    if failed:
        print(f"Missing ({len(failed)}): {[f.symbol for f in failed]}")

    if args.contact_sheet and not args.dry_run:
        sheet = build_contact_sheet(args.out_dir, manifest, args.contact_sheet)
        print(f"Saved QA contact sheet: {sheet}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
