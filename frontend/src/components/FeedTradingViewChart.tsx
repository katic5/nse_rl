import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BaselineSeries,
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  LineSeries,
  LineStyle,
  createChart,
  type BaselineData,
  type CandlestickData,
  type IChartApi,
  type LineData,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { Maximize2 } from 'lucide-react';
import type { AssetType, CandleBar, MiniIndicatorSeries, Timeframe } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatPct, formatPrice } from '../lib/format';

export interface FeedTradingViewChartProps {
  variant: 'mobile' | 'desktop';
  symbol: string;
  timeframe: Timeframe;
  sector: string;
  assetType: AssetType;
  lastClose: number;
  changePct: number;
  candles: CandleBar[];
  indicators: MiniIndicatorSeries[];
  theme: ResolvedTheme;
  onOpenChart?: () => void;
}

const FEED_TV_PALETTE = {
  dark: {
    bg: '#131722',
    text: '#8b95a7',
    grid: 'rgba(255, 255, 255, 0.055)',
    border: 'rgba(255, 255, 255, 0.11)',
    separator: 'rgba(255, 255, 255, 0.12)',
    crosshairLine: 'rgba(189, 204, 226, 0.34)',
    crosshairLabel: '#293244',
    bull: '#089981',
    bear: '#f23645',
    fastMa: '#2962ff',
    slowMa: '#ab47bc',
    rsiLine: '#8465d8',
    rsiBandFill: 'rgba(132, 101, 216, 0.11)',
    rsiGuide: 'rgba(148, 163, 184, 0.34)',
    rsiMidGuide: 'rgba(148, 163, 184, 0.2)',
  },
  light: {
    bg: '#ffffff',
    text: '#5c6a7d',
    grid: 'rgba(19, 23, 34, 0.06)',
    border: 'rgba(19, 23, 34, 0.11)',
    separator: 'rgba(19, 23, 34, 0.12)',
    crosshairLine: 'rgba(60, 75, 95, 0.32)',
    crosshairLabel: '#3b4c61',
    bull: '#089981',
    bear: '#e03e4b',
    fastMa: '#2962ff',
    slowMa: '#9c27b0',
    rsiLine: '#6d4aff',
    rsiBandFill: 'rgba(109, 74, 255, 0.075)',
    rsiGuide: 'rgba(92, 106, 125, 0.3)',
    rsiMidGuide: 'rgba(92, 106, 125, 0.18)',
  },
} as const;

function toChartTime(t: number | string): Time {
  if (typeof t === 'number') return t as UTCTimestamp;
  return t as Time;
}

function timeSortKey(t: number | string): number {
  if (typeof t === 'number') return t;
  const parsed = Date.parse(t);
  return Number.isNaN(parsed) ? 0 : parsed / 1000;
}

function sortAndDedupeCandles(bars: CandleBar[]): CandleBar[] {
  const byKey = new Map<number, CandleBar>();
  for (const bar of bars) {
    byKey.set(timeSortKey(bar.time), bar);
  }
  return Array.from(byKey.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, bar]) => bar);
}

function computeSmoothEma(candles: CandleBar[], period: number, seedWindow: number): LineData<Time>[] {
  const n = candles.length;
  if (n === 0) return [];
  const seedLen = Math.max(1, Math.min(seedWindow, n));
  let seedSum = 0;
  for (let i = 0; i < seedLen; i += 1) seedSum += candles[i].close;
  let ema = seedSum / seedLen;
  const alpha = 2 / (period + 1);
  const out: LineData<Time>[] = [];
  for (let i = 0; i < n; i += 1) {
    if (i > 0) ema = alpha * candles[i].close + (1 - alpha) * ema;
    out.push({ time: toChartTime(candles[i].time), value: Math.round(ema * 100) / 100 });
  }
  return out;
}

function computeWilderRsi(candles: CandleBar[], period = 14): LineData<Time>[] {
  const n = candles.length;
  if (n < 2) return [];
  const alpha = 1 / period;

  const seedLen = Math.min(period, n - 1);
  let seedGains = 0;
  let seedLosses = 0;
  for (let i = 1; i <= seedLen; i += 1) {
    const diff = candles[i].close - candles[i - 1].close;
    if (diff > 0) seedGains += diff;
    else if (diff < 0) seedLosses += -diff;
  }
  let avgGain = seedGains / seedLen;
  let avgLoss = seedLosses / seedLen;

  const toRsi = (g: number, l: number): number => {
    if (g <= 1e-9 && l <= 1e-9) return 50;
    if (l <= 1e-9) return 85;
    const raw = 100 - 100 / (1 + g / l);
    return Math.round(Math.max(5, Math.min(95, raw)) * 100) / 100;
  };

  const out: LineData<Time>[] = [
    { time: toChartTime(candles[0].time), value: toRsi(avgGain, avgLoss) },
  ];
  for (let i = 1; i < n; i += 1) {
    const diff = candles[i].close - candles[i - 1].close;
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;
    avgGain = alpha * gain + (1 - alpha) * avgGain;
    avgLoss = alpha * loss + (1 - alpha) * avgLoss;
    out.push({
      time: toChartTime(candles[i].time),
      value: toRsi(avgGain, avgLoss),
    });
  }
  return out;
}

export function FeedTradingViewChart({
  variant,
  symbol,
  timeframe,
  sector,
  assetType,
  lastClose,
  changePct,
  candles,
  indicators,
  theme,
  onOpenChart,
}: FeedTradingViewChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const palette = FEED_TV_PALETTE[theme];
  const isMobileVariant = variant === 'mobile';

  const sortedCandles = useMemo(() => sortAndDedupeCandles(candles), [candles]);

  const changeAbs = useMemo(() => {
    if (sortedCandles.length >= 2) {
      const prev = sortedCandles[sortedCandles.length - 2].close;
      const curr = sortedCandles[sortedCandles.length - 1].close;
      if (Number.isFinite(prev) && Number.isFinite(curr)) return curr - prev;
    }
    const denom = 100 + changePct;
    if (Math.abs(denom) > 1e-6) return (lastClose * changePct) / denom;
    return 0;
  }, [sortedCandles, lastClose, changePct]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || sortedCandles.length < 2) return;

    const width = Math.floor(host.clientWidth) || (isMobileVariant ? 390 : 380);
    const height = Math.floor(host.clientHeight) || (isMobileVariant ? 520 : 224);

    const chart = createChart(host, {
      width,
      height,
      layout: {
        background: { type: ColorType.Solid, color: palette.bg },
        textColor: palette.text,
        fontFamily: "'JetBrains Mono', ui-monospace, monospace",
        fontSize: 11,
        panes: {
          separatorColor: palette.separator,
          separatorHoverColor: palette.separator,
          enableResize: false,
        },
      },
      grid: {
        vertLines: { color: palette.grid },
        horzLines: { color: palette.grid },
      },
      crosshair: isMobileVariant
        ? {
            mode: CrosshairMode.Hidden,
            vertLine: { visible: false },
            horzLine: { visible: false },
          }
        : {
            mode: CrosshairMode.Normal,
            vertLine: {
              color: palette.crosshairLine,
              labelBackgroundColor: palette.crosshairLabel,
            },
            horzLine: {
              color: palette.crosshairLine,
              labelBackgroundColor: palette.crosshairLabel,
            },
          },
      rightPriceScale: {
        borderVisible: true,
        borderColor: palette.border,
        autoScale: true,
        scaleMargins: {
          top: isMobileVariant ? 0.14 : 0.08,
          bottom: 0.06,
        },
      },
      timeScale: {
        borderVisible: true,
        borderColor: palette.border,
        timeVisible: timeframe === '1H',
        secondsVisible: false,
        rightOffset: 2,
        fixLeftEdge: true,
        fixRightEdge: false,
      },
      handleScroll: isMobileVariant
        ? false
        : {
            mouseWheel: false,
            pressedMouseMove: true,
            horzTouchDrag: false,
            vertTouchDrag: false,
          },
      handleScale: isMobileVariant
        ? false
        : {
            mouseWheel: false,
            pinch: false,
            axisPressedMouseMove: {
              time: true,
              price: true,
            },
            axisDoubleClickReset: {
              time: true,
              price: true,
            },
          },
    });

    chartRef.current = chart;

    // Pane 0: Main Candlesticks
    const candleSeries = chart.addSeries(
      CandlestickSeries,
      {
        upColor: palette.bull,
        downColor: palette.bear,
        borderUpColor: palette.bull,
        borderDownColor: palette.bear,
        wickUpColor: palette.bull,
        wickDownColor: palette.bear,
        priceLineVisible: true,
        priceLineStyle: LineStyle.Dotted,
        lastValueVisible: true,
      },
      0,
    );

    const tvCandles: CandlestickData<Time>[] = sortedCandles.map((bar) => ({
      time: toChartTime(bar.time),
      open: bar.open,
      high: bar.high,
      low: bar.low,
      close: bar.close,
    }));
    candleSeries.setData(tvCandles);

    // Pane 0: Moving Average Overlays (from indicators if >= 2, else smooth EMA20 + EMA50)
    const overlayLines: Array<{ color: string; data: LineData<Time>[] }> = [];
    for (const ind of indicators) {
      if (ind.type !== 'sma' && ind.type !== 'ema') continue;
      const vals = ind.values;
      if (!vals || vals.length === 0) continue;
      const offset = Math.max(0, sortedCandles.length - vals.length);
      const pts: LineData<Time>[] = [];
      for (let i = 0; i < vals.length; i += 1) {
        const v = vals[i];
        const bar = sortedCandles[offset + i];
        if (v !== null && v !== undefined && Number.isFinite(v) && bar) {
          pts.push({ time: toChartTime(bar.time), value: v });
        }
      }
      if (pts.length >= 2) {
        overlayLines.push({
          color:
            overlayLines.length === 0
              ? palette.fastMa
              : overlayLines.length === 1
                ? palette.slowMa
                : (ind.color ?? palette.fastMa),
          data: pts,
        });
      }
    }

    if (overlayLines.length < 2) {
      overlayLines.length = 0;
      overlayLines.push(
        { color: palette.fastMa, data: computeSmoothEma(sortedCandles, 20, 3) },
        { color: palette.slowMa, data: computeSmoothEma(sortedCandles, 50, 12) },
      );
    }

    for (const overlay of overlayLines.slice(0, 3)) {
      const series = chart.addSeries(
        LineSeries,
        {
          color: overlay.color,
          lineWidth: isMobileVariant ? 2 : 1,
          priceLineVisible: false,
          lastValueVisible: isMobileVariant,
          crosshairMarkerVisible: !isMobileVariant,
        },
        0,
      );
      series.setData(overlay.data);
    }

    // Pane 1: Synced RSI(14) — always on Mobile TradingView view; on Desktop only when RSI is in indicators
    const rsiInd = indicators.find((ind) => ind.type === 'rsi');
    let rsiData: LineData<Time>[] = [];
    if (rsiInd && rsiInd.values.length > 0) {
      const offset = Math.max(0, sortedCandles.length - rsiInd.values.length);
      for (let i = 0; i < rsiInd.values.length; i += 1) {
        const v = rsiInd.values[i];
        const bar = sortedCandles[offset + i];
        if (v !== null && v !== undefined && Number.isFinite(v) && bar) {
          rsiData.push({ time: toChartTime(bar.time), value: v });
        }
      }
    }
    if (isMobileVariant && rsiData.length < 2) {
      rsiData = computeWilderRsi(sortedCandles, 14);
    }

    if (rsiData.length >= 2) {
      const bandData: BaselineData<Time>[] = sortedCandles.map((bar) => ({
        time: toChartTime(bar.time),
        value: 70,
      }));
      const rsiBand = chart.addSeries(
        BaselineSeries,
        {
          baseValue: { type: 'price', price: 30 },
          topLineColor: palette.rsiGuide,
          topFillColor1: palette.rsiBandFill,
          topFillColor2: palette.rsiBandFill,
          bottomLineColor: 'transparent',
          bottomFillColor1: 'transparent',
          bottomFillColor2: 'transparent',
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
          autoscaleInfoProvider: () => ({
            priceRange: { minValue: 16, maxValue: 86 },
          }),
        },
        1,
      );
      rsiBand.setData(bandData);

      const rsiSeries = chart.addSeries(
        LineSeries,
        {
          color: palette.rsiLine,
          lineWidth: 2,
          priceLineVisible: false,
          lastValueVisible: true,
          crosshairMarkerVisible: !isMobileVariant,
          autoscaleInfoProvider: () => ({
            priceRange: { minValue: 16, maxValue: 86 },
          }),
        },
        1,
      );
      rsiSeries.setData(rsiData);

      rsiSeries.createPriceLine({
        price: 50,
        color: palette.rsiMidGuide,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: false,
        title: '',
      });
      rsiSeries.createPriceLine({
        price: 30,
        color: palette.rsiGuide,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: false,
        title: '',
      });

      chart.priceScale('right', 1).applyOptions({
        borderVisible: true,
        borderColor: palette.border,
        scaleMargins: { top: 0.08, bottom: 0.08 },
      });
    }

    const panes = chart.panes();
    if (panes.length >= 2) {
      panes[0].setStretchFactor(0.75);
      panes[1].setStretchFactor(0.25);
    }

    const fitRange = () => {
      chart.timeScale().setVisibleLogicalRange({
        from: -0.5,
        to: sortedCandles.length + 1.2,
      });
    };
    fitRange();

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width < 10 || rect.height < 10) return;
      chart.applyOptions({
        width: Math.floor(rect.width),
        height: Math.floor(rect.height),
      });
      if (isMobileVariant) {
        fitRange();
      }
    });
    observer.observe(host);

    return () => {
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [sortedCandles, indicators, palette, timeframe, isMobileVariant]);

  if (!isMobileVariant) {
    return (
      <div className="desktop-tv-stage" data-theme={theme}>
        <div
          ref={hostRef}
          className="desktop-tv-canvas-host"
          aria-label={`${symbol} ${timeframe} interactive candlestick chart`}
        />
      </div>
    );
  }

  const isUp = changePct >= 0;
  const sectorTag = (assetType === 'index' ? 'INDICES' : sector || 'NSE').toUpperCase();

  return (
    <div className="mobile-tv-stage" data-theme={theme}>
      <div className="mobile-tv-corner" aria-label={`${symbol} ${timeframe} market readout`}>
        <div className="mobile-tv-symbol-line">
          <span>
            {symbol} · {timeframe} · {sectorTag}
          </span>
        </div>
        <div className={`mobile-tv-price-line num ${isUp ? 'is-bull' : 'is-bear'}`}>
          <span>{formatPrice(lastClose)}</span>
          <span>
            {changeAbs >= 0 ? '+' : ''}
            {changeAbs.toFixed(2)} ({formatPct(changePct)})
          </span>
        </div>
      </div>

      {onOpenChart && (
        <button
          type="button"
          className="mobile-tv-open-btn"
          aria-label={`Open full ${symbol} chart`}
          title={`Open full ${symbol} chart`}
          onClick={onOpenChart}
        >
          <Maximize2 size={14} aria-hidden="true" />
        </button>
      )}

      <div
        ref={hostRef}
        className="mobile-tv-canvas-host"
        aria-label={`${symbol} ${timeframe} candlestick chart`}
      />
    </div>
  );
}

interface DesktopFeedChartSlotProps {
  isActive: boolean;
  symbol: string;
  timeframe: Timeframe;
  sector: string;
  assetType: AssetType;
  lastClose: number;
  changePct: number;
  candles: CandleBar[];
  indicators: MiniIndicatorSeries[];
  theme: ResolvedTheme;
}

export function DesktopFeedChartSlot({
  isActive,
  symbol,
  timeframe,
  sector,
  assetType,
  lastClose,
  changePct,
  candles,
  indicators,
  theme,
}: DesktopFeedChartSlotProps) {
  const slotRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const node = slotRef.current;
    if (!node || !isActive) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.some((entry) => entry.isIntersecting);
        setInView(visible);
      },
      { rootMargin: '400px 0px' },
    );

    observer.observe(node);
    return () => observer.disconnect();
  }, [isActive]);

  const shouldMount = isActive && inView;

  return (
    <div ref={slotRef} className="desktop-tv-slot">
      {shouldMount ? (
        <FeedTradingViewChart
          variant="desktop"
          symbol={symbol}
          timeframe={timeframe}
          sector={sector}
          assetType={assetType}
          lastClose={lastClose}
          changePct={changePct}
          candles={candles}
          indicators={indicators}
          theme={theme}
        />
      ) : (
        <div
          className="desktop-tv-stage is-placeholder"
          data-theme={theme}
          aria-label={`${symbol} ${timeframe} chart placeholder`}
        />
      )}
    </div>
  );
}
