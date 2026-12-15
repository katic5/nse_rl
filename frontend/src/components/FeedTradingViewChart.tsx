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
  type ISeriesApi,
  type LineData,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { Maximize2, ThumbsUp } from 'lucide-react';
import { api } from '../api/client';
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
  onDoubleTapLike?: () => void;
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

const MOBILE_HISTORY_BARS = 180;
const MOBILE_DEFAULT_VISIBLE_BARS = 45;
const DESKTOP_DEFAULT_VISIBLE_BARS = 65;
const mobileHistoryCache = new Map<string, CandleBar[]>();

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

function buildOverlayLines(
  bars: CandleBar[],
  indicators: MiniIndicatorSeries[],
  palette: (typeof FEED_TV_PALETTE)[ResolvedTheme],
): Array<{ color: string; data: LineData<Time>[] }> {
  const overlayLines: Array<{ color: string; data: LineData<Time>[] }> = [];
  for (const ind of indicators) {
    if (ind.type !== 'sma' && ind.type !== 'ema') continue;
    const vals = ind.values;
    if (!vals || vals.length === 0) continue;
    const offset = Math.max(0, bars.length - vals.length);
    const pts: LineData<Time>[] = [];
    for (let i = 0; i < vals.length; i += 1) {
      const v = vals[i];
      const bar = bars[offset + i];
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
      { color: palette.fastMa, data: computeSmoothEma(bars, 20, 3) },
      { color: palette.slowMa, data: computeSmoothEma(bars, 50, 12) },
    );
  }
  return overlayLines.slice(0, 3);
}

function buildRsiData(
  bars: CandleBar[],
  indicators: MiniIndicatorSeries[],
  alwaysCompute: boolean,
): LineData<Time>[] {
  const rsiInd = indicators.find((ind) => ind.type === 'rsi');
  if (rsiInd && rsiInd.values.length > 0 && bars.length <= rsiInd.values.length + 2) {
    const out: LineData<Time>[] = [];
    const offset = Math.max(0, bars.length - rsiInd.values.length);
    for (let i = 0; i < rsiInd.values.length; i += 1) {
      const v = rsiInd.values[i];
      const bar = bars[offset + i];
      if (v !== null && v !== undefined && Number.isFinite(v) && bar) {
        out.push({ time: toChartTime(bar.time), value: v });
      }
    }
    if (out.length >= 2) return out;
  }
  return alwaysCompute ? computeWilderRsi(bars, 14) : [];
}

function frameLatestWindow(chart: IChartApi, totalBars: number, isMobile: boolean): void {
  const targetBars = isMobile ? MOBILE_DEFAULT_VISIBLE_BARS : DESKTOP_DEFAULT_VISIBLE_BARS;
  const visibleCount = Math.min(targetBars, totalBars);
  const from = Math.max(0, totalBars - visibleCount) - 0.5;
  const to = totalBars + (isMobile ? 3 : 1.2);
  chart.timeScale().setVisibleLogicalRange({ from, to });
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
  onDoubleTapLike,
}: FeedTradingViewChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const onDoubleTapLikeRef = useRef(onDoubleTapLike);
  const pulseTimerRef = useRef<number | null>(null);
  const [likePulseVisible, setLikePulseVisible] = useState(false);
  const palette = FEED_TV_PALETTE[theme];
  const isMobileVariant = variant === 'mobile';

  useEffect(() => {
    onDoubleTapLikeRef.current = onDoubleTapLike;
  }, [onDoubleTapLike]);

  useEffect(() => {
    return () => {
      if (pulseTimerRef.current !== null) {
        window.clearTimeout(pulseTimerRef.current);
      }
    };
  }, []);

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

    const cacheKey = `${symbol}:${timeframe}`;
    const cachedHistory = isMobileVariant ? mobileHistoryCache.get(cacheKey) : undefined;
    let activeBars =
      cachedHistory && cachedHistory.length >= sortedCandles.length ? cachedHistory : sortedCandles;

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
      crosshair: {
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
        rightOffset: isMobileVariant ? 4 : 2,
        barSpacing: isMobileVariant ? 7.2 : 6,
        minBarSpacing: 0.5,
        fixLeftEdge: false,
        fixRightEdge: false,
      },
      handleScroll: {
        mouseWheel: false,
        pressedMouseMove: true,
        horzTouchDrag: isMobileVariant,
        vertTouchDrag: false,
      },
      handleScale: {
        mouseWheel: false,
        pinch: isMobileVariant,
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

    const setCandleSeriesData = (bars: CandleBar[]) => {
      const tvCandles: CandlestickData<Time>[] = bars.map((bar) => ({
        time: toChartTime(bar.time),
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
      }));
      candleSeries.setData(tvCandles);
    };
    setCandleSeriesData(activeBars);

    // Pane 0: Moving Average Overlays
    const initialOverlays = buildOverlayLines(activeBars, indicators, palette);
    const maSeriesList: Array<ISeriesApi<'Line'>> = [];
    for (const overlay of initialOverlays) {
      const series = chart.addSeries(
        LineSeries,
        {
          color: overlay.color,
          lineWidth: isMobileVariant ? 2 : 1,
          priceLineVisible: false,
          lastValueVisible: isMobileVariant,
          crosshairMarkerVisible: true,
        },
        0,
      );
      series.setData(overlay.data);
      maSeriesList.push(series);
    }

    // Pane 1: Synced RSI(14) — always on Mobile; on Desktop when indicators include RSI
    const initialRsi = buildRsiData(activeBars, indicators, isMobileVariant);
    let rsiBandSeries: ISeriesApi<'Baseline'> | null = null;
    let rsiLineSeries: ISeriesApi<'Line'> | null = null;

    if (initialRsi.length >= 2) {
      const bandData: BaselineData<Time>[] = activeBars.map((bar) => ({
        time: toChartTime(bar.time),
        value: 70,
      }));
      rsiBandSeries = chart.addSeries(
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
      rsiBandSeries.setData(bandData);

      rsiLineSeries = chart.addSeries(
        LineSeries,
        {
          color: palette.rsiLine,
          lineWidth: 2,
          priceLineVisible: false,
          lastValueVisible: true,
          crosshairMarkerVisible: true,
          autoscaleInfoProvider: () => ({
            priceRange: { minValue: 16, maxValue: 86 },
          }),
        },
        1,
      );
      rsiLineSeries.setData(initialRsi);

      rsiLineSeries.createPriceLine({
        price: 50,
        color: palette.rsiMidGuide,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: false,
        title: '',
      });
      rsiLineSeries.createPriceLine({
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

    let currentBarCount = activeBars.length;
    host.dataset.barCount = String(currentBarCount);
    frameLatestWindow(chart, currentBarCount, isMobileVariant);

    // Expose lightweight debug telemetry on DOM host for QA checks without altering UI
    const updateRangeAttrs = () => {
      const range = chart.timeScale().getVisibleLogicalRange();
      if (range) {
        host.dataset.rangeFrom = range.from.toFixed(2);
        host.dataset.rangeTo = range.to.toFixed(2);
      }
      const pRange = chart.priceScale('right', 0).getVisibleRange();
      if (pRange && pRange.to > pRange.from) {
        host.dataset.priceSpan = (pRange.to - pRange.from).toFixed(2);
      }
    };
    updateRangeAttrs();
    chart.timeScale().subscribeVisibleLogicalRangeChange(updateRangeAttrs);

    const isInsidePlotArea = (clientX: number, clientY: number): boolean => {
      const hostRect = host.getBoundingClientRect();
      const rightAxisW = Math.max(chart.priceScale('right', 0).width(), 56);
      const timeAxisH = Math.max(chart.timeScale().height(), 24);
      return (
        clientX >= hostRect.left &&
        clientX < hostRect.right - rightAxisW &&
        clientY >= hostRect.top &&
        clientY < hostRect.bottom - timeAxisH
      );
    };

    const triggerLikePulse = () => {
      setLikePulseVisible(true);
      if (pulseTimerRef.current !== null) {
        window.clearTimeout(pulseTimerRef.current);
      }
      pulseTimerRef.current = window.setTimeout(() => {
        pulseTimerRef.current = null;
        setLikePulseVisible(false);
      }, 380);
    };

    // Double-tap on mobile plot area triggers Like + auto-scroll (guarded against pans, swipes, pinches, and axis taps)
    let userInteracted = false;
    const activePointers = new Set<number>();
    let activeTap: { pointerId: number; startX: number; startY: number; moved: boolean } | null =
      null;
    let lastTap: { time: number; x: number; y: number } | null = null;

    const onPointerDown = (e: PointerEvent) => {
      if (!isMobileVariant) return;
      userInteracted = true;
      activePointers.add(e.pointerId);
      if (activePointers.size > 1 || !e.isPrimary) {
        activeTap = null;
        lastTap = null;
        return;
      }
      if (isInsidePlotArea(e.clientX, e.clientY)) {
        activeTap = {
          pointerId: e.pointerId,
          startX: e.clientX,
          startY: e.clientY,
          moved: false,
        };
      } else {
        activeTap = null;
        lastTap = null;
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!activeTap || e.pointerId !== activeTap.pointerId) return;
      if (Math.hypot(e.clientX - activeTap.startX, e.clientY - activeTap.startY) >= 12) {
        activeTap.moved = true;
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (!isMobileVariant || !activeTap || e.pointerId !== activeTap.pointerId) return;
      const tap = activeTap;
      activeTap = null;

      const distFromDown = Math.hypot(e.clientX - tap.startX, e.clientY - tap.startY);
      if (tap.moved || distFromDown >= 12 || !isInsidePlotArea(e.clientX, e.clientY)) {
        lastTap = null;
        return;
      }

      const now = performance.now();
      if (
        lastTap &&
        now - lastTap.time <= 320 &&
        Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) <= 36
      ) {
        lastTap = null;
        triggerLikePulse();
        onDoubleTapLikeRef.current?.();
      } else {
        lastTap = { time: now, x: e.clientX, y: e.clientY };
      }
    };

    const onPointerCancel = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (activeTap && e.pointerId === activeTap.pointerId) {
        activeTap = null;
      }
    };

    // Right price-axis vertical touch drag scaler for mobile touch screens
    interface AxisTouchState {
      touchId: number;
      startY: number;
      startFrom: number;
      startTo: number;
    }
    let axisTouch: AxisTouchState | null = null;

    const onTouchStart = (e: TouchEvent) => {
      if (!isMobileVariant) return;
      userInteracted = true;
      if (e.touches.length !== 1) {
        axisTouch = null;
        return;
      }
      const touch = e.touches[0];
      const hostRect = host.getBoundingClientRect();
      const rightAxisW = Math.max(chart.priceScale('right', 0).width(), 56);
      const onRightAxis = touch.clientX >= hostRect.right - rightAxisW;

      if (onRightAxis) {
        const range = chart.priceScale('right', 0).getVisibleRange();
        if (range && range.to > range.from) {
          axisTouch = {
            touchId: touch.identifier,
            startY: touch.clientY,
            startFrom: range.from,
            startTo: range.to,
          };
        }
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (!axisTouch) return;
      const touch = Array.from(e.touches).find((t) => t.identifier === axisTouch?.touchId);
      if (!touch) return;
      const dy = touch.clientY - axisTouch.startY;
      if (Math.abs(dy) < 3) return;
      if (e.cancelable) e.preventDefault();
      e.stopPropagation();

      const mid = (axisTouch.startFrom + axisTouch.startTo) / 2;
      const half = (axisTouch.startTo - axisTouch.startFrom) / 2;
      const factor = Math.exp(dy * 0.007);
      const nextHalf = Math.max(half * factor, 1e-4);
      const priceScale = chart.priceScale('right', 0);
      priceScale.setAutoScale(false);
      priceScale.setVisibleRange({
        from: mid - nextHalf,
        to: mid + nextHalf,
      });
      host.dataset.priceSpan = (2 * nextHalf).toFixed(2);
    };

    const onTouchEnd = (e: TouchEvent) => {
      if (axisTouch) {
        const ended = Array.from(e.changedTouches).some((t) => t.identifier === axisTouch?.touchId);
        if (ended) axisTouch = null;
      }
    };

    const onTouchCancel = () => {
      axisTouch = null;
    };

    if (isMobileVariant) {
      host.addEventListener('pointerdown', onPointerDown, { passive: true });
      host.addEventListener('pointermove', onPointerMove, { passive: true });
      host.addEventListener('pointerup', onPointerUp, { passive: true });
      host.addEventListener('pointercancel', onPointerCancel, { passive: true });
      host.addEventListener('touchstart', onTouchStart, { passive: true });
      host.addEventListener('touchmove', onTouchMove, { passive: false });
      host.addEventListener('touchend', onTouchEnd, { passive: true });
      host.addEventListener('touchcancel', onTouchCancel, { passive: true });
    }

    // Seamlessly upgrade mobile chart to full 180-bar historical depth in place (zero flicker)
    const historyController = new AbortController();
    if (isMobileVariant && (!cachedHistory || cachedHistory.length < MOBILE_HISTORY_BARS)) {
      void api
        .getChart(symbol, timeframe, [], MOBILE_HISTORY_BARS, historyController.signal)
        .then((res) => {
          if (historyController.signal.aborted) return;
          const extended = sortAndDedupeCandles(res.candles);
          if (extended.length <= currentBarCount) {
            mobileHistoryCache.set(cacheKey, activeBars);
            return;
          }
          mobileHistoryCache.set(cacheKey, extended);
          const prevRange = chart.timeScale().getVisibleLogicalRange();
          const prevCount = currentBarCount;
          const delta = extended.length - prevCount;

          activeBars = extended;
          currentBarCount = extended.length;
          host.dataset.barCount = String(currentBarCount);

          setCandleSeriesData(extended);
          const nextOverlays = buildOverlayLines(extended, [], palette);
          for (let i = 0; i < maSeriesList.length && i < nextOverlays.length; i += 1) {
            maSeriesList[i].setData(nextOverlays[i].data);
          }
          if (rsiBandSeries && rsiLineSeries) {
            const nextRsi = computeWilderRsi(extended, 14);
            if (nextRsi.length >= 2) {
              rsiBandSeries.setData(
                extended.map((bar) => ({ time: toChartTime(bar.time), value: 70 })),
              );
              rsiLineSeries.setData(nextRsi);
            }
          }

          if (userInteracted && prevRange) {
            chart.timeScale().setVisibleLogicalRange({
              from: prevRange.from + delta,
              to: prevRange.to + delta,
            });
          } else {
            frameLatestWindow(chart, currentBarCount, true);
          }
          updateRangeAttrs();
        })
        .catch(() => {
          // keep initial 65-bar chart seamlessly on transient error
        });
    }

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width < 10 || rect.height < 10) return;
      chart.applyOptions({
        width: Math.floor(rect.width),
        height: Math.floor(rect.height),
      });
      if (isMobileVariant && !userInteracted) {
        frameLatestWindow(chart, currentBarCount, true);
        updateRangeAttrs();
      }
    });
    observer.observe(host);

    return () => {
      historyController.abort();
      if (isMobileVariant) {
        host.removeEventListener('pointerdown', onPointerDown);
        host.removeEventListener('pointermove', onPointerMove);
        host.removeEventListener('pointerup', onPointerUp);
        host.removeEventListener('pointercancel', onPointerCancel);
        host.removeEventListener('touchstart', onTouchStart);
        host.removeEventListener('touchmove', onTouchMove);
        host.removeEventListener('touchend', onTouchEnd);
        host.removeEventListener('touchcancel', onTouchCancel);
      }
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(updateRangeAttrs);
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [sortedCandles, indicators, palette, symbol, timeframe, isMobileVariant]);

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
        aria-label={`${symbol} ${timeframe} interactive candlestick chart`}
      />

      {likePulseVisible && (
        <div className="mobile-tv-like-pulse" aria-hidden="true">
          <ThumbsUp size={34} />
        </div>
      )}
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
