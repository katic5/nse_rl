import {
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from 'react';
import {
  BaselineSeries,
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  type BaselineData,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type LineData,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import { Maximize2, ThumbsUp } from 'lucide-react';
import { api } from '../api/client';
import type { AssetType, CandleBar, IndicatorConfig, Timeframe } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatPct, formatPrice } from '../lib/format';
import { getIndicatorColor } from '../lib/indicators';

export interface FeedTradingViewChartProps {
  variant: 'mobile' | 'desktop';
  symbol: string;
  timeframe: Timeframe;
  sector: string;
  assetType: AssetType;
  lastClose: number;
  changePct: number;
  candles: CandleBar[];
  activeIndicators?: IndicatorConfig[];
  theme: ResolvedTheme;
  onOpenChart?: () => void;
  onDoubleTapLike?: () => void;
  overlayActions?: ReactNode;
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
    bbMid: 'rgba(139, 149, 167, 0.55)',
    volUp: 'rgba(8, 153, 129, 0.28)',
    volDown: 'rgba(242, 54, 69, 0.26)',
    volMa: 'rgba(148, 163, 184, 0.55)',
    rsiBandFill: 'rgba(207, 149, 69, 0.09)',
    rsiGuide: 'rgba(148, 163, 184, 0.34)',
    rsiMidGuide: 'rgba(148, 163, 184, 0.2)',
    rsi80Guide: 'rgba(242, 54, 69, 0.42)',
    macdSignal: '#cf9545',
    macdPos: 'rgba(8, 153, 129, 0.52)',
    macdNeg: 'rgba(242, 54, 69, 0.48)',
    macdZero: 'rgba(148, 163, 184, 0.26)',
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
    bbMid: 'rgba(92, 106, 125, 0.55)',
    volUp: 'rgba(8, 153, 129, 0.24)',
    volDown: 'rgba(224, 62, 75, 0.22)',
    volMa: 'rgba(92, 106, 125, 0.52)',
    rsiBandFill: 'rgba(207, 149, 69, 0.08)',
    rsiGuide: 'rgba(92, 106, 125, 0.3)',
    rsiMidGuide: 'rgba(92, 106, 125, 0.18)',
    rsi80Guide: 'rgba(224, 62, 75, 0.38)',
    macdSignal: '#c4832c',
    macdPos: 'rgba(8, 153, 129, 0.46)',
    macdNeg: 'rgba(224, 62, 75, 0.42)',
    macdZero: 'rgba(92, 106, 125, 0.24)',
  },
} as const;

type FeedPalette = (typeof FEED_TV_PALETTE)[ResolvedTheme];

const EMPTY_INDICATORS: IndicatorConfig[] = [];
const MOBILE_HISTORY_BARS = 180;
const MOBILE_DEFAULT_VISIBLE_BARS = 45;
const DESKTOP_DEFAULT_VISIBLE_BARS = 65;
const mobileHistoryCache = new Map<string, CandleBar[]>();
let mobileHistoryCacheEpoch = 0;
const mobileHistoryCacheListeners = new Set<() => void>();

function subscribeMobileHistoryCache(listener: () => void): () => void {
  mobileHistoryCacheListeners.add(listener);
  return () => {
    mobileHistoryCacheListeners.delete(listener);
  };
}

function getMobileHistoryCacheEpoch(): number {
  return mobileHistoryCacheEpoch;
}

// eslint-disable-next-line react-refresh/only-export-components
export function clearFeedMobileHistoryCache(): void {
  mobileHistoryCache.clear();
  mobileHistoryCacheEpoch += 1;
  for (const listener of mobileHistoryCacheListeners) {
    listener();
  }
}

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

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function computeSmaSeries(bars: CandleBar[], period: number): LineData<Time>[] {
  const n = bars.length;
  const p = Math.max(2, Math.round(period));
  if (n === 0) return [];
  const progressiveFallback = n < p;
  const out: LineData<Time>[] = [];
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += bars[i].close;
    if (i >= p) sum -= bars[i - p].close;
    if (i >= p - 1) {
      out.push({ time: toChartTime(bars[i].time), value: round2(sum / p) });
    } else if (progressiveFallback) {
      out.push({ time: toChartTime(bars[i].time), value: round2(sum / (i + 1)) });
    }
  }
  return out;
}

function computeEmaSeries(bars: CandleBar[], period: number): LineData<Time>[] {
  const n = bars.length;
  const p = Math.max(2, Math.round(period));
  if (n === 0) return [];
  const alpha = 2 / (p + 1);
  const oneMinus = 1 - alpha;
  const progressiveFallback = n < p;
  let ema = bars[0].close;
  const out: LineData<Time>[] = [];
  if (progressiveFallback) {
    out.push({ time: toChartTime(bars[0].time), value: round2(ema) });
  }
  for (let i = 1; i < n; i += 1) {
    ema = alpha * bars[i].close + oneMinus * ema;
    if (i >= p - 1 || progressiveFallback) {
      out.push({ time: toChartTime(bars[i].time), value: round2(ema) });
    }
  }
  return out;
}

function computeBollingerSeries(
  bars: CandleBar[],
  period: number,
  stdDev: number,
): { upper: LineData<Time>[]; middle: LineData<Time>[]; lower: LineData<Time>[] } {
  const n = bars.length;
  const p = Math.max(2, Math.min(Math.round(period), Math.max(2, n)));
  const upper: LineData<Time>[] = [];
  const middle: LineData<Time>[] = [];
  const lower: LineData<Time>[] = [];
  if (n < 2) return { upper, middle, lower };

  for (let i = p - 1; i < n; i += 1) {
    let sum = 0;
    for (let j = i - p + 1; j <= i; j += 1) sum += bars[j].close;
    const mid = sum / p;
    let varSum = 0;
    for (let j = i - p + 1; j <= i; j += 1) {
      const d = bars[j].close - mid;
      varSum += d * d;
    }
    const sd = Math.sqrt(varSum / p);
    const t = toChartTime(bars[i].time);
    upper.push({ time: t, value: round2(mid + stdDev * sd) });
    middle.push({ time: t, value: round2(mid) });
    lower.push({ time: t, value: round2(mid - stdDev * sd) });
  }
  return { upper, middle, lower };
}

function computeVolumeSeries(
  bars: CandleBar[],
  maPeriod: number,
  palette: FeedPalette,
): { hist: HistogramData<Time>[]; ma: LineData<Time>[] } {
  const p = Math.max(2, Math.round(maPeriod));
  const hist: HistogramData<Time>[] = [];
  const ma: LineData<Time>[] = [];
  let sum = 0;
  for (let i = 0; i < bars.length; i += 1) {
    const bar = bars[i];
    const vol = Number.isFinite(bar.volume) ? Math.max(0, bar.volume) : 0;
    const t = toChartTime(bar.time);
    hist.push({
      time: t,
      value: vol,
      color: bar.close >= bar.open ? palette.volUp : palette.volDown,
    });
    sum += vol;
    if (i >= p) {
      const prevVol = bars[i - p].volume;
      sum -= Number.isFinite(prevVol) ? Math.max(0, prevVol) : 0;
    }
    const denom = Math.min(i + 1, p);
    ma.push({ time: t, value: Math.round(sum / denom) });
  }
  return { hist, ma };
}

function computeRsiSeries(bars: CandleBar[], period = 14): LineData<Time>[] {
  const n = bars.length;
  const p = Math.max(2, Math.round(period));
  if (n < 2) return [];
  const alpha = 1 / p;
  const oneMinus = 1 - alpha;
  const progressiveFallback = n <= p;

  let avgGain = Math.max(0, bars[1].close - bars[0].close);
  let avgLoss = Math.max(0, bars[0].close - bars[1].close);

  const toRsi = (g: number, l: number): number => {
    if (g <= 1e-9 && l <= 1e-9) return 50;
    if (l <= 1e-9) return 100;
    return round2(Math.max(0, Math.min(100, 100 - 100 / (1 + g / l))));
  };

  const out: LineData<Time>[] = [];
  if (progressiveFallback) {
    out.push({ time: toChartTime(bars[1].time), value: toRsi(avgGain, avgLoss) });
  }
  for (let i = 2; i < n; i += 1) {
    const delta = bars[i].close - bars[i - 1].close;
    const gain = delta > 0 ? delta : 0;
    const loss = delta < 0 ? -delta : 0;
    avgGain = alpha * gain + oneMinus * avgGain;
    avgLoss = alpha * loss + oneMinus * avgLoss;
    if (i >= p || progressiveFallback) {
      out.push({ time: toChartTime(bars[i].time), value: toRsi(avgGain, avgLoss) });
    }
  }
  return out;
}

function computeMacdSeries(
  bars: CandleBar[],
  fast: number,
  slow: number,
  signal: number,
  palette: FeedPalette,
): { macd: LineData<Time>[]; signal: LineData<Time>[]; hist: HistogramData<Time>[] } {
  const n = bars.length;
  const fP = Math.max(2, Math.round(fast));
  const sP = Math.max(fP + 1, Math.round(slow));
  const sigP = Math.max(2, Math.round(signal));
  const macd: LineData<Time>[] = [];
  const sig: LineData<Time>[] = [];
  const hist: HistogramData<Time>[] = [];
  if (n < 2) return { macd, signal: sig, hist };

  const aFast = 2 / (fP + 1);
  const aSlow = 2 / (sP + 1);
  const aSig = 2 / (sigP + 1);
  const progressiveFallback = n < sP + sigP;

  let emaF = bars[0].close;
  let emaS = bars[0].close;
  let sigVal = 0;
  let sigCount = 0;

  for (let i = 0; i < n; i += 1) {
    if (i > 0) {
      emaF = aFast * bars[i].close + (1 - aFast) * emaF;
      emaS = aSlow * bars[i].close + (1 - aSlow) * emaS;
    }
    if (i >= sP - 1 || progressiveFallback) {
      const m = emaF - emaS;
      const t = toChartTime(bars[i].time);
      macd.push({ time: t, value: round2(m) });
      if (sigCount === 0) {
        sigVal = m;
      } else {
        sigVal = aSig * m + (1 - aSig) * sigVal;
      }
      sigCount += 1;
      if (sigCount >= sigP || progressiveFallback) {
        const h = m - sigVal;
        sig.push({ time: t, value: round2(sigVal) });
        hist.push({
          time: t,
          value: round2(h),
          color: h >= 0 ? palette.macdPos : palette.macdNeg,
        });
      }
    }
  }
  return { macd, signal: sig, hist };
}

function frameLatestWindow(chart: IChartApi, totalBars: number, isMobile: boolean): void {
  const targetBars = isMobile ? MOBILE_DEFAULT_VISIBLE_BARS : DESKTOP_DEFAULT_VISIBLE_BARS;
  const visibleCount = Math.min(targetBars, totalBars);
  const from = Math.max(0, totalBars - visibleCount) - 0.5;
  const to = totalBars + (isMobile ? 10.5 : 1.2);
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
  activeIndicators = EMPTY_INDICATORS,
  theme,
  onOpenChart,
  onDoubleTapLike,
  overlayActions,
}: FeedTradingViewChartProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const onDoubleTapLikeRef = useRef(onDoubleTapLike);
  const pulseTimerRef = useRef<number | null>(null);
  const [likePulseVisible, setLikePulseVisible] = useState(false);
  const palette = FEED_TV_PALETTE[theme];
  const isMobileVariant = variant === 'mobile';
  const mobileCacheEpoch = useSyncExternalStore(
    subscribeMobileHistoryCache,
    getMobileHistoryCacheEpoch,
    getMobileHistoryCacheEpoch,
  );
  const effectiveMobileCacheEpoch = isMobileVariant ? mobileCacheEpoch : 0;

  const visibleIndicators = useMemo(
    () => activeIndicators.filter((ind) => ind.visible !== false),
    [activeIndicators],
  );
  const expectedPaneCount = useMemo(() => {
    let panes = 1;
    if (visibleIndicators.some((ind) => ind.type === 'rsi')) panes += 1;
    if (visibleIndicators.some((ind) => ind.type === 'macd')) panes += 1;
    return panes;
  }, [visibleIndicators]);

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
        rightOffset: isMobileVariant ? 11 : 2,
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

    // Pane 0: Pure Candlesticks (always rendered)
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

    let disposed = false;
    let scaleMeasureRaf: number | null = null;
    const syncRightScaleWidth = () => {
      if (disposed || !isMobileVariant) return;
      const stage = stageRef.current;
      if (!stage) return;
      const scaleWidth = Math.ceil(chart.priceScale('right', 0).width());
      if (Number.isFinite(scaleWidth) && scaleWidth > 0) {
        stage.style.setProperty('--chart-right-scale-width', `${scaleWidth}px`);
      }
    };
    const scheduleRightScaleSync = () => {
      if (disposed || !isMobileVariant) return;
      if (scaleMeasureRaf !== null) {
        cancelAnimationFrame(scaleMeasureRaf);
      }
      scaleMeasureRaf = requestAnimationFrame(() => {
        scaleMeasureRaf = null;
        syncRightScaleWidth();
      });
    };

    const setCandleSeriesData = (bars: CandleBar[]) => {
      const tvCandles: CandlestickData<Time>[] = bars.map((bar) => ({
        time: toChartTime(bar.time),
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
      }));
      candleSeries.setData(tvCandles);
      syncRightScaleWidth();
    };
    setCandleSeriesData(activeBars);

    // Optional explicitly enabled indicators ONLY (0 overlays & 0 sub-panes by default)
    const indicatorUpdaters: Array<(bars: CandleBar[]) => void> = [];

    // 1. Price overlays (SMA, EMA, Bollinger Bands) on Pane 0
    visibleIndicators.forEach((ind, idx) => {
      const color = getIndicatorColor(ind, idx);
      if (ind.type === 'sma' || ind.type === 'ema') {
        const period = Math.max(2, Math.round(Number(ind.params.period ?? 20)));
        const series = chart.addSeries(
          LineSeries,
          {
            color,
            lineWidth: isMobileVariant ? 2 : 1,
            priceLineVisible: false,
            lastValueVisible: isMobileVariant,
            crosshairMarkerVisible: true,
          },
          0,
        );
        indicatorUpdaters.push((bars) => {
          const data =
            ind.type === 'sma' ? computeSmaSeries(bars, period) : computeEmaSeries(bars, period);
          series.setData(data);
        });
      } else if (ind.type === 'bb') {
        const period = Math.max(2, Math.round(Number(ind.params.period ?? 20)));
        const std = Number(ind.params.std ?? 2);
        const upperSeries = chart.addSeries(
          LineSeries,
          {
            color,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          },
          0,
        );
        const midSeries = chart.addSeries(
          LineSeries,
          {
            color: palette.bbMid,
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          },
          0,
        );
        const lowerSeries = chart.addSeries(
          LineSeries,
          {
            color,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          },
          0,
        );
        indicatorUpdaters.push((bars) => {
          const bb = computeBollingerSeries(bars, period, Number.isFinite(std) ? std : 2);
          upperSeries.setData(bb.upper);
          midSeries.setData(bb.middle);
          lowerSeries.setData(bb.lower);
        });
      }
    });

    // 2. Volume overlay on Pane 0 (only when explicitly enabled)
    const volumeInd = visibleIndicators.find((ind) => ind.type === 'volume');
    if (volumeInd) {
      const maPeriod = Math.max(2, Math.round(Number(volumeInd.params.ma_period ?? 20)));
      const volHist = chart.addSeries(
        HistogramSeries,
        {
          priceFormat: { type: 'volume' },
          priceScaleId: 'volume',
          priceLineVisible: false,
          lastValueVisible: false,
        },
        0,
      );
      chart.priceScale('volume', 0).applyOptions({
        scaleMargins: { top: 0.8, bottom: 0 },
      });
      const volMaSeries = chart.addSeries(
        LineSeries,
        {
          color: palette.volMa,
          lineWidth: 1,
          priceScaleId: 'volume',
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
        },
        0,
      );
      indicatorUpdaters.push((bars) => {
        const vol = computeVolumeSeries(bars, maPeriod, palette);
        volHist.setData(vol.hist);
        volMaSeries.setData(vol.ma);
      });
    }

    // 3. Lower synced panes (created ONLY when RSI or MACD is explicitly enabled)
    let nextPane = 1;
    const rsiIndicators = visibleIndicators.filter((ind) => ind.type === 'rsi');
    if (rsiIndicators.length > 0) {
      const rsiPaneIndex = nextPane;
      nextPane += 1;

      const rsiBandSeries = chart.addSeries(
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
        rsiPaneIndex,
      );
      indicatorUpdaters.push((bars) => {
        const bandData: BaselineData<Time>[] = bars.map((bar) => ({
          time: toChartTime(bar.time),
          value: 70,
        }));
        rsiBandSeries.setData(bandData);
      });

      let guidesAdded = false;
      rsiIndicators.forEach((rsiInd, idx) => {
        const period = Math.max(2, Math.round(Number(rsiInd.params.period ?? 14)));
        const rsiLineSeries = chart.addSeries(
          LineSeries,
          {
            color: getIndicatorColor(rsiInd, idx),
            lineWidth: isMobileVariant ? 2 : 1,
            priceLineVisible: false,
            lastValueVisible: isMobileVariant,
            crosshairMarkerVisible: true,
            autoscaleInfoProvider: () => ({
              priceRange: { minValue: 16, maxValue: 86 },
            }),
          },
          rsiPaneIndex,
        );
        if (!guidesAdded) {
          guidesAdded = true;
          rsiLineSeries.createPriceLine({
            price: 80,
            color: palette.rsi80Guide,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: false,
            title: '',
          });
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
        }
        indicatorUpdaters.push((bars) => {
          rsiLineSeries.setData(computeRsiSeries(bars, period));
        });
      });

      chart.priceScale('right', rsiPaneIndex).applyOptions({
        borderVisible: true,
        borderColor: palette.border,
        scaleMargins: { top: 0.08, bottom: 0.08 },
      });
    }

    const macdIndicators = visibleIndicators.filter((ind) => ind.type === 'macd');
    if (macdIndicators.length > 0) {
      const macdPaneIndex = nextPane;
      nextPane += 1;

      macdIndicators.forEach((macdInd, idx) => {
        const fast = Math.max(2, Math.round(Number(macdInd.params.fast ?? 12)));
        const slow = Math.max(fast + 1, Math.round(Number(macdInd.params.slow ?? 26)));
        const sig = Math.max(2, Math.round(Number(macdInd.params.signal ?? 9)));

        const histSeries = chart.addSeries(
          HistogramSeries,
          {
            priceLineVisible: false,
            lastValueVisible: false,
          },
          macdPaneIndex,
        );
        const macdLine = chart.addSeries(
          LineSeries,
          {
            color: getIndicatorColor(macdInd, idx),
            lineWidth: isMobileVariant ? 2 : 1,
            priceLineVisible: false,
            lastValueVisible: isMobileVariant,
            crosshairMarkerVisible: true,
          },
          macdPaneIndex,
        );
        const sigLine = chart.addSeries(
          LineSeries,
          {
            color: palette.macdSignal,
            lineWidth: 1,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          },
          macdPaneIndex,
        );
        if (idx === 0) {
          macdLine.createPriceLine({
            price: 0,
            color: palette.macdZero,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: false,
            title: '',
          });
        }
        indicatorUpdaters.push((bars) => {
          const data = computeMacdSeries(bars, fast, slow, sig, palette);
          histSeries.setData(data.hist);
          macdLine.setData(data.macd);
          sigLine.setData(data.signal);
        });
      });

      chart.priceScale('right', macdPaneIndex).applyOptions({
        borderVisible: true,
        borderColor: palette.border,
        scaleMargins: { top: 0.12, bottom: 0.12 },
      });
    }

    const applyIndicatorData = (bars: CandleBar[]) => {
      for (const update of indicatorUpdaters) {
        update(bars);
      }
    };
    applyIndicatorData(activeBars);

    const panes = chart.panes();
    if (panes.length === 2) {
      panes[0].setStretchFactor(isMobileVariant ? 0.74 : 0.68);
      panes[1].setStretchFactor(isMobileVariant ? 0.26 : 0.32);
    } else if (panes.length >= 3) {
      panes[0].setStretchFactor(0.56);
      panes[1].setStretchFactor(0.22);
      panes[2].setStretchFactor(0.22);
    }

    let currentBarCount = activeBars.length;
    host.dataset.barCount = String(currentBarCount);
    host.dataset.indicatorCount = String(visibleIndicators.length);
    host.dataset.paneCount = String(panes.length);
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
      syncRightScaleWidth();
    };
    updateRangeAttrs();
    scheduleRightScaleSync();
    if (isMobileVariant && typeof document !== 'undefined' && document.fonts?.ready) {
      void document.fonts.ready.then(() => {
        if (!disposed) scheduleRightScaleSync();
      });
    }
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
    const historyCacheEpoch = mobileHistoryCacheEpoch;
    if (isMobileVariant && (!cachedHistory || cachedHistory.length < MOBILE_HISTORY_BARS)) {
      void api
        .getChart(symbol, timeframe, [], MOBILE_HISTORY_BARS, historyController.signal)
        .then((res) => {
          if (historyController.signal.aborted || historyCacheEpoch !== mobileHistoryCacheEpoch) {
            return;
          }
          const extended = sortAndDedupeCandles(res.candles);
          if (extended.length === 0 || extended.length < currentBarCount) {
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
          applyIndicatorData(extended);

          if (userInteracted && prevRange) {
            chart.timeScale().setVisibleLogicalRange({
              from: prevRange.from + delta,
              to: prevRange.to + delta,
            });
          } else {
            frameLatestWindow(chart, currentBarCount, true);
          }
          updateRangeAttrs();
          scheduleRightScaleSync();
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
      syncRightScaleWidth();
      scheduleRightScaleSync();
    });
    observer.observe(host);

    return () => {
      disposed = true;
      if (scaleMeasureRaf !== null) {
        cancelAnimationFrame(scaleMeasureRaf);
        scaleMeasureRaf = null;
      }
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
  }, [
    sortedCandles,
    visibleIndicators,
    palette,
    symbol,
    timeframe,
    isMobileVariant,
    effectiveMobileCacheEpoch,
  ]);

  if (!isMobileVariant) {
    return (
      <div className="desktop-tv-stage" data-theme={theme}>
        <div
          ref={hostRef}
          className="desktop-tv-canvas-host"
          data-indicator-count={visibleIndicators.length}
          data-pane-count={expectedPaneCount}
          aria-label={`${symbol} ${timeframe} interactive candlestick chart`}
        />
      </div>
    );
  }

  const isUp = changePct >= 0;
  const sectorTag = (assetType === 'index' ? 'INDICES' : sector || 'NSE').toUpperCase();

  return (
    <div ref={stageRef} className="mobile-tv-stage" data-theme={theme}>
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
        data-indicator-count={visibleIndicators.length}
        data-pane-count={expectedPaneCount}
        aria-label={`${symbol} ${timeframe} interactive candlestick chart`}
      />

      {overlayActions}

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
  activeIndicators?: IndicatorConfig[];
  theme: ResolvedTheme;
}

// Stagger desktop TradingView mounts (max 2 charts per frame) so simultaneous
// IntersectionObserver callbacks never cause a >50ms main-thread Long Task.
const MAX_CHARTS_PER_FRAME = 2;
const pendingChartMounts: Array<() => void> = [];
let mountDrainRaf: number | null = null;

function drainChartMountQueue(): void {
  mountDrainRaf = null;
  let remaining = MAX_CHARTS_PER_FRAME;
  while (remaining > 0 && pendingChartMounts.length > 0) {
    const task = pendingChartMounts.shift();
    if (task) {
      task();
      remaining -= 1;
    }
  }
  if (pendingChartMounts.length > 0) {
    mountDrainRaf = requestAnimationFrame(drainChartMountQueue);
  }
}

function enqueueChartMount(task: () => void): () => void {
  pendingChartMounts.push(task);
  if (mountDrainRaf === null) {
    mountDrainRaf = requestAnimationFrame(drainChartMountQueue);
  }
  return () => {
    const idx = pendingChartMounts.indexOf(task);
    if (idx !== -1) {
      pendingChartMounts.splice(idx, 1);
    }
  };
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
  activeIndicators = EMPTY_INDICATORS,
  theme,
}: DesktopFeedChartSlotProps) {
  const slotRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const node = slotRef.current;
    if (!node || !isActive) return;

    let cancelQueuedMount: (() => void) | null = null;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.some((entry) => entry.isIntersecting);
        if (visible) {
          if (!cancelQueuedMount) {
            cancelQueuedMount = enqueueChartMount(() => {
              cancelQueuedMount = null;
              setInView(true);
            });
          }
        } else {
          if (cancelQueuedMount) {
            cancelQueuedMount();
            cancelQueuedMount = null;
          }
          setInView(false);
        }
      },
      { rootMargin: '160px 0px' },
    );

    observer.observe(node);
    return () => {
      if (cancelQueuedMount) {
        cancelQueuedMount();
        cancelQueuedMount = null;
      }
      observer.disconnect();
    };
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
          activeIndicators={activeIndicators}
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
