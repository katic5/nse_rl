import { useEffect, useImperativeHandle, useMemo, useRef, type ReactNode, type Ref } from 'react';
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type LineData,
  type Time,
  type UTCTimestamp,
} from 'lightweight-charts';
import type { CandleBar, IndicatorSeries, Timeframe } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatPrice } from '../lib/format';

export interface TradingViewChartHandle {
  zoomIn: () => void;
  zoomOut: () => void;
  resetView: () => void;
}

interface TradingViewChartProps {
  ref?: Ref<TradingViewChartHandle>;
  symbol: string;
  timeframe: Timeframe;
  candles: CandleBar[];
  indicators: IndicatorSeries[];
  theme: ResolvedTheme;
  loading?: boolean;
  overlayActions?: ReactNode;
}

const CHART_PALETTE = {
  dark: {
    bg: '#1a202c',
    text: '#909fb5',
    grid: 'rgba(189, 204, 226, 0.06)',
    border: 'rgba(189, 204, 226, 0.13)',
    separator: 'rgba(189, 204, 226, 0.16)',
    separatorHover: 'rgba(117, 169, 214, 0.42)',
    crosshairLine: 'rgba(189, 204, 226, 0.34)',
    crosshairLabel: '#293244',
    bull: '#4ea885',
    bear: '#d16d6d',
    volUp: 'rgba(78, 168, 133, 0.34)',
    volDown: 'rgba(209, 109, 109, 0.34)',
    volMa: '#d4a660',
    bbMid: '#9aa4d8',
    rsi80: 'rgba(227, 145, 145, 0.56)',
    rsi70: 'rgba(227, 190, 130, 0.44)',
    rsi30: 'rgba(114, 199, 164, 0.52)',
    zeroLine: 'rgba(189, 204, 226, 0.3)',
    macdHistUp: 'rgba(78, 168, 133, 0.46)',
    macdHistDown: 'rgba(209, 109, 109, 0.46)',
    macdLine: '#75a9d6',
    macdSignal: '#d4a660',
  },
  light: {
    bg: '#ffffff',
    text: '#5c6d82',
    grid: 'rgba(34, 50, 74, 0.06)',
    border: 'rgba(34, 50, 74, 0.11)',
    separator: 'rgba(34, 50, 74, 0.13)',
    separatorHover: 'rgba(56, 113, 163, 0.4)',
    crosshairLine: 'rgba(60, 75, 95, 0.32)',
    crosshairLabel: '#3b4c61',
    bull: '#2f8c68',
    bear: '#c45858',
    volUp: 'rgba(47, 140, 104, 0.28)',
    volDown: 'rgba(196, 88, 88, 0.28)',
    volMa: '#b57f2e',
    bbMid: '#6873b8',
    rsi80: 'rgba(196, 88, 88, 0.52)',
    rsi70: 'rgba(181, 127, 46, 0.45)',
    rsi30: 'rgba(47, 140, 104, 0.52)',
    zeroLine: 'rgba(34, 50, 74, 0.26)',
    macdHistUp: 'rgba(47, 140, 104, 0.4)',
    macdHistDown: 'rgba(196, 88, 88, 0.4)',
    macdLine: '#3871a3',
    macdSignal: '#b57f2e',
  },
} as const;

function toChartTime(t: number | string): Time {
  if (typeof t === 'number') {
    return t as UTCTimestamp;
  }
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
    const key = timeSortKey(bar.time);
    byKey.set(key, bar);
  }
  return Array.from(byKey.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, bar]) => bar);
}

const MOBILE_CHART_BREAKPOINT_PX = 768;
const MOBILE_DEFAULT_VISIBLE_BARS = 42;

function applyDefaultTimeRange(chart: IChartApi, hostWidth: number, totalBars: number): void {
  if (totalBars === 0) return;
  if (hostWidth <= MOBILE_CHART_BREAKPOINT_PX) {
    chart.timeScale().setVisibleLogicalRange({
      from: totalBars > MOBILE_DEFAULT_VISIBLE_BARS ? totalBars - MOBILE_DEFAULT_VISIBLE_BARS - 0.5 : -0.5,
      to: totalBars + 10.5,
    });
  } else {
    chart.timeScale().fitContent();
  }
}

export function TradingViewChart({
  ref,
  symbol,
  timeframe,
  candles,
  indicators,
  theme,
  loading = false,
  overlayActions,
}: TradingViewChartProps) {
  const stageRef = useRef<HTMLElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const palette = CHART_PALETTE[theme];

  const sortedCandles = useMemo(() => sortAndDedupeCandles(candles), [candles]);
  const candleCountRef = useRef(sortedCandles.length);

  useEffect(() => {
    candleCountRef.current = sortedCandles.length;
  }, [sortedCandles.length]);

  const latestClose =
    sortedCandles.length > 0 ? sortedCandles[sortedCandles.length - 1].close : null;

  const lowerPaneCount = useMemo(() => {
    let count = 0;
    if (indicators.some((ind) => ind.pane === 'rsi')) count += 1;
    if (indicators.some((ind) => ind.pane === 'macd')) count += 1;
    return count;
  }, [indicators]);

  const candleMap = useMemo(() => {
    const map = new Map<string, CandleBar>();
    for (const bar of sortedCandles) {
      map.set(String(bar.time), bar);
    }
    return map;
  }, [sortedCandles]);

  useImperativeHandle(
    ref,
    () => ({
      zoomOut() {
        const chart = chartRef.current;
        if (!chart) return;

        const timeScale = chart.timeScale();
        const logical = timeScale.getVisibleLogicalRange();
        if (logical) {
          const span = Math.max(logical.to - logical.from, 6);
          const center = (logical.from + logical.to) / 2;
          const maxSpan = Math.max(candleCountRef.current * 4, 480);
          const nextSpan = Math.min(span * 1.32, maxSpan);
          timeScale.setVisibleLogicalRange({
            from: center - nextSpan / 2,
            to: center + nextSpan / 2,
          });
        }

        const priceScale = chart.priceScale('right', 0);
        const priceRange = priceScale.getVisibleRange();
        if (priceRange && priceRange.to > priceRange.from) {
          const mid = (priceRange.from + priceRange.to) / 2;
          const nextHalf = ((priceRange.to - priceRange.from) / 2) * 1.22;
          priceScale.setAutoScale(false);
          priceScale.setVisibleRange({
            from: mid - nextHalf,
            to: mid + nextHalf,
          });
        }
      },

      zoomIn() {
        const chart = chartRef.current;
        if (!chart) return;

        const timeScale = chart.timeScale();
        const logical = timeScale.getVisibleLogicalRange();
        if (logical) {
          const span = Math.max(logical.to - logical.from, 6);
          const center = (logical.from + logical.to) / 2;
          const nextSpan = Math.max(span * 0.74, 8);
          timeScale.setVisibleLogicalRange({
            from: center - nextSpan / 2,
            to: center + nextSpan / 2,
          });
        }

        const priceScale = chart.priceScale('right', 0);
        const priceRange = priceScale.getVisibleRange();
        if (priceRange && priceRange.to > priceRange.from) {
          const mid = (priceRange.from + priceRange.to) / 2;
          const nextHalf = Math.max(((priceRange.to - priceRange.from) / 2) * 0.82, 1e-4);
          priceScale.setAutoScale(false);
          priceScale.setVisibleRange({
            from: mid - nextHalf,
            to: mid + nextHalf,
          });
        }
      },

      resetView() {
        const chart = chartRef.current;
        if (!chart) return;
        const paneCount = chart.panes().length;
        for (let i = 0; i < paneCount; i += 1) {
          chart.priceScale('right', i).setAutoScale(true);
        }
        const hostWidth = containerRef.current?.clientWidth ?? 900;
        applyDefaultTimeRange(chart, hostWidth, candleCountRef.current);
      },
    }),
    [],
  );

  useEffect(() => {
    const host = containerRef.current;
    if (!host) return;

    const wasInitiallyHidden = Math.floor(host.clientWidth) === 0;
    const initialWidth =
      Math.floor(host.clientWidth) ||
      (typeof window !== 'undefined' && window.innerWidth <= MOBILE_CHART_BREAKPOINT_PX
        ? Math.floor(window.innerWidth)
        : 900);
    const initialHeight = Math.floor(host.clientHeight) || (lowerPaneCount === 0 ? 440 : 480);

    const chart = createChart(host, {
      width: initialWidth,
      height: initialHeight,
      layout: {
        background: { type: ColorType.Solid, color: palette.bg },
        textColor: palette.text,
        fontFamily: "'JetBrains Mono', ui-monospace, monospace",
        fontSize: 13,
        panes: {
          separatorColor: palette.separator,
          separatorHoverColor: palette.separatorHover,
          enableResize: true,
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
        borderColor: palette.border,
        autoScale: true,
        scaleMargins: {
          top: 0.09,
          bottom: indicators.some((i) => i.pane === 'volume') ? 0.24 : 0.09,
        },
      },
      timeScale: {
        borderColor: palette.border,
        timeVisible: timeframe === '1H',
        secondsVisible: false,
        rightOffset: initialWidth <= MOBILE_CHART_BREAKPOINT_PX ? 11 : 12,
        barSpacing: timeframe === '1W' ? 10 : 8,
        minBarSpacing: 0.5,
        fixLeftEdge: false,
        fixRightEdge: false,
        shiftVisibleRangeOnNewBar: false,
      },
      handleScroll: {
        mouseWheel: true,
        pressedMouseMove: true,
        horzTouchDrag: true,
        vertTouchDrag: true,
      },
      handleScale: {
        mouseWheel: true,
        pinch: true,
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

    // 1. Main Candlestick Series on Pane 0
    const candleSeries = chart.addSeries(
      CandlestickSeries,
      {
        upColor: palette.bull,
        downColor: palette.bear,
        borderUpColor: palette.bull,
        borderDownColor: palette.bear,
        wickUpColor: palette.bull,
        wickDownColor: palette.bear,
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

    let disposed = false;
    let scaleMeasureRaf: number | null = null;
    const syncRightScaleWidth = () => {
      if (disposed || sortedCandles.length === 0) return;
      const stage = stageRef.current;
      if (!stage) return;
      const scaleWidth = Math.ceil(chart.priceScale('right', 0).width());
      if (Number.isFinite(scaleWidth) && scaleWidth > 0) {
        stage.style.setProperty('--chart-right-scale-width', `${scaleWidth}px`);
      }
    };
    const scheduleRightScaleSync = () => {
      if (disposed) return;
      if (scaleMeasureRaf !== null) {
        cancelAnimationFrame(scaleMeasureRaf);
      }
      scaleMeasureRaf = requestAnimationFrame(() => {
        scaleMeasureRaf = null;
        syncRightScaleWidth();
      });
    };
    syncRightScaleWidth();

    // 2. Main Overlay Indicators (SMA, EMA, Bollinger Bands) on Pane 0
    const mainOverlays = indicators.filter((ind) => ind.pane === 'main');
    for (const ind of mainOverlays) {
      const baseColor = ind.color ?? '#cf9545';
      if (ind.type === 'bb') {
        const lineEntries: Array<{ key: string; color: string; style: LineStyle; width: 1 | 2 }> = [
          { key: 'upper', color: baseColor, style: LineStyle.Dashed, width: 1 },
          { key: 'middle', color: palette.bbMid, style: LineStyle.Dotted, width: 1 },
          { key: 'lower', color: baseColor, style: LineStyle.Dashed, width: 1 },
        ];
        for (const entry of lineEntries) {
          const pts = ind.lines[entry.key];
          if (!pts || pts.length === 0) continue;
          const lineSeries = chart.addSeries(
            LineSeries,
            {
              color: entry.color,
              lineWidth: entry.width,
              lineStyle: entry.style,
              priceLineVisible: false,
              lastValueVisible: false,
              crosshairMarkerVisible: false,
            },
            0,
          );
          const data: LineData<Time>[] = pts
            .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
            .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
            .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
          if (data.length > 0) lineSeries.setData(data);
        }
      } else {
        for (const [, pts] of Object.entries(ind.lines)) {
          if (!pts || pts.length === 0) continue;
          const lineSeries = chart.addSeries(
            LineSeries,
            {
              color: baseColor,
              lineWidth: 2,
              priceLineVisible: false,
              lastValueVisible: false,
              crosshairMarkerVisible: true,
            },
            0,
          );
          const data: LineData<Time>[] = pts
            .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
            .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
            .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
          if (data.length > 0) lineSeries.setData(data);
        }
      }
    }

    // 3. Volume Overlay on Pane 0 (bottom 20% dedicated scale with muted colors)
    const volumeInd = indicators.find((ind) => ind.pane === 'volume');
    if (volumeInd) {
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

      const histSource =
        volumeInd.histogram.length > 0
          ? volumeInd.histogram
          : sortedCandles.map((c) => ({ time: c.time, value: c.volume }));

      const histData: HistogramData<Time>[] = histSource
        .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
        .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
        .map((p) => {
          const matchedBar = candleMap.get(String(p.time));
          const isUpBar = matchedBar ? matchedBar.close >= matchedBar.open : true;
          return {
            time: toChartTime(p.time),
            value: p.value as number,
            color: isUpBar ? palette.volUp : palette.volDown,
          };
        });
      if (histData.length > 0) volHist.setData(histData);

      const volMaKey = Object.keys(volumeInd.lines)[0];
      if (volMaKey && volumeInd.lines[volMaKey]?.length) {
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
        const volMaData: LineData<Time>[] = volumeInd.lines[volMaKey]
          .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
          .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
          .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
        if (volMaData.length > 0) volMaSeries.setData(volMaData);
      }
    }

    // 4. Lower Synced Panes (RSI & MACD via native Lightweight Charts v5 panes)
    let nextPane = 1;
    const rsiIndicators = indicators.filter((ind) => ind.pane === 'rsi');
    if (rsiIndicators.length > 0) {
      const rsiPaneIndex = nextPane;
      nextPane += 1;
      let guideAdded = false;

      for (const rsiInd of rsiIndicators) {
        const primaryKey = Object.keys(rsiInd.lines)[0];
        if (!primaryKey) continue;
        const rsiSeries = chart.addSeries(
          LineSeries,
          {
            color: rsiInd.color ?? '#cf9545',
            lineWidth: 2,
            priceLineVisible: false,
            lastValueVisible: false,
          },
          rsiPaneIndex,
        );
        const data: LineData<Time>[] = rsiInd.lines[primaryKey]
          .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
          .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
          .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
        if (data.length > 0) rsiSeries.setData(data);

        if (!guideAdded) {
          guideAdded = true;
          rsiSeries.createPriceLine({
            price: 80,
            color: palette.rsi80,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: false,
            title: '',
          });
          rsiSeries.createPriceLine({
            price: 70,
            color: palette.rsi70,
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: false,
            title: '',
          });
          rsiSeries.createPriceLine({
            price: 30,
            color: palette.rsi30,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: false,
            title: '',
          });
        }
      }
    }

    const macdIndicators = indicators.filter((ind) => ind.pane === 'macd');
    if (macdIndicators.length > 0) {
      const macdPaneIndex = nextPane;
      nextPane += 1;
      for (const macdInd of macdIndicators) {
        if (macdInd.histogram.length > 0) {
          const histSeries = chart.addSeries(
            HistogramSeries,
            {
              priceLineVisible: false,
              lastValueVisible: false,
            },
            macdPaneIndex,
          );
          const histData: HistogramData<Time>[] = macdInd.histogram
            .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
            .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
            .map((p) => ({
              time: toChartTime(p.time),
              value: p.value as number,
              color: (p.value as number) >= 0 ? palette.macdHistUp : palette.macdHistDown,
            }));
          if (histData.length > 0) histSeries.setData(histData);
        }

        const macdLinePts = macdInd.lines.macd ?? macdInd.lines.line ?? [];
        if (macdLinePts.length > 0) {
          const macdLine = chart.addSeries(
            LineSeries,
            {
              color: macdInd.color ?? palette.macdLine,
              lineWidth: 2,
              priceLineVisible: false,
              lastValueVisible: false,
            },
            macdPaneIndex,
          );
          const data: LineData<Time>[] = macdLinePts
            .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
            .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
            .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
          if (data.length > 0) macdLine.setData(data);
          macdLine.createPriceLine({
            price: 0,
            color: palette.zeroLine,
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: false,
            title: '',
          });
        }

        const signalPts = macdInd.lines.signal ?? [];
        if (signalPts.length > 0) {
          const signalLine = chart.addSeries(
            LineSeries,
            {
              color: palette.macdSignal,
              lineWidth: 1,
              priceLineVisible: false,
              lastValueVisible: false,
            },
            macdPaneIndex,
          );
          const data: LineData<Time>[] = signalPts
            .filter((p) => p.value !== null && p.value !== undefined && Number.isFinite(p.value))
            .sort((a, b) => timeSortKey(a.time) - timeSortKey(b.time))
            .map((p) => ({ time: toChartTime(p.time), value: p.value as number }));
          if (data.length > 0) signalLine.setData(data);
        }
      }
    }

    const panes = chart.panes();
    if (panes.length === 2) {
      panes[0].setStretchFactor(0.74);
      panes[1].setStretchFactor(0.26);
    } else if (panes.length >= 3) {
      panes[0].setStretchFactor(0.6);
      for (let i = 1; i < panes.length; i += 1) {
        panes[i].setStretchFactor(0.4 / (panes.length - 1));
      }
    }

    host.dataset.barCount = String(sortedCandles.length);
    applyDefaultTimeRange(chart, initialWidth, sortedCandles.length);

    const updateRangeAttrs = () => {
      const range = chart.timeScale().getVisibleLogicalRange();
      if (range) {
        host.dataset.rangeFrom = range.from.toFixed(2);
        host.dataset.rangeTo = range.to.toFixed(2);
      }
      syncRightScaleWidth();
    };
    updateRangeAttrs();
    scheduleRightScaleSync();
    if (typeof document !== 'undefined' && document.fonts?.ready) {
      void document.fonts.ready.then(() => {
        if (!disposed) scheduleRightScaleSync();
      });
    }
    chart.timeScale().subscribeVisibleLogicalRangeChange(updateRangeAttrs);

    // 5. True 2D vertical drag on main candlestick canvas (Pane 0) alongside native horizontal drag
    interface VerticalDragState {
      pointerId: number;
      startY: number;
      startFrom: number;
      startTo: number;
      pricePerPixel: number;
      moved: boolean;
    }

    let dragState: VerticalDragState | null = null;

    const getPane0Bounds = (): { width: number; height: number } => {
      const hostRect = host.getBoundingClientRect();
      const rightScaleW = chart.priceScale('right', 0).width();
      const activePanes = chart.panes();
      const pane0Height = activePanes[0]?.getHeight() ?? Math.max(hostRect.height - 28, 1);
      const separatorPad = activePanes.length > 1 ? 6 : 0;
      return {
        width: Math.max(hostRect.width - rightScaleW, 0),
        height: Math.max(pane0Height - separatorPad, 0),
      };
    };

    const onWindowPointerMove = (e: PointerEvent) => {
      if (!dragState || e.pointerId !== dragState.pointerId) return;
      const dy = e.clientY - dragState.startY;
      if (!dragState.moved && Math.abs(dy) < 2) return;
      dragState.moved = true;

      // Dragging DOWN (dy > 0) increases visible price range so candlesticks move DOWN 1:1
      const deltaPrice = dy * dragState.pricePerPixel;
      const nextFrom = dragState.startFrom + deltaPrice;
      const nextTo = dragState.startTo + deltaPrice;
      if (Number.isFinite(nextFrom) && Number.isFinite(nextTo) && nextTo > nextFrom) {
        const priceScale = chart.priceScale('right', 0);
        priceScale.setAutoScale(false);
        priceScale.setVisibleRange({ from: nextFrom, to: nextTo });
      }
    };

    const endDrag = (e?: PointerEvent) => {
      if (!dragState) return;
      if (e && e.pointerId !== dragState.pointerId) return;
      dragState = null;
      host.classList.remove('is-dragging');
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', endDrag);
      window.removeEventListener('pointercancel', endDrag);
    };

    const onHostPointerDown = (e: PointerEvent) => {
      if (!e.isPrimary) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;

      const hostRect = host.getBoundingClientRect();
      const localX = e.clientX - hostRect.left;
      const localY = e.clientY - hostRect.top;
      const bounds = getPane0Bounds();

      // Restrict vertical pan strictly to main candlestick canvas (exclude right price scale & lower panes)
      if (localX < 0 || localX >= bounds.width || localY < 0 || localY >= bounds.height) {
        return;
      }

      const priceScale = chart.priceScale('right', 0);
      const visibleRange = priceScale.getVisibleRange();
      if (!visibleRange || visibleRange.to <= visibleRange.from) return;

      const paneHeight = chart.panes()[0]?.getHeight() ?? bounds.height;
      const topPrice = candleSeries.coordinateToPrice(0);
      const bottomPrice = candleSeries.coordinateToPrice(paneHeight);
      const pricePerPixel =
        topPrice !== null &&
        bottomPrice !== null &&
        Number.isFinite(topPrice - bottomPrice) &&
        topPrice > bottomPrice &&
        paneHeight > 0
          ? (topPrice - bottomPrice) / paneHeight
          : (visibleRange.to - visibleRange.from) / Math.max(paneHeight, 1);

      dragState = {
        pointerId: e.pointerId,
        startY: e.clientY,
        startFrom: visibleRange.from,
        startTo: visibleRange.to,
        pricePerPixel,
        moved: false,
      };
      host.classList.add('is-dragging');
      window.addEventListener('pointermove', onWindowPointerMove);
      window.addEventListener('pointerup', endDrag);
      window.addEventListener('pointercancel', endDrag);
    };

    const onHostDoubleClick = (e: MouseEvent) => {
      const hostRect = host.getBoundingClientRect();
      const localX = e.clientX - hostRect.left;
      const localY = e.clientY - hostRect.top;
      const bounds = getPane0Bounds();
      if (localX < 0 || localX >= bounds.width || localY < 0 || localY >= bounds.height) {
        return;
      }
      const activePanes = chart.panes();
      for (let i = 0; i < activePanes.length; i += 1) {
        chart.priceScale('right', i).setAutoScale(true);
      }
      applyDefaultTimeRange(chart, host.clientWidth, sortedCandles.length);
    };

    host.addEventListener('pointerdown', onHostPointerDown);
    host.addEventListener('dblclick', onHostDoubleClick);

    let needsInitialVisibleFrame = wasInitiallyHidden;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const nextWidth = Math.floor(entry.contentRect.width);
      const nextHeight = Math.floor(entry.contentRect.height);
      if (nextWidth > 0 && nextHeight > 0) {
        chart.applyOptions({
          width: nextWidth,
          height: nextHeight,
          timeScale: {
            rightOffset: nextWidth <= MOBILE_CHART_BREAKPOINT_PX ? 11 : 12,
          },
        });
        if (needsInitialVisibleFrame) {
          needsInitialVisibleFrame = false;
          applyDefaultTimeRange(chart, nextWidth, candleCountRef.current);
          updateRangeAttrs();
        }
        syncRightScaleWidth();
        scheduleRightScaleSync();
      }
    });
    observer.observe(host);

    return () => {
      disposed = true;
      if (scaleMeasureRaf !== null) {
        cancelAnimationFrame(scaleMeasureRaf);
        scaleMeasureRaf = null;
      }
      endDrag();
      host.removeEventListener('pointerdown', onHostPointerDown);
      host.removeEventListener('dblclick', onHostDoubleClick);
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(updateRangeAttrs);
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [sortedCandles, indicators, timeframe, lowerPaneCount, candleMap, palette]);

  return (
    <figure ref={stageRef} className="chart-stage">
      <figcaption className="visually-hidden">
        Interactive TradingView candlestick chart for {symbol} on the {timeframe} timeframe.
        {latestClose !== null ? ` Latest close ${formatPrice(latestClose)}.` : ''}
      </figcaption>

      <div
        ref={containerRef}
        className="tv-chart-host"
        data-lower-panes={lowerPaneCount}
      />

      {overlayActions}

      {loading && (
        <div className="chart-loading-overlay" role="progressbar" aria-label="Loading chart data">
          <span>Loading {symbol} ({timeframe}) candles...</span>
        </div>
      )}
    </figure>
  );
}
