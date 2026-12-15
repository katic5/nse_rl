import { useEffect, useMemo, useRef, useState } from 'react';
import type { CandleBar, MiniIndicatorSeries } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';
import { formatPrice } from '../lib/format';

interface MiniCandleChartProps {
  symbol: string;
  candles: CandleBar[];
  indicators?: MiniIndicatorSeries[];
  theme?: ResolvedTheme;
  height?: number;
  fillContainer?: boolean;
  showPriceGuides?: boolean;
}

const MINI_PALETTE = {
  dark: {
    bull: '#4ea885',
    bear: '#d16d6d',
    volUp: 'rgba(78, 168, 133, 0.36)',
    volDown: 'rgba(209, 109, 109, 0.36)',
    refLine: 'rgba(189, 204, 226, 0.22)',
    gridLine: 'rgba(189, 204, 226, 0.08)',
    labelText: '#8e9eb4',
    divider: 'rgba(189, 204, 226, 0.14)',
    bbMid: '#9aa4d8',
    macdLine: '#75a9d6',
    macdSignal: '#d4a660',
    defaultOverlay: '#cf9545',
  },
  light: {
    bull: '#2f8c68',
    bear: '#c45858',
    volUp: 'rgba(47, 140, 104, 0.28)',
    volDown: 'rgba(196, 88, 88, 0.28)',
    refLine: 'rgba(34, 50, 74, 0.18)',
    gridLine: 'rgba(34, 50, 74, 0.07)',
    labelText: '#627389',
    divider: 'rgba(34, 50, 74, 0.12)',
    bbMid: '#6873b8',
    macdLine: '#3871a3',
    macdSignal: '#b57f2e',
    defaultOverlay: '#b57f2e',
  },
} as const;

function buildPolylinePath(
  values: Array<number | null>,
  xAt: (idx: number) => number,
  yAt: (val: number) => number,
): string {
  const segments: string[] = [];
  let inSegment = false;
  for (let i = 0; i < values.length; i += 1) {
    const val = values[i];
    if (val === null || val === undefined || !Number.isFinite(val)) {
      inSegment = false;
      continue;
    }
    const x = xAt(i).toFixed(1);
    const y = yAt(val).toFixed(1);
    segments.push(`${inSegment ? 'L' : 'M'}${x},${y}`);
    inSegment = true;
  }
  return segments.join(' ');
}

export function MiniCandleChart({
  symbol,
  candles,
  indicators = [],
  theme = 'dark',
  height = 96,
  fillContainer = false,
  showPriceGuides = false,
}: MiniCandleChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [measured, setMeasured] = useState<{ w: number; h: number }>({
    w: showPriceGuides ? 360 : 320,
    h: height,
  });

  useEffect(() => {
    if (!fillContainer && !showPriceGuides) return;
    const el = hostRef.current;
    if (!el) return;

    const update = () => {
      const nextW = Math.floor(el.clientWidth);
      const nextH = fillContainer ? Math.floor(el.clientHeight) : height;
      if (nextW > 40 && nextH > 40) {
        setMeasured((prev) =>
          prev.w === nextW && prev.h === nextH ? prev : { w: nextW, h: nextH },
        );
      }
    };

    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, [fillContainer, showPriceGuides, height]);

  const palette = MINI_PALETTE[theme];
  const width = fillContainer || showPriceGuides ? measured.w : 320;
  const svgHeight = fillContainer ? measured.h : height;
  const padLeft = showPriceGuides ? 10 : 6;
  const padRight = showPriceGuides ? 58 : 6;
  const padTop = showPriceGuides ? 14 : 7;

  const hasRsi = indicators.some((ind) => ind.pane === 'rsi' && ind.values.length > 0);
  const hasMacd = indicators.some(
    (ind) =>
      ind.pane === 'macd' &&
      (ind.values.length > 0 || (ind.extra_lines.histogram?.length ?? 0) > 0),
  );
  const hasVolume = indicators.some((ind) => ind.pane === 'volume');
  const rsiStripHeight = hasRsi ? (showPriceGuides ? 32 : 20) : 0;
  const macdStripHeight = !hasRsi && hasMacd ? (showPriceGuides ? 32 : 20) : 0;
  const volStripHeight = hasVolume ? (showPriceGuides ? 24 : 14) : 0;
  const padBottom = (showPriceGuides ? 12 : 6) + rsiStripHeight + macdStripHeight + volStripHeight;

  const mainPlotHeight = Math.max(44, svgHeight - padTop - padBottom);

  const computed = useMemo(() => {
    if (candles.length === 0) return null;

    const mainOverlays = indicators.filter((ind) => ind.pane === 'main');
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (const c of candles) {
      if (c.low < minVal) minVal = c.low;
      if (c.high > maxVal) maxVal = c.high;
    }

    for (const ind of mainOverlays) {
      for (const v of ind.values) {
        if (v !== null && Number.isFinite(v)) {
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
        }
      }
      for (const arr of Object.values(ind.extra_lines)) {
        for (const v of arr) {
          if (v !== null && Number.isFinite(v)) {
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
          }
        }
      }
    }

    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return null;
    const span = maxVal - minVal || Math.max(1, maxVal * 0.02);
    const paddedMin = minVal - span * 0.06;
    const paddedMax = maxVal + span * 0.06;
    const paddedSpan = paddedMax - paddedMin;

    const n = candles.length;
    const plotW = Math.max(40, width - padLeft - padRight);
    const step = plotW / Math.max(1, n);
    const bodyW = Math.max(2, Math.min(showPriceGuides ? 9 : 6.5, step * 0.64));

    const xAt = (idx: number) => padLeft + idx * step + step / 2;
    const yAt = (val: number) => padTop + ((paddedMax - val) / paddedSpan) * mainPlotHeight;

    const candleShapes = candles.map((bar, idx) => {
      const x = xAt(idx);
      const isUp = bar.close >= bar.open;
      const topY = yAt(Math.max(bar.open, bar.close));
      const botY = yAt(Math.min(bar.open, bar.close));
      const bodyH = Math.max(1.4, botY - topY);
      return {
        idx,
        x,
        wickTop: yAt(bar.high),
        wickBot: yAt(bar.low),
        bodyX: x - bodyW / 2,
        bodyY: topY,
        bodyW,
        bodyH,
        color: isUp ? palette.bull : palette.bear,
        isUp,
        volume: bar.volume,
      };
    });

    const overlayPaths: Array<{ id: string; d: string; color: string; dashed?: boolean }> = [];
    for (const ind of mainOverlays) {
      const color = ind.color ?? palette.defaultOverlay;
      if (ind.values.length > 0) {
        const d = buildPolylinePath(ind.values, xAt, yAt);
        if (d) overlayPaths.push({ id: `${ind.id}-main`, d, color });
      }
      for (const [key, arr] of Object.entries(ind.extra_lines)) {
        const d = buildPolylinePath(arr, xAt, yAt);
        if (d) {
          overlayPaths.push({
            id: `${ind.id}-${key}`,
            d,
            color: key === 'middle' ? palette.bbMid : color,
            dashed: key === 'upper' || key === 'lower',
          });
        }
      }
    }

    let volBars: Array<{ idx: number; x: number; y: number; w: number; h: number; color: string }> =
      [];
    if (hasVolume) {
      const volTop = padTop + mainPlotHeight + 4;
      const maxVol = Math.max(...candles.map((c) => c.volume || 0), 1);
      volBars = candleShapes.map((c) => {
        const h = Math.max(1, ((c.volume || 0) / maxVol) * (volStripHeight - 4));
        return {
          idx: c.idx,
          x: c.bodyX,
          y: volTop + (volStripHeight - 4) - h,
          w: c.bodyW,
          h,
          color: c.isUp ? palette.volUp : palette.volDown,
        };
      });
    }

    let rsiPath = '';
    let rsiColor: string = palette.defaultOverlay;
    const rsiTop = padTop + mainPlotHeight + volStripHeight + 4;
    if (hasRsi) {
      const rsiInd = indicators.find((ind) => ind.pane === 'rsi');
      if (rsiInd) {
        rsiColor = rsiInd.color ?? palette.defaultOverlay;
        const rsiY = (val: number) =>
          rsiTop + ((100 - Math.max(0, Math.min(100, val))) / 100) * (rsiStripHeight - 5);
        rsiPath = buildPolylinePath(rsiInd.values, xAt, rsiY);
      }
    }

    let macdLinePath = '';
    let macdSignalPath = '';
    const macdTop = padTop + mainPlotHeight + volStripHeight + 4;
    if (!hasRsi && hasMacd) {
      const macdInd = indicators.find((ind) => ind.pane === 'macd');
      if (macdInd) {
        const allVals = [
          ...macdInd.values,
          ...(macdInd.extra_lines.signal ?? []),
        ].filter((v): v is number => v !== null && Number.isFinite(v));
        if (allVals.length > 0) {
          const maxAbs = Math.max(...allVals.map((v) => Math.abs(v)), 0.01);
          const macdY = (val: number) =>
            macdTop + ((maxAbs - val) / (2 * maxAbs)) * (macdStripHeight - 5);
          macdLinePath = buildPolylinePath(macdInd.values, xAt, macdY);
          if (macdInd.extra_lines.signal) {
            macdSignalPath = buildPolylinePath(macdInd.extra_lines.signal, xAt, macdY);
          }
        }
      }
    }

    const lastClose = candles[candles.length - 1].close;
    const lastCloseY = yAt(lastClose);
    const midVal = (maxVal + minVal) / 2;
    const guideLevels = showPriceGuides
      ? [
          { y: yAt(maxVal), label: formatPrice(maxVal) },
          { y: yAt(midVal), label: formatPrice(midVal) },
          { y: yAt(minVal), label: formatPrice(minVal) },
        ]
      : [];

    return {
      candleShapes,
      overlayPaths,
      volBars,
      rsiPath,
      rsiColor,
      rsiTop,
      macdLinePath,
      macdSignalPath,
      macdTop,
      lastCloseY,
      guideLevels,
    };
  }, [
    candles,
    indicators,
    palette,
    width,
    padLeft,
    padRight,
    padTop,
    mainPlotHeight,
    showPriceGuides,
    hasVolume,
    volStripHeight,
    hasRsi,
    rsiStripHeight,
    hasMacd,
    macdStripHeight,
  ]);

  const svgNode = !computed ? (
    <div
      style={{
        blockSize: fillContainer ? '100%' : `${height}px`,
        display: 'grid',
        placeItems: 'center',
        color: 'var(--text-muted)',
        fontSize: 'var(--text-sm)',
      }}
    >
      No candle preview
    </div>
  ) : (
    <svg
      role="img"
      aria-label={`${symbol} candlestick chart preview`}
      viewBox={`0 0 ${width} ${svgHeight}`}
      width="100%"
      height={fillContainer ? '100%' : svgHeight}
      preserveAspectRatio={fillContainer || showPriceGuides ? 'xMidYMid meet' : 'none'}
      style={{ display: 'block' }}
    >
      {computed.guideLevels.map((g, idx) => (
        <g key={`guide-${idx}`}>
          <line
            x1={padLeft}
            x2={width - padRight}
            y1={g.y}
            y2={g.y}
            stroke={palette.gridLine}
            strokeWidth="1"
          />
          <text
            x={width - 4}
            y={g.y + 3.5}
            textAnchor="end"
            fill={palette.labelText}
            fontSize="10.5"
            fontFamily="var(--font-mono)"
          >
            {g.label}
          </text>
        </g>
      ))}

      <line
        x1={padLeft}
        x2={width - padRight}
        y1={computed.lastCloseY}
        y2={computed.lastCloseY}
        stroke={palette.refLine}
        strokeDasharray="3 3"
        strokeWidth="1"
      />

      {computed.candleShapes.map((c) => (
        <g key={c.idx}>
          <line
            x1={c.x}
            x2={c.x}
            y1={c.wickTop}
            y2={c.wickBot}
            stroke={c.color}
            strokeWidth={showPriceGuides ? '1.3' : '1'}
          />
          <rect
            x={c.bodyX}
            y={c.bodyY}
            width={c.bodyW}
            height={c.bodyH}
            fill={c.color}
            rx="0.7"
          />
        </g>
      ))}

      {computed.overlayPaths.map((line) => (
        <path
          key={line.id}
          d={line.d}
          fill="none"
          stroke={line.color}
          strokeWidth={showPriceGuides ? '1.6' : '1.35'}
          strokeDasharray={line.dashed ? '3 2' : undefined}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}

      {computed.volBars.map((bar) => (
        <rect
          key={`vol-${bar.idx}`}
          x={bar.x}
          y={bar.y}
          width={bar.w}
          height={bar.h}
          fill={bar.color}
        />
      ))}

      {computed.rsiPath && (
        <g>
          <line
            x1={padLeft}
            x2={width - padRight}
            y1={computed.rsiTop}
            y2={computed.rsiTop}
            stroke={palette.divider}
            strokeWidth="1"
          />
          <path
            d={computed.rsiPath}
            fill="none"
            stroke={computed.rsiColor}
            strokeWidth={showPriceGuides ? '1.5' : '1.25'}
            strokeLinejoin="round"
          />
        </g>
      )}

      {computed.macdLinePath && (
        <g>
          <line
            x1={padLeft}
            x2={width - padRight}
            y1={computed.macdTop}
            y2={computed.macdTop}
            stroke={palette.divider}
            strokeWidth="1"
          />
          <path
            d={computed.macdLinePath}
            fill="none"
            stroke={palette.macdLine}
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
          {computed.macdSignalPath && (
            <path
              d={computed.macdSignalPath}
              fill="none"
              stroke={palette.macdSignal}
              strokeWidth="1.1"
              strokeLinejoin="round"
            />
          )}
        </g>
      )}
    </svg>
  );

  if (fillContainer || showPriceGuides) {
    return (
      <div
        ref={hostRef}
        style={{
          inlineSize: '100%',
          blockSize: fillContainer ? '100%' : `${height}px`,
          minBlockSize: 0,
        }}
      >
        {svgNode}
      </div>
    );
  }

  return svgNode;
}
