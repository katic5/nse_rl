import { useMemo } from 'react';
import type { CandleBar, MiniIndicatorSeries } from '../types/api';
import type { ResolvedTheme } from '../lib/theme';

interface MiniCandleChartProps {
  symbol: string;
  candles: CandleBar[];
  indicators?: MiniIndicatorSeries[];
  theme?: ResolvedTheme;
  height?: number;
}

const MINI_PALETTE = {
  dark: {
    bull: '#4ea885',
    bear: '#d16d6d',
    volUp: 'rgba(78, 168, 133, 0.36)',
    volDown: 'rgba(209, 109, 109, 0.36)',
    refLine: 'rgba(189, 204, 226, 0.18)',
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
    refLine: 'rgba(34, 50, 74, 0.16)',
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
}: MiniCandleChartProps) {
  const palette = MINI_PALETTE[theme];
  const width = 320;
  const padX = 6;
  const padTop = 7;

  const hasRsi = indicators.some((ind) => ind.pane === 'rsi' && ind.values.length > 0);
  const hasMacd = indicators.some(
    (ind) =>
      ind.pane === 'macd' &&
      (ind.values.length > 0 || (ind.extra_lines.histogram?.length ?? 0) > 0),
  );
  const hasVolume = indicators.some((ind) => ind.pane === 'volume');
  const rsiStripHeight = hasRsi ? 20 : 0;
  const macdStripHeight = !hasRsi && hasMacd ? 20 : 0;
  const volStripHeight = hasVolume ? 14 : 0;
  const padBottom = 6 + rsiStripHeight + macdStripHeight + volStripHeight;

  const mainPlotHeight = Math.max(40, height - padTop - padBottom);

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
    const paddedMin = minVal - span * 0.05;
    const paddedMax = maxVal + span * 0.05;
    const paddedSpan = paddedMax - paddedMin;

    const n = candles.length;
    const plotW = width - padX * 2;
    const step = plotW / Math.max(1, n);
    const bodyW = Math.max(1.8, Math.min(6.5, step * 0.64));

    const xAt = (idx: number) => padX + idx * step + step / 2;
    const yAt = (val: number) => padTop + ((paddedMax - val) / paddedSpan) * mainPlotHeight;

    const candleShapes = candles.map((bar, idx) => {
      const x = xAt(idx);
      const isUp = bar.close >= bar.open;
      const topY = yAt(Math.max(bar.open, bar.close));
      const botY = yAt(Math.min(bar.open, bar.close));
      const bodyH = Math.max(1.2, botY - topY);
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
        const h = Math.max(1, ((c.volume || 0) / maxVol) * (volStripHeight - 3));
        return {
          idx: c.idx,
          x: c.bodyX,
          y: volTop + (volStripHeight - 3) - h,
          w: c.bodyW,
          h,
          color: c.isUp ? palette.volUp : palette.volDown,
        };
      });
    }

    let rsiPath = '';
    let rsiColor: string = palette.defaultOverlay;
    let rsiLatest: number | null = null;
    const rsiTop = padTop + mainPlotHeight + volStripHeight + 4;
    if (hasRsi) {
      const rsiInd = indicators.find((ind) => ind.pane === 'rsi');
      if (rsiInd) {
        rsiColor = rsiInd.color ?? palette.defaultOverlay;
        rsiLatest = rsiInd.latest_value ?? null;
        const rsiY = (val: number) =>
          rsiTop + ((100 - Math.max(0, Math.min(100, val))) / 100) * (rsiStripHeight - 4);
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
            macdTop + ((maxAbs - val) / (2 * maxAbs)) * (macdStripHeight - 4);
          macdLinePath = buildPolylinePath(macdInd.values, xAt, macdY);
          if (macdInd.extra_lines.signal) {
            macdSignalPath = buildPolylinePath(macdInd.extra_lines.signal, xAt, macdY);
          }
        }
      }
    }

    const lastCloseY = yAt(candles[candles.length - 1].close);
    return {
      candleShapes,
      overlayPaths,
      volBars,
      rsiPath,
      rsiColor,
      rsiLatest,
      rsiTop,
      macdLinePath,
      macdSignalPath,
      macdTop,
      lastCloseY,
    };
  }, [
    candles,
    indicators,
    palette,
    width,
    padX,
    padTop,
    mainPlotHeight,
    hasVolume,
    volStripHeight,
    hasRsi,
    rsiStripHeight,
    hasMacd,
    macdStripHeight,
  ]);

  if (!computed) {
    return (
      <div
        style={{
          blockSize: `${height}px`,
          display: 'grid',
          placeItems: 'center',
          color: 'var(--text-muted)',
          fontSize: 'var(--text-sm)',
        }}
      >
        No candle preview
      </div>
    );
  }

  return (
    <svg
      role="img"
      aria-label={`${symbol} mini candlestick chart preview`}
      viewBox={`0 0 ${width} ${height}`}
      width="100%"
      height={height}
      preserveAspectRatio="none"
      style={{ display: 'block' }}
    >
      <line
        x1={padX}
        x2={width - padX}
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
            strokeWidth="1"
          />
          <rect
            x={c.bodyX}
            y={c.bodyY}
            width={c.bodyW}
            height={c.bodyH}
            fill={c.color}
            rx="0.6"
          />
        </g>
      ))}

      {computed.overlayPaths.map((line) => (
        <path
          key={line.id}
          d={line.d}
          fill="none"
          stroke={line.color}
          strokeWidth="1.35"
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
            x1={padX}
            x2={width - padX}
            y1={computed.rsiTop}
            y2={computed.rsiTop}
            stroke={palette.divider}
            strokeWidth="1"
          />
          <path
            d={computed.rsiPath}
            fill="none"
            stroke={computed.rsiColor}
            strokeWidth="1.25"
            strokeLinejoin="round"
          />
        </g>
      )}

      {computed.macdLinePath && (
        <g>
          <line
            x1={padX}
            x2={width - padX}
            y1={computed.macdTop}
            y2={computed.macdTop}
            stroke={palette.divider}
            strokeWidth="1"
          />
          <path
            d={computed.macdLinePath}
            fill="none"
            stroke={palette.macdLine}
            strokeWidth="1.2"
            strokeLinejoin="round"
          />
          {computed.macdSignalPath && (
            <path
              d={computed.macdSignalPath}
              fill="none"
              stroke={palette.macdSignal}
              strokeWidth="1.05"
              strokeLinejoin="round"
            />
          )}
        </g>
      )}
    </svg>
  );
}
