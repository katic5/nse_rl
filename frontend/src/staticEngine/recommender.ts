import type {
  FactorBelief,
  FactorStatus,
  FeedbackSnapshot,
  ForYouItem,
  ForYouMode,
  ForYouResponse,
  IndicatorConfig,
  LearningStage,
  PreferenceCluster,
  RecommendationType,
  TasteProfile,
  Timeframe,
} from '../types/api';
import { normalizeIndicator } from '../lib/indicators';
import {
  EPS,
  FACTOR_KEYS,
  FACTOR_LABELS,
  extractCandleBars,
  l2Normalize,
  type FactorKey,
  type LoadedSymbolData,
  type LoadedTimeframeBundle,
} from './loader';
import { buildMiniIndicators, roundDec } from './indicators';
import { lookupCurrentFeedback } from './storage';
import { isCloudSessionActive, lookupCloudFeedback } from '../firebase/firestoreStore';

const CLUSTER_SPLIT_THRESHOLD = 0.62;
const MAX_CLUSTERS = 6;
const PRIOR_PRECISION = 1.2;
const OBS_NOISE_VAR = 0.4;
const CONTRASTIVE_NOISE_VAR = 0.3;
const MAX_CONTRASTIVE_LIKES_PER_DISLIKE = 3;
const FACTOR_DIM_SCALE = 10.0 / FACTOR_KEYS.length;
const EXPLORE_RATIO = 0.28;

const ACRONYM_RE = /\b(?:52w|ma\d*|ema\d*|rsi|macd|bb|ath)\b/gi;

function lowercasePreservingAcronyms(text: string): string {
  return text.toLowerCase().replace(ACRONYM_RE, (m) => m.toUpperCase());
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function plural(count: number, singular: string, pluralForm?: string): string {
  const noun = count === 1 ? singular : (pluralForm ?? `${singular}s`);
  return `${count} ${noun}`;
}

// ---------------------------------------------------------------------------
// Cold-start 6 Nifty 500 archetypes (matches backend/engine/recommender.py)
// ---------------------------------------------------------------------------

const COLD_START_ARCHETYPES: Array<{
  id: string;
  label: string;
  weights: Partial<Record<FactorKey, number>>;
}> = [
  {
    id: 'arch_breakout',
    label: 'Fresh Breakout',
    weights: {
      breakout_strength: 0.42,
      candle_bullish_thrust: 0.28,
      volume_surge: 0.18,
      near_52w_high: 0.12,
    },
  },
  {
    id: 'arch_tight_base',
    label: 'Near 52W High Tight Base',
    weights: {
      tight_base_before: 0.4,
      near_52w_high: 0.4,
      breakout_strength: -0.35,
      ma_support_alignment: 0.2,
    },
  },
  {
    id: 'arch_vol_surge',
    label: 'Volume Surge Momentum',
    weights: {
      volume_surge: 0.45,
      trend_momentum: 0.3,
      candle_bullish_thrust: 0.25,
    },
  },
  {
    id: 'arch_ma_pullback',
    label: 'MA Support Pullback',
    weights: {
      pullback_setup: 0.45,
      ma_support_alignment: 0.35,
      trend_momentum: 0.2,
    },
  },
  {
    id: 'arch_trend_leader',
    label: '52W High Trend Leader',
    weights: {
      trend_momentum: 0.42,
      near_52w_high: 0.38,
      ma_support_alignment: 0.2,
    },
  },
  {
    id: 'arch_oversold',
    label: 'Oversold Reversal Setup',
    weights: {
      oversold_reversal: 0.65,
      rsi_extremity: 0.2,
      candle_bullish_thrust: 0.15,
    },
  },
];

// ---------------------------------------------------------------------------
// Linear algebra: Gauss-Jordan 10x10 matrix inversion for Bayesian Ridge
// ---------------------------------------------------------------------------

function invertMatrix(matrix: number[][]): number[][] {
  const n = matrix.length;
  const aug: number[][] = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(2 * n).fill(0);
    for (let j = 0; j < n; j += 1) row[j] = matrix[i][j];
    row[n + i] = 1.0;
    return row;
  });

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      const v = Math.abs(aug[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col][col];
    const safePivot = Math.abs(pivot) > 1e-12 ? pivot : 1e-12;
    for (let j = 0; j < 2 * n; j += 1) aug[col][j] /= safePivot;

    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j += 1) {
        aug[r][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

// ---------------------------------------------------------------------------
// Parsed Snapshot, Bayesian Factor Model & Multi-modal Online Clustering
// ---------------------------------------------------------------------------

interface ParsedSnapshot {
  id: string;
  symbol: string;
  timeframe: string;
  windowEnd: string;
  action: 'like' | 'dislike';
  factorVec: Float64Array;
  presentMask: boolean[];
  structVec: Float64Array | null;
}

interface ClusterState {
  id: string;
  label: string;
  size: number;
  factorCentroid: Float64Array;
  structCentroid: Float64Array | null;
  topFactors: FactorKey[];
  exampleSymbols: string[];
}

interface ProbeSpec {
  keepFactors: FactorKey[];
  dropFactors: FactorKey[];
  hypothesis: string;
  tagLabel: string;
}

function parseSnapshots(snapshots: FeedbackSnapshot[]): ParsedSnapshot[] {
  const out: ParsedSnapshot[] = [];
  for (const snap of snapshots) {
    if (snap.action !== 'like' && snap.action !== 'dislike') continue;
    const fDict = snap.factor_scores ?? {};
    const fVec = new Float64Array(FACTOR_KEYS.length);
    const presentMask = new Array<boolean>(FACTOR_KEYS.length);
    for (let i = 0; i < FACTOR_KEYS.length; i += 1) {
      const k = FACTOR_KEYS[i];
      const raw = fDict[k];
      const isPresent =
        Object.prototype.hasOwnProperty.call(fDict, k) &&
        raw !== null &&
        raw !== undefined &&
        Number.isFinite(raw);
      presentMask[i] = isPresent;
      fVec[i] = isPresent ? clamp(raw, 0.0, 1.0) : 0.5;
    }

    let sVec: Float64Array | null = null;
    if (snap.feature_vector && snap.feature_vector.length > 0) {
      const allFinite = snap.feature_vector.every((v) => Number.isFinite(v));
      if (allFinite) {
        const unit = l2Normalize(snap.feature_vector);
        let sumSq = 0;
        for (let i = 0; i < unit.length; i += 1) sumSq += unit[i] * unit[i];
        if (sumSq > 0.5) sVec = unit;
      }
    }

    out.push({
      id: snap.id,
      symbol: snap.symbol,
      timeframe: snap.timeframe,
      windowEnd: snap.window_end,
      action: snap.action,
      factorVec: fVec,
      presentMask,
      structVec: sVec,
    });
  }
  return out;
}

function trimmedMacroSimilarity(likeSnap: ParsedSnapshot, dislikeSnap: ParsedSnapshot): number {
  const diffs: number[] = [];
  for (let i = 0; i < FACTOR_KEYS.length; i += 1) {
    if (likeSnap.presentMask[i] && dislikeSnap.presentMask[i]) {
      diffs.push(Math.abs(likeSnap.factorVec[i] - dislikeSnap.factorVec[i]));
    }
  }
  const nShared = diffs.length;
  if (nShared < 4) return 0.0;
  diffs.sort((a, b) => a - b);
  const trim = Math.min(3, Math.max(0, nShared - 4));
  const keepCount = nShared - trim;
  let sqSum = 0;
  for (let i = 0; i < keepCount; i += 1) {
    sqSum += diffs[i] * diffs[i];
  }
  const trimmedMse = sqSum / keepCount;
  return Math.exp(-trimmedMse / 0.065);
}

function fitBayesianFactorModel(snapshots: ParsedSnapshot[]): {
  mu: Float64Array;
  sigma: number[][];
  uncertainties: Float64Array;
} {
  const d = FACTOR_KEYS.length;
  const priorVar = 1.0 / PRIOR_PRECISION;
  const priorCov = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (__, j) => (i === j ? priorVar : 0.0)),
  );

  if (snapshots.length === 0) {
    const unc = new Float64Array(d);
    unc.fill(1.0);
    return { mu: new Float64Array(d), sigma: priorCov, uncertainties: unc };
  }

  // Standard ridge observations: Precision = priorPrecision * I + (1 / obsNoiseVar) * X^T X
  const precision = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (__, j) => (i === j ? PRIOR_PRECISION : 0.0)),
  );
  const rhs = new Float64Array(d);
  const invNoise = 1.0 / OBS_NOISE_VAR;

  for (const snap of snapshots) {
    const y = snap.action === 'like' ? 1.0 : -1.0;
    const x = new Float64Array(d);
    for (let i = 0; i < d; i += 1) x[i] = 2.0 * (snap.factorVec[i] - 0.5);

    for (let i = 0; i < d; i += 1) {
      rhs[i] += invNoise * x[i] * y;
      for (let j = 0; j < d; j += 1) {
        precision[i][j] += invNoise * x[i] * x[j];
      }
    }
  }

  // Near-miss pairwise contrastive updates between Likes and Dislikes
  const likes = snapshots.filter((s) => s.action === 'like');
  const dislikes = snapshots.filter((s) => s.action === 'dislike');
  if (likes.length > 0 && dislikes.length > 0) {
    for (const dSnap of dislikes) {
      const scoredLikes = likes
        .map((lSnap) => ({ lSnap, macroSim: trimmedMacroSimilarity(lSnap, dSnap) }))
        .sort((a, b) => b.macroSim - a.macroSim);
      const topPairs = scoredLikes.slice(0, MAX_CONTRASTIVE_LIKES_PER_DISLIKE);
      let denom = 0;
      for (const p of topPairs) denom += Math.max(p.macroSim, 0.05);

      for (const { lSnap, macroSim } of topPairs) {
        let nShared = 0;
        const delta = new Float64Array(d);
        let deltaSq = 0;
        for (let j = 0; j < d; j += 1) {
          if (lSnap.presentMask[j] && dSnap.presentMask[j]) {
            nShared += 1;
            const dj = 2.0 * (lSnap.factorVec[j] - dSnap.factorVec[j]);
            delta[j] = dj;
            deltaSq += dj * dj;
          }
        }
        const deltaNorm = Math.sqrt(deltaSq);
        if (nShared < 4 || deltaNorm <= EPS) continue;

        const relShare = Math.max(macroSim, 0.05) / Math.max(denom, EPS);
        const pairW = relShare * (0.25 + 2.75 * macroSim * macroSim);
        const scale = Math.max(1.0, deltaNorm / 1.8);
        const invVar = pairW / CONTRASTIVE_NOISE_VAR;

        const deltaScaled = new Float64Array(d);
        for (let j = 0; j < d; j += 1) deltaScaled[j] = delta[j] / scale;

        for (let r = 0; r < d; r += 1) {
          rhs[r] += invVar * 1.5 * deltaScaled[r];
          for (let c = 0; c < d; c += 1) {
            precision[r][c] += invVar * deltaScaled[r] * deltaScaled[c];
          }
        }

        // Near-miss subtle factor attribution when overall setup structure closely matches
        if (macroSim >= 0.45) {
          let maxAbsD = 0;
          for (let j = 0; j < d; j += 1) {
            const ad = Math.abs(delta[j]);
            if (ad > maxAbsD) maxAbsD = ad;
          }
          if (maxAbsD >= 0.55) {
            for (let j = 0; j < d; j += 1) {
              const absDj = Math.abs(delta[j]);
              if (!lSnap.presentMask[j] || !dSnap.presentMask[j] || absDj < 0.55) continue;
              const salience = absDj / maxAbsD;
              const diagW = relShare * macroSim * macroSim * salience * 2.2;
              precision[j][j] += diagW * delta[j] * delta[j];
              rhs[j] += diagW * (delta[j] >= 0 ? 1.25 : -1.25) * absDj;
            }
          }
        }
      }
    }
  }

  const sigma = invertMatrix(precision);
  const mu = new Float64Array(d);
  const uncertainties = new Float64Array(d);

  for (let i = 0; i < d; i += 1) {
    let raw = 0;
    for (let j = 0; j < d; j += 1) raw += sigma[i][j] * rhs[j];
    mu[i] = Math.tanh(raw * 1.15);
    uncertainties[i] = clamp(Math.sqrt(Math.max(sigma[i][i], 0.0) / priorVar), 0.05, 1.0);
  }

  return { mu, sigma, uncertainties };
}

function snapshotDistance(
  fA: Float64Array,
  sA: Float64Array | null,
  fB: Float64Array,
  sB: Float64Array | null,
): number {
  let sq = 0;
  for (let i = 0; i < fA.length; i += 1) {
    const diff = fA[i] - fB[i];
    sq += diff * diff;
  }
  const fDist = Math.sqrt(sq * FACTOR_DIM_SCALE);
  if (sA && sB && sA.length === sB.length) {
    let dotVal = 0;
    for (let i = 0; i < sA.length; i += 1) dotVal += sA[i] * sB[i];
    const cos = clamp(dotVal, -1.0, 1.0);
    return 0.72 * fDist + 0.28 * (1.0 - cos);
  }
  return fDist;
}

function nameCluster(centroidF: Float64Array): { label: string; topFactors: FactorKey[] } {
  const f = {} as Record<FactorKey, number>;
  for (let i = 0; i < FACTOR_KEYS.length; i += 1) f[FACTOR_KEYS[i]] = centroidF[i];

  const ranked = [...FACTOR_KEYS].sort((a, b) => f[b] - f[a]);
  const above = ranked.filter((k) => f[k] >= 0.52).slice(0, 3);
  const topFactors = above.length > 0 ? above : ranked.slice(0, 2);

  const bo = f.breakout_strength;
  const tb = f.tight_base_before;
  const vol = f.volume_surge;
  const h52 = f.near_52w_high;
  const pb = f.pullback_setup;
  const ma = f.ma_support_alignment;
  const osr = f.oversold_reversal;
  const tr = f.trend_momentum;

  let label: string;
  if (bo >= 0.58 && vol >= 0.55) label = 'Breakout with Volume Surge';
  else if (bo >= 0.58 && h52 >= 0.68) label = '52W High Breakout';
  else if (bo >= 0.58 && tb >= 0.55) label = 'Tight-Base Breakout';
  else if (bo >= 0.58) label = 'Momentum Breakout';
  else if (bo < 0.45 && h52 >= 0.65 && tb >= 0.55) label = 'Near 52W High Tight Base';
  else if (bo < 0.45 && tb >= 0.58) label = 'Pre-Breakout Tight Base';
  else if (osr >= 0.55) label = 'Oversold Reversal Bounce';
  else if (pb >= 0.5 && ma >= 0.52) label = 'MA Support Pullback';
  else if (ma >= 0.62 && tr >= 0.58) label = 'MA Support Uptrend';
  else if (vol >= 0.58 && tr >= 0.55) label = 'High-Volume Momentum';
  else if (h52 >= 0.68 && tr >= 0.55) label = '52W High Trend Leader';
  else if (topFactors.length >= 2) {
    label = `${FACTOR_LABELS[topFactors[0]]} + ${FACTOR_LABELS[topFactors[1]]}`;
  } else {
    label = FACTOR_LABELS[topFactors[0]];
  }

  return { label, topFactors };
}

function recomputeCentroid(members: ParsedSnapshot[]): {
  fc: Float64Array;
  sc: Float64Array | null;
} {
  const d = FACTOR_KEYS.length;
  const fc = new Float64Array(d);
  for (const m of members) {
    for (let i = 0; i < d; i += 1) fc[i] += m.factorVec[i];
  }
  for (let i = 0; i < d; i += 1) fc[i] /= members.length;

  const validS = members.map((m) => m.structVec).filter((v): v is Float64Array => v !== null);
  let sc: Float64Array | null = null;
  if (validS.length > 0) {
    const dim = validS[0].length;
    if (validS.every((v) => v.length === dim)) {
      const meanS = new Float64Array(dim);
      for (const v of validS) {
        for (let i = 0; i < dim; i += 1) meanS[i] += v[i];
      }
      for (let i = 0; i < dim; i += 1) meanS[i] /= validS.length;
      const unit = l2Normalize(meanS);
      let sSq = 0;
      for (let i = 0; i < dim; i += 1) sSq += unit[i] * unit[i];
      if (sSq > 0.5) sc = unit;
    }
  }
  return { fc, sc };
}

function clusterLikes(likes: ParsedSnapshot[]): ClusterState[] {
  if (likes.length === 0) return [];

  let groups: ParsedSnapshot[][] = [];
  let fCentroids: Float64Array[] = [];
  let sCentroids: Array<Float64Array | null> = [];

  for (const snap of likes) {
    if (groups.length === 0) {
      groups.push([snap]);
      fCentroids.push(new Float64Array(snap.factorVec));
      sCentroids.push(snap.structVec ? new Float64Array(snap.structVec) : null);
      continue;
    }

    let bestK = 0;
    let bestDist = Infinity;
    for (let k = 0; k < groups.length; k += 1) {
      const dist = snapshotDistance(snap.factorVec, snap.structVec, fCentroids[k], sCentroids[k]);
      if (dist < bestDist) {
        bestDist = dist;
        bestK = k;
      }
    }

    if (bestDist <= CLUSTER_SPLIT_THRESHOLD || groups.length >= MAX_CLUSTERS) {
      groups[bestK].push(snap);
      const { fc, sc } = recomputeCentroid(groups[bestK]);
      fCentroids[bestK] = fc;
      sCentroids[bestK] = sc;
    } else {
      groups.push([snap]);
      fCentroids.push(new Float64Array(snap.factorVec));
      sCentroids.push(snap.structVec ? new Float64Array(snap.structVec) : null);
    }
  }

  // 2 Lloyd refinement passes
  if (groups.length >= 2 && likes.length > groups.length) {
    for (let pass = 0; pass < 2; pass += 1) {
      const nextGroups: ParsedSnapshot[][] = Array.from({ length: groups.length }, () => []);
      for (const snap of likes) {
        let bestK = 0;
        let bestDist = Infinity;
        for (let k = 0; k < fCentroids.length; k += 1) {
          const dist = snapshotDistance(snap.factorVec, snap.structVec, fCentroids[k], sCentroids[k]);
          if (dist < bestDist) {
            bestDist = dist;
            bestK = k;
          }
        }
        nextGroups[bestK].push(snap);
      }
      groups = nextGroups.filter((g) => g.length > 0);
      fCentroids = [];
      sCentroids = [];
      for (const g of groups) {
        const { fc, sc } = recomputeCentroid(g);
        fCentroids.push(fc);
        sCentroids.push(sc);
      }
    }
  }

  const order = Array.from({ length: groups.length }, (_, i) => i).sort(
    (a, b) => groups[b].length - groups[a].length,
  );
  const labelCounts = new Map<string, number>();
  const clusters: ClusterState[] = [];

  for (let rank = 0; rank < order.length; rank += 1) {
    const gIdx = order[rank];
    const members = groups[gIdx];
    const fc = fCentroids[gIdx];
    const sc = sCentroids[gIdx];
    const { label: baseLabel, topFactors } = nameCluster(fc);
    const cnt = (labelCounts.get(baseLabel) ?? 0) + 1;
    labelCounts.set(baseLabel, cnt);
    const finalLabel = cnt === 1 ? baseLabel : `${baseLabel} #${cnt}`;

    const examples: string[] = [];
    for (let i = members.length - 1; i >= 0; i -= 1) {
      const sym = members[i].symbol;
      if (sym && !examples.includes(sym)) examples.push(sym);
      if (examples.length >= 4) break;
    }

    clusters.push({
      id: `cluster_${rank + 1}`,
      label: finalLabel,
      size: members.length,
      factorCentroid: fc,
      structCentroid: sc,
      topFactors,
      exampleSymbols: examples,
    });
  }
  return clusters;
}

function buildCounterfactualProbes(
  clusters: ClusterState[],
  mu: Float64Array,
  uncertainties: Float64Array,
  dislikes: ParsedSnapshot[],
): ProbeSpec[] {
  const probes: ProbeSpec[] = [];
  const seen = new Set<string>();
  const dislikedKeys = new Set<FactorKey>();
  for (let i = 0; i < FACTOR_KEYS.length; i += 1) {
    if (mu[i] <= -0.22) dislikedKeys.add(FACTOR_KEYS[i]);
  }

  const add = (keep: FactorKey[], drop: FactorKey[], hypothesis: string, tagLabel: string) => {
    if (keep.some((k) => dislikedKeys.has(k))) return;
    const sig = `${[...keep].sort().join(',')}|${[...drop].sort().join(',')}`;
    if (seen.has(sig)) return;
    seen.add(sig);
    probes.push({ keepFactors: keep, dropFactors: drop, hypothesis, tagLabel });
  };

  const tbIdx = FACTOR_KEYS.indexOf('tight_base_before');
  const boIdx = FACTOR_KEYS.indexOf('breakout_strength');

  const hasPreBreakoutCluster = clusters.some(
    (c) => c.factorCentroid[tbIdx] >= 0.55 && c.factorCentroid[boIdx] < 0.45,
  );
  const hasBreakoutCluster = clusters.some((c) => c.factorCentroid[boIdx] >= 0.55);

  for (const cl of clusters) {
    const f = {} as Record<FactorKey, number>;
    for (let i = 0; i < FACTOR_KEYS.length; i += 1) f[FACTOR_KEYS[i]] = cl.factorCentroid[i];

    if (f.breakout_strength >= 0.55) {
      if (!hasPreBreakoutCluster) {
        const keepPre: FactorKey[] = ['tight_base_before'];
        if (f.near_52w_high >= 0.55) keepPre.push('near_52w_high');
        add(
          keepPre,
          ['breakout_strength'],
          keepPre.includes('near_52w_high')
            ? 'Exploring: Tight consolidation base near highs before breakout, testing if you also like pre-breakout coils.'
            : 'Exploring: Tight range consolidation before breakout, testing if the pre-breakout coil interests you.',
          'Probe: Pre-Breakout Coil',
        );
      }
      if (f.volume_surge >= 0.52) {
        add(
          ['breakout_strength'],
          ['volume_surge'],
          'Exploring: Price breakout without a volume surge, testing whether price geometry alone drives your preference.',
          'Probe: Quiet Breakout',
        );
      }
      add(
        ['pullback_setup', 'ma_support_alignment'],
        ['breakout_strength'],
        'Exploring: Uptrend pullback to MA support, testing if you prefer dip entries in strong trends as well.',
        'Probe: MA Pullback',
      );
    }

    if (f.tight_base_before >= 0.55 && f.breakout_strength < 0.48 && !hasBreakoutCluster) {
      add(
        f.near_52w_high >= 0.55
          ? ['breakout_strength', 'near_52w_high']
          : ['breakout_strength', 'tight_base_before'],
        [],
        'Exploring: Confirmed breakout out of a tight base, testing if you also like entries right after the breakout trigger.',
        'Probe: Post-Breakout Trigger',
      );
    }

    if (f.volume_surge >= 0.55 && f.near_52w_high >= 0.55) {
      add(
        ['volume_surge', 'candle_bullish_thrust'],
        ['near_52w_high'],
        'Exploring: Volume surge away from 52W highs, testing whether volume expansion matters outside high bases.',
        'Probe: Mid-Range Volume Surge',
      );
    }

    if (
      f.trend_momentum >= 0.55 &&
      uncertainties[FACTOR_KEYS.indexOf('extension_from_ma')] >= 0.62
    ) {
      add(
        ['trend_smoothness', 'ma_support_alignment'],
        ['extension_from_ma'],
        'Exploring: Smooth trend near MA20 without extension, testing if you prefer unextended entries over stretched rallies.',
        'Probe: Smooth Unextended Trend',
      );
    }

    if (
      f.clean_candle_bodies >= 0.6 &&
      !dislikedKeys.has('lower_wick_demand') &&
      uncertainties[FACTOR_KEYS.indexOf('lower_wick_demand')] >= 0.65
    ) {
      add(
        ['lower_wick_demand', 'ma_support_alignment'],
        ['upper_wick_rejection'],
        'Exploring: Long lower demand wicks near support, testing if you like intraday dip-buying tails.',
        'Probe: Lower Demand Wicks',
      );
    }

    const highFactors = FACTOR_KEYS.filter((k) => f[k] >= 0.55 && !dislikedKeys.has(k)).sort(
      (a, b) => uncertainties[FACTOR_KEYS.indexOf(b)] - uncertainties[FACTOR_KEYS.indexOf(a)],
    );
    const lim = Math.min(highFactors.length, 3);
    for (let i = 0; i < lim; i += 1) {
      for (let j = 0; j < lim; j += 1) {
        if (i === j) continue;
        const keepK = highFactors[i];
        const dropK = highFactors[j];
        add(
          [keepK],
          [dropK],
          `Exploring: Strong ${FACTOR_LABELS[keepK]} without ${FACTOR_LABELS[dropK]}, isolating what you liked.`,
          `Probe: ${FACTOR_LABELS[keepK]}`,
        );
      }
    }
  }

  if (probes.length === 0) {
    const dislikedAvg = new Float64Array(FACTOR_KEYS.length);
    if (dislikes.length > 0) {
      for (const d of dislikes) {
        for (let i = 0; i < FACTOR_KEYS.length; i += 1) dislikedAvg[i] += d.factorVec[i];
      }
      for (let i = 0; i < FACTOR_KEYS.length; i += 1) dislikedAvg[i] /= dislikes.length;
    } else {
      dislikedAvg.fill(0.5);
    }

    const candidates: Array<{ keep: FactorKey[]; drop: FactorKey[]; tag: string }> = [
      { keep: ['tight_base_before', 'near_52w_high'], drop: ['breakout_strength'], tag: 'Probe: Tight Base Near Highs' },
      { keep: ['breakout_strength', 'volume_surge'], drop: [], tag: 'Probe: Volume Breakout' },
      { keep: ['ma_support_alignment', 'pullback_setup'], drop: [], tag: 'Probe: MA Support Pullback' },
      { keep: ['oversold_reversal'], drop: [], tag: 'Probe: Oversold Reversal' },
    ];

    for (const c of candidates) {
      const avg =
        c.keep.reduce((acc, k) => acc + dislikedAvg[FACTOR_KEYS.indexOf(k)], 0) / c.keep.length;
      if (avg < 0.72) {
        const names = c.keep.map((k) => FACTOR_LABELS[k]).join(' + ');
        add(c.keep, c.drop, `Exploring: ${names} setup to map your preferred chart style.`, c.tag);
      }
    }
  }

  return probes.slice(0, 8);
}

// ---------------------------------------------------------------------------
// Taste Profile Summary & Recommendation Explanation
// ---------------------------------------------------------------------------

export function computeTasteProfile(feedbackSnapshots: FeedbackSnapshot[]): TasteProfile {
  const parsed = parseSnapshots(feedbackSnapshots);
  const likes = parsed.filter((s) => s.action === 'like');
  const dislikes = parsed.filter((s) => s.action === 'dislike');
  const total = parsed.length;

  const { mu, uncertainties } = fitBayesianFactorModel(parsed);
  const clusters = clusterLikes(likes);

  const likesTxt = plural(likes.length, 'like');
  const dislikesTxt = plural(dislikes.length, 'dislike');

  let stage: LearningStage;
  let summary: string;

  if (total === 0) {
    stage = 'cold_start';
    summary =
      'No feedback yet. Showing diverse Nifty 500 setups so you can Like or Dislike charts to teach the engine your eye.';
  } else if (clusters.length >= 2) {
    stage = 'multi_modal';
    const names = clusters
      .slice(0, 3)
      .map((c) => c.label)
      .join(', ');
    summary = `Learned ${clusters.length} distinct styles (${names}) from ${likesTxt} and ${dislikesTxt}, while probing uncertain factors.`;
  } else if (total < 4) {
    stage = 'warming_up';
    const topLbl = clusters[0]?.label ?? 'chart structure';
    summary = `Warming up on ${topLbl} (${likesTxt}, ${dislikesTxt}). Blending top matches with active factor probes.`;
  } else {
    stage = 'personalized';
    const topLbl = clusters[0]?.label ?? 'your preferred setups';
    summary = `Personalized around ${topLbl} from ${likesTxt} and ${dislikesTxt}, with active exploration for adjacent setups.`;
  }

  const factorBeliefs: FactorBelief[] = FACTOR_KEYS.map((key, i) => {
    const w = mu[i];
    const u = uncertainties[i];
    let status: FactorStatus;
    if (total === 0) status = 'neutral';
    else if (w >= 0.2 && u <= 0.78) status = 'liked';
    else if (w <= -0.2 && u <= 0.78) status = 'disliked';
    else if (u >= 0.65) status = 'exploring';
    else if (w >= 0.12) status = 'liked';
    else if (w <= -0.12) status = 'disliked';
    else status = 'neutral';

    return {
      factor: key,
      label: FACTOR_LABELS[key],
      weight: roundDec(w, 4),
      uncertainty: roundDec(u, 4),
      status,
    };
  });

  const statusTier: Record<FactorStatus, number> = {
    liked: 0,
    disliked: 0,
    exploring: 1,
    neutral: 2,
  };
  factorBeliefs.sort(
    (a, b) =>
      statusTier[a.status] - statusTier[b.status] ||
      Math.abs(b.weight) - Math.abs(a.weight) ||
      a.uncertainty - b.uncertainty,
  );

  const clusterPayload: PreferenceCluster[] = clusters.map((c) => ({
    id: c.id,
    label: c.label,
    size: c.size,
    top_factors: c.topFactors,
    example_symbols: c.exampleSymbols,
  }));

  return {
    total_likes: likes.length,
    total_dislikes: dislikes.length,
    learning_stage: stage,
    summary,
    clusters: clusterPayload,
    factor_beliefs: factorBeliefs,
  };
}

function explainRecommendation(
  entry: LoadedSymbolData,
  recType: RecommendationType,
  clusterLabel: string | null,
  probeHypothesis: string | null,
  highlightFactors?: FactorKey[],
  dislikedFactors?: FactorKey[],
): { explanation: string; reasons: string[] } {
  const f = entry.factorScores;
  const dislikedSet = new Set(dislikedFactors ?? []);
  const reasons: string[] = [];

  if ((f.breakout_strength ?? 0) >= 0.62) reasons.push('Fresh breakout');
  if ((f.tight_base_before ?? 0) >= 0.62) reasons.push('Tight consolidation coil');
  if ((f.near_52w_high ?? 0) >= 0.78) {
    reasons.push(`Within ${Math.abs(entry.near52wHighPct).toFixed(1)}% of 52W high`);
  }
  if ((f.volume_surge ?? 0) >= 0.6 && entry.hasVolume) reasons.push('Recent volume surge');
  if ((f.ma_support_alignment ?? 0) >= 0.65) reasons.push('MA20 > MA50 support');
  if ((f.pullback_setup ?? 0) >= 0.55) reasons.push('Uptrend pullback');
  if ((f.oversold_reversal ?? 0) >= 0.58) reasons.push('Oversold reversal');

  // Subtle candle & price-action chips
  if (dislikedSet.has('upper_wick_rejection') && (f.upper_wick_rejection ?? 0.5) <= 0.22) {
    reasons.push('Low upper-wick rejection');
  }
  if (
    (f.clean_candle_bodies ?? 0) >= 0.72 &&
    (f.upper_wick_rejection ?? 0) <= 0.25 &&
    reasons.length < 4
  ) {
    reasons.push('Clean candle bodies');
  }
  if ((f.lower_wick_demand ?? 0) >= 0.68 && reasons.length < 4) {
    reasons.push('Long lower demand wick');
  }
  if ((f.trend_smoothness ?? 0) >= 0.74 && reasons.length < 4) {
    reasons.push('Smooth trend progression');
  }
  if ((f.gap_activity ?? 0) >= 0.75 && reasons.length < 4) {
    reasons.push('Recent price gap');
  }
  if ((f.volatility_expansion ?? 0) >= 0.78 && reasons.length < 4) {
    reasons.push('Wide range bars');
  }

  if ((f.trend_momentum ?? 0) >= 0.7 && reasons.length < 3) reasons.push('Strong trend momentum');
  if ((f.candle_bullish_thrust ?? 0) >= 0.68 && reasons.length < 3) {
    reasons.push('Bullish candle thrust');
  }

  if (reasons.length === 0) {
    const topKeys = [...FACTOR_KEYS].sort((a, b) => (f[b] ?? 0) - (f[a] ?? 0)).slice(0, 2);
    for (const k of topKeys) reasons.push(FACTOR_LABELS[k]);
  }

  let explanation: string;
  if (recType === 'explore' && probeHypothesis) {
    explanation = probeHypothesis;
  } else if (recType === 'cold_start') {
    const style = clusterLabel || 'Market Archetype';
    const topChip = reasons[0] ? lowercasePreservingAcronyms(reasons[0]) : 'clean structure';
    explanation = `Featured ${style} setup showing ${topChip}.`;
  } else {
    const style = clusterLabel || 'your liked setups';
    if (highlightFactors && highlightFactors.length > 0) {
      const labels = highlightFactors
        .slice(0, 2)
        .map((k) => lowercasePreservingAcronyms(FACTOR_LABELS[k]));
      if (dislikedSet.has('upper_wick_rejection') && (f.upper_wick_rejection ?? 0.5) <= 0.22) {
        explanation = `Matches your ${style} style with strong ${labels.join(' and ')}, avoiding upper-wick rejection.`;
      } else {
        explanation = `Matches your ${style} style with strong ${labels.join(' and ')}.`;
      }
    } else {
      explanation = `Matches your ${style} preference cluster.`;
    }
  }

  return { explanation, reasons: reasons.slice(0, 4) };
}

function resolvePreviewIndicators(snapshots: FeedbackSnapshot[]): IndicatorConfig[] {
  for (const snap of snapshots) {
    if (snap.action === 'like' && snap.active_indicators.length > 0) {
      return snap.active_indicators
        .filter((i) => i.visible !== false)
        .map((i, idx) => normalizeIndicator(i, idx));
    }
  }
  return [];
}

function buildForYouItem(
  entry: LoadedSymbolData,
  timeframe: Timeframe,
  affinityScore: number,
  recType: RecommendationType,
  previewIndicators: IndicatorConfig[],
  clusterId: string | null,
  clusterLabel: string | null,
  probeHypothesis: string | null,
  highlightFactors?: FactorKey[],
  dislikedFactors?: FactorKey[],
): ForYouItem {
  const { explanation, reasons } = explainRecommendation(
    entry,
    recType,
    clusterLabel,
    probeHypothesis,
    highlightFactors,
    dislikedFactors,
  );

  return {
    symbol: entry.symbol,
    name: entry.name,
    sector: entry.sector,
    asset_type: entry.assetType,
    timeframe,
    window_end: entry.windowEnd,
    affinity_score: roundDec(clamp(affinityScore, 0.0, 99.9), 1),
    recommendation_type: recType,
    cluster_id: clusterId,
    cluster_label: clusterLabel,
    probe_hypothesis: probeHypothesis,
    explanation,
    reasons,
    factor_scores: { ...entry.factorScores },
    last_close: roundDec(entry.lastClose, 4),
    change_pct: roundDec(entry.changePct, 3),
    near_52w_high_pct: roundDec(entry.near52wHighPct, 3),
    mini_candles: extractCandleBars(entry, 45),
    mini_indicators: buildMiniIndicators(entry, previewIndicators, 45),
    current_feedback: isCloudSessionActive()
      ? lookupCloudFeedback(entry.symbol, timeframe, entry.windowEnd)
      : lookupCurrentFeedback(entry.symbol, timeframe, entry.windowEnd),
  };
}

// ---------------------------------------------------------------------------
// Public Static For You Recommender
// ---------------------------------------------------------------------------

export function runStaticForYou(
  bundle: LoadedTimeframeBundle,
  feedbackSnapshots: FeedbackSnapshot[],
  mode: ForYouMode = 'all',
  limit = 18,
): ForYouResponse {
  const t0 = performance.now();
  const timeframe = bundle.timeframe;
  const parsed = parseSnapshots(feedbackSnapshots);
  const tasteProfile = computeTasteProfile(feedbackSnapshots);
  const previewIndicators = resolvePreviewIndicators(feedbackSnapshots);

  // Exclude ONLY exact already-rated (symbol, timeframe, window_end) snapshots (NEVER ticker bans)
  const ratedKeys = new Set(parsed.map((s) => `${s.symbol}|${s.timeframe}|${s.windowEnd}`));
  const n = bundle.entries.length;
  const eligible: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const e = bundle.entries[i];
    if (!ratedKeys.has(`${e.symbol}|${timeframe}|${e.windowEnd}`)) {
      eligible.push(i);
    }
  }

  // Cold start (0 feedback): balanced 6-archetype round-robin showcase
  if (parsed.length === 0) {
    const rankedPerArch = COLD_START_ARCHETYPES.map((arch) => {
      const entries = Object.entries(arch.weights) as Array<[FactorKey, number]>;
      const posKeys = entries.filter(([, w]) => w > 0).map(([k]) => k);
      const denom = entries.reduce((acc, [, w]) => acc + Math.abs(w), 0);
      const scored = eligible
        .map((idx) => {
          const e = bundle.entries[idx];
          let raw = 0;
          for (const [k, w] of entries) {
            const val = e.factorScores[k] ?? 0.5;
            raw += w >= 0 ? w * val : Math.abs(w) * (1.0 - val);
          }
          let score = (raw / Math.max(denom, EPS)) * 100.0;
          if (e.assetType === 'index') score -= 4.0;
          return { idx, score };
        })
        .sort((a, b) => b.score - a.score);
      return { arch, posKeys, scored };
    });

    const items: ForYouItem[] = [];
    const chosen = new Set<number>();
    const cursors = rankedPerArch.map(() => 0);

    while (items.length < limit) {
      let progressed = false;
      for (let aIdx = 0; aIdx < rankedPerArch.length; aIdx += 1) {
        if (items.length >= limit) break;
        const { arch, posKeys, scored } = rankedPerArch[aIdx];
        while (cursors[aIdx] < scored.length) {
          const cand = scored[cursors[aIdx]];
          cursors[aIdx] += 1;
          if (chosen.has(cand.idx)) continue;
          chosen.add(cand.idx);
          items.push(
            buildForYouItem(
              bundle.entries[cand.idx],
              timeframe,
              cand.score,
              'cold_start',
              previewIndicators,
              arch.id,
              arch.label,
              null,
              posKeys,
            ),
          );
          progressed = true;
          break;
        }
      }
      if (!progressed) break;
    }

    return {
      timeframe,
      mode,
      items,
      taste_profile: tasteProfile,
      compute_ms: roundDec(performance.now() - t0, 2),
    };
  }

  if (eligible.length === 0) {
    return {
      timeframe,
      mode,
      items: [],
      taste_profile: tasteProfile,
      compute_ms: roundDec(performance.now() - t0, 2),
    };
  }

  const likes = parsed.filter((s) => s.action === 'like');
  const dislikes = parsed.filter((s) => s.action === 'dislike');
  const { mu, sigma, uncertainties } = fitBayesianFactorModel(parsed);
  const clusters = clusterLikes(likes);
  const d = FACTOR_KEYS.length;

  // 1. Bayesian linear score + LinUCB predictive std sqrt(x^T Sigma x)
  const bayes01 = new Float64Array(n);
  const predStd = new Float64Array(n);
  let maxStd = 0;

  for (let i = 0; i < n; i += 1) {
    const f = bundle.entries[i].factorVec;
    const x = new Float64Array(d);
    let lin = 0;
    for (let j = 0; j < d; j += 1) {
      x[j] = 2.0 * (f[j] - 0.5);
      lin += x[j] * mu[j];
    }
    bayes01[i] = 0.5 * (Math.tanh(lin * 0.9) + 1.0);

    let quad = 0;
    for (let r = 0; r < d; r += 1) {
      let rowSum = 0;
      for (let c = 0; c < d; c += 1) rowSum += sigma[r][c] * x[c];
      quad += x[r] * rowSum;
    }
    predStd[i] = Math.sqrt(Math.max(quad, 0.0));
  }
  for (const idx of eligible) {
    if (predStd[idx] > maxStd) maxStd = predStd[idx];
  }
  const infoGain01 = new Float64Array(n);
  const stdDenom = Math.max(maxStd, EPS);
  for (let i = 0; i < n; i += 1) infoGain01[i] = predStd[i] / stdDenom;

  // 2. Dislike repulsion strictly in chart-structure + factor space (NEVER ticker ID)
  const dislikeSimMax = new Float64Array(n);
  for (const dSnap of dislikes) {
    for (let i = 0; i < n; i += 1) {
      const e = bundle.entries[i];
      let fSq = 0;
      for (let j = 0; j < d; j += 1) {
        const diff = e.factorVec[j] - dSnap.factorVec[j];
        fSq += diff * diff;
      }
      const fSim = Math.exp(-(fSq * FACTOR_DIM_SCALE) / 1.15);
      let comb = fSim;
      if (dSnap.structVec && dSnap.structVec.length === e.baseUnit.length) {
        let dotV = 0;
        for (let j = 0; j < dSnap.structVec.length; j += 1) {
          dotV += e.baseUnit[j] * dSnap.structVec[j];
        }
        const sSim = 0.5 * (clamp(dotV, -1.0, 1.0) + 1.0);
        comb = 0.68 * fSim + 0.32 * sSim;
      }
      if (comb > dislikeSimMax[i]) dislikeSimMax[i] = comb;
    }
  }
  const dislikePenalty = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    dislikePenalty[i] = 0.55 * clamp((dislikeSimMax[i] - 0.58) / 0.42, 0.0, 1.0);
  }

  // Explicit factor-level dislike penalty for strongly learned negative factors (mu <= -0.22)
  const negWeights = new Float64Array(d);
  const dislikedFactorKeys: FactorKey[] = [];
  let sumNegW = 0;
  for (let j = 0; j < d; j += 1) {
    if (mu[j] <= -0.22) {
      dislikedFactorKeys.push(FACTOR_KEYS[j]);
      const nw = clamp((-mu[j] - 0.18) / 0.62, 0.0, 1.0);
      negWeights[j] = nw;
      sumNegW += nw;
    }
  }
  const totalDislikePenalty = new Float64Array(n);
  const negDenom = Math.max(1.0, sumNegW);
  for (let i = 0; i < n; i += 1) {
    let factorPen = 0;
    if (dislikedFactorKeys.length > 0) {
      const fRow = bundle.entries[i].factorVec;
      let weightedExcess = 0;
      for (let j = 0; j < d; j += 1) {
        if (negWeights[j] > 0) {
          const excess = clamp((fRow[j] - 0.5) / 0.5, 0.0, 1.0);
          weightedExcess += excess * negWeights[j];
        }
      }
      factorPen = 0.45 * clamp(weightedExcess / negDenom, 0.0, 1.0);
    }
    totalDislikePenalty[i] = clamp(dislikePenalty[i] + factorPen, 0.0, 0.85);
  }

  const bayesW =
    likes.length > 0 && dislikes.length > 0
      ? Math.min(0.38, 0.3 + 0.02 * Math.min(dislikes.length, 4))
      : 0.12;

  // 3. Multi-modal cluster affinities
  const kClusters = clusters.length;
  const clusterAff: Float64Array[] = clusters.map(() => new Float64Array(n));
  const maxClusterAff = new Float64Array(n);

  for (let k = 0; k < kClusters; k += 1) {
    const cl = clusters[k];
    const col = clusterAff[k];
    for (let i = 0; i < n; i += 1) {
      const e = bundle.entries[i];
      let fSq = 0;
      for (let j = 0; j < d; j += 1) {
        const diff = e.factorVec[j] - cl.factorCentroid[j];
        fSq += diff * diff;
      }
      const fSim = Math.exp(-(fSq * FACTOR_DIM_SCALE) / 1.35);
      let aff = fSim;
      if (cl.structCentroid && cl.structCentroid.length === e.baseUnit.length) {
        let dotV = 0;
        for (let j = 0; j < cl.structCentroid.length; j += 1) {
          dotV += e.baseUnit[j] * cl.structCentroid[j];
        }
        const sSim = 0.5 * (clamp(dotV, -1.0, 1.0) + 1.0);
        aff = 0.68 * fSim + 0.32 * sSim;
      }
      const val = clamp(
        (1.0 - bayesW) * aff + bayesW * bayes01[i] - totalDislikePenalty[i],
        0.0,
        1.0,
      );
      col[i] = val;
      if (val > maxClusterAff[i]) maxClusterAff[i] = val;
    }
  }
  if (kClusters === 0) {
    for (let i = 0; i < n; i += 1) {
      maxClusterAff[i] = clamp(bayes01[i] - totalDislikePenalty[i], 0.0, 1.0);
    }
  }

  // 4. Exploit / Explore slot budget
  let nExploit: number;
  let nExplore: number;
  if (mode === 'exploit') {
    nExploit = limit;
    nExplore = 0;
  } else if (mode === 'explore') {
    nExploit = 0;
    nExplore = limit;
  } else if (kClusters === 0) {
    nExplore = Math.max(1, Math.round(limit * 0.65));
    nExploit = limit - nExplore;
  } else {
    nExplore = Math.max(1, Math.round(limit * EXPLORE_RATIO));
    if (limit >= 6) nExplore = Math.max(2, nExplore);
    nExploit = Math.max(0, limit - nExplore);
  }

  const chosen = new Set<number>();
  const exploitItems: ForYouItem[] = [];
  const exploreItems: ForYouItem[] = [];

  // 5. EXPLOIT: round-robin across ALL discovered clusters
  if (nExploit > 0) {
    if (kClusters > 0) {
      const perClusterRanked = clusters.map((_, k) =>
        [...eligible].sort((a, b) => clusterAff[k][b] - clusterAff[k][a]),
      );
      const cursors = clusters.map(() => 0);

      while (exploitItems.length < nExploit) {
        let progressed = false;
        for (let k = 0; k < kClusters; k += 1) {
          if (exploitItems.length >= nExploit) break;
          const ranked = perClusterRanked[k];
          while (cursors[k] < ranked.length) {
            const candIdx = ranked[cursors[k]];
            cursors[k] += 1;
            if (chosen.has(candIdx)) continue;
            chosen.add(candIdx);
            const cl = clusters[k];
            exploitItems.push(
              buildForYouItem(
                bundle.entries[candIdx],
                timeframe,
                clusterAff[k][candIdx] * 100.0,
                'exploit',
                previewIndicators,
                cl.id,
                cl.label,
                null,
                cl.topFactors,
                dislikedFactorKeys,
              ),
            );
            progressed = true;
            break;
          }
        }
        if (!progressed) break;
      }
    } else {
      const ordered = [...eligible].sort(
        (a, b) => bayes01[b] - totalDislikePenalty[b] - (bayes01[a] - totalDislikePenalty[a]),
      );
      for (const candIdx of ordered.slice(0, nExploit)) {
        chosen.add(candIdx);
        const score = clamp(bayes01[candIdx] - totalDislikePenalty[candIdx], 0.0, 1.0) * 100.0;
        exploitItems.push(
          buildForYouItem(
            bundle.entries[candIdx],
            timeframe,
            score,
            'exploit',
            previewIndicators,
            'bayes_safe',
            'Away From Disliked Style',
            null,
            undefined,
            dislikedFactorKeys,
          ),
        );
      }
    }
  }

  // 6. EXPLORE: Counterfactual factor isolation + Bayesian info gain
  if (nExplore > 0) {
    const probes = buildCounterfactualProbes(clusters, mu, uncertainties, dislikes);
    const probeRankings = probes.map((probe) => {
      const keepIds = probe.keepFactors.map((k) => FACTOR_KEYS.indexOf(k));
      const dropIds = probe.dropFactors.map((k) => FACTOR_KEYS.indexOf(k));
      const scored = eligible
        .filter((idx) => !chosen.has(idx))
        .map((idx) => {
          const fRow = bundle.entries[idx].factorVec;
          const keepScore =
            keepIds.length > 0
              ? keepIds.reduce((s, j) => s + fRow[j], 0) / keepIds.length
              : 0.5;
          const dropScore =
            dropIds.length > 0
              ? dropIds.reduce((s, j) => s + (1.0 - fRow[j]), 0) / dropIds.length
              : 0.75;
          const cfFit =
            dropIds.length > 0
              ? Math.pow(keepScore, 1.1) * Math.pow(dropScore, 1.1)
              : keepScore;
          const novelty = 1.0 - 0.55 * Math.max(0.0, (maxClusterAff[idx] - 0.76) / 0.24);
          const probeVal =
            cfFit * (0.58 + 0.42 * infoGain01[idx]) * novelty * (1.0 - totalDislikePenalty[idx]);
          return { idx, probeVal };
        })
        .sort((a, b) => b.probeVal - a.probeVal);
      return { probe, scored };
    });

    const pCursors = probeRankings.map(() => 0);
    while (exploreItems.length < nExplore && probeRankings.length > 0) {
      let progressed = false;
      for (let pIdx = 0; pIdx < probeRankings.length; pIdx += 1) {
        if (exploreItems.length >= nExplore) break;
        const { probe, scored } = probeRankings[pIdx];
        while (pCursors[pIdx] < scored.length) {
          const cand = scored[pCursors[pIdx]];
          pCursors[pIdx] += 1;
          if (chosen.has(cand.idx)) continue;
          chosen.add(cand.idx);
          const affScore = clamp(35.0 + cand.probeVal * 62.0, 20.0, 94.0);
          exploreItems.push(
            buildForYouItem(
              bundle.entries[cand.idx],
              timeframe,
              affScore,
              'explore',
              previewIndicators,
              `probe_${pIdx + 1}`,
              probe.tagLabel,
              probe.hypothesis,
              probe.keepFactors,
            ),
          );
          progressed = true;
          break;
        }
      }
      if (!progressed) break;
    }

    if (exploreItems.length < nExplore) {
      const rem = eligible
        .filter((idx) => !chosen.has(idx))
        .sort(
          (a, b) =>
            infoGain01[b] * (1.0 - totalDislikePenalty[b]) -
            infoGain01[a] * (1.0 - totalDislikePenalty[a]),
        );
      for (const candIdx of rem.slice(0, nExplore - exploreItems.length)) {
        chosen.add(candIdx);
        const affScore = clamp(45.0 + infoGain01[candIdx] * 42.0, 30.0, 90.0);
        exploreItems.push(
          buildForYouItem(
            bundle.entries[candIdx],
            timeframe,
            affScore,
            'explore',
            previewIndicators,
            'probe_ucb',
            'Probe: High-Uncertainty Setup',
            'Exploring: High-uncertainty factor combination, your feedback here rapidly sharpens your taste profile.',
          ),
        );
      }
    }
  }

  // 7. Interleave Exploit & Explore cleanly
  let finalItems: ForYouItem[];
  if (mode === 'exploit') {
    finalItems = exploitItems.slice(0, limit);
  } else if (mode === 'explore') {
    finalItems = exploreItems.slice(0, limit);
  } else {
    finalItems = [];
    let ePtr = 0;
    let xPtr = 0;
    const stride = Math.max(2, Math.round(exploitItems.length / Math.max(1, exploreItems.length)));
    while (ePtr < exploitItems.length || xPtr < exploreItems.length) {
      for (let s = 0; s < stride; s += 1) {
        if (ePtr < exploitItems.length) finalItems.push(exploitItems[ePtr++]);
      }
      if (xPtr < exploreItems.length) finalItems.push(exploreItems[xPtr++]);
    }
    finalItems = finalItems.slice(0, limit);
  }

  return {
    timeframe,
    mode,
    items: finalItems,
    taste_profile: tasteProfile,
    compute_ms: roundDec(performance.now() - t0, 2),
  };
}
