/**
 * Cloudflare Worker Cron Trigger for NiftyPulse daily NSE Bhavcopy sync.
 *
 * Runs on a single Cloudflare Cron Trigger (`15,45 11-15 * * 1-5` = 16:45-21:15 IST Mon-Fri),
 * bypassing GitHub Actions' unreliable `on: schedule` dispatcher by calling the
 * GitHub `workflow_dispatch` REST API only when today's EOD Bhavcopy is not yet live.
 *
 * Security & Workers best practices:
 * - Zero hardcoded secrets (`env.GITHUB_PAT` is stored as a Cloudflare Worker secret).
 * - Strictly read-only HTTP `fetch()` health endpoint (no unauthenticated trigger route).
 * - Structured JSON logging with zero secret/header leakage.
 * - Bounded fetch timeouts (`AbortSignal.timeout`) and size-capped JSON reads.
 */

const IST_OFFSET_MS = 330 * 60 * 1000; // UTC+05:30 all year (India observes no DST)
const POST_MARKET_START_IST_MINUTES = 15 * 60 + 30; // 15:30 IST (10:00 UTC, NSE close)
const DEFAULT_FETCH_TIMEOUT_MS = 10_000;
const MAX_JSON_RESPONSE_BYTES = 512 * 1024;
const MAX_ERROR_SNIPPET_BYTES = 512;

const ACTIVE_RUN_STATUSES = new Set([
  'queued',
  'in_progress',
  'waiting',
  'requested',
  'pending',
]);

export const DEFAULT_CONFIG = Object.freeze({
  workerName: 'nse-rl-bhavcopy-cron',
  githubOwner: 'katic5',
  githubRepo: 'nse_rl',
  githubWorkflow: 'deploy-pages.yml',
  githubRef: 'main',
  bootstrapUrl: 'https://katic5.github.io/nse_rl/static-data/bootstrap.json',
  cronExpression: '15,45 11-15 * * 1-5',
  fallbackAfterUtcMinutes: 870, // 14:30 UTC = 20:00 IST
  pollWaitSeconds: 600,
  fallbackWaitSeconds: 120,
  maxPreFallbackDispatches: 4,
  maxFallbackDispatches: 2,
});

function parseBoundedInt(raw, fallback, min, max) {
  if (raw === undefined || raw === null || raw === '') return fallback;
  const parsed = Number.parseInt(String(raw).trim(), 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function cleanString(raw, fallback) {
  if (typeof raw !== 'string') return fallback;
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}

export function resolveConfig(env = {}) {
  const safeEnv = env && typeof env === 'object' ? env : {};
  return {
    workerName: DEFAULT_CONFIG.workerName,
    githubOwner: cleanString(safeEnv.GITHUB_OWNER, DEFAULT_CONFIG.githubOwner),
    githubRepo: cleanString(safeEnv.GITHUB_REPO, DEFAULT_CONFIG.githubRepo),
    githubWorkflow: cleanString(safeEnv.GITHUB_WORKFLOW, DEFAULT_CONFIG.githubWorkflow),
    githubRef: cleanString(safeEnv.GITHUB_REF, DEFAULT_CONFIG.githubRef),
    bootstrapUrl: cleanString(safeEnv.BOOTSTRAP_URL, DEFAULT_CONFIG.bootstrapUrl),
    cronExpression: cleanString(safeEnv.CRON_EXPRESSION, DEFAULT_CONFIG.cronExpression),
    fallbackAfterUtcMinutes: parseBoundedInt(
      safeEnv.FALLBACK_AFTER_UTC_MINUTES,
      DEFAULT_CONFIG.fallbackAfterUtcMinutes,
      0,
      1439,
    ),
    pollWaitSeconds: parseBoundedInt(
      safeEnv.POLL_WAIT_SECONDS,
      DEFAULT_CONFIG.pollWaitSeconds,
      0,
      900,
    ),
    fallbackWaitSeconds: parseBoundedInt(
      safeEnv.FALLBACK_WAIT_SECONDS,
      DEFAULT_CONFIG.fallbackWaitSeconds,
      0,
      900,
    ),
    maxPreFallbackDispatches: parseBoundedInt(
      safeEnv.MAX_PRE_FALLBACK_DISPATCHES,
      DEFAULT_CONFIG.maxPreFallbackDispatches,
      1,
      20,
    ),
    maxFallbackDispatches: parseBoundedInt(
      safeEnv.MAX_FALLBACK_DISPATCHES,
      DEFAULT_CONFIG.maxFallbackDispatches,
      1,
      10,
    ),
  };
}

function pad2(n) {
  return String(n).padStart(2, '0');
}

export function isIsoDateString(value) {
  return typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value);
}

/**
 * Convert an epoch timestamp, Date, or ISO string to IST (UTC+5:30) and UTC calendar parts.
 */
export function getIstDateParts(input = Date.now()) {
  const dateObj = input instanceof Date ? input : new Date(input);
  const ms = dateObj.getTime();
  if (!Number.isFinite(ms)) {
    throw new TypeError(`Invalid timestamp for IST conversion: ${String(input)}`);
  }

  const istDate = new Date(ms + IST_OFFSET_MS);
  const istYear = istDate.getUTCFullYear();
  const istMonth = pad2(istDate.getUTCMonth() + 1);
  const istDay = pad2(istDate.getUTCDate());
  const istWeekday = istDate.getUTCDay(); // 0 = Sun, 6 = Sat

  const utcYear = dateObj.getUTCFullYear();
  const utcMonth = pad2(dateObj.getUTCMonth() + 1);
  const utcDay = pad2(dateObj.getUTCDate());
  const istMinutes = istDate.getUTCHours() * 60 + istDate.getUTCMinutes();
  const utcMinutes = dateObj.getUTCHours() * 60 + dateObj.getUTCMinutes();

  return {
    todayIst: `${istYear}-${istMonth}-${istDay}`,
    istWeekday,
    isWeekend: istWeekday === 0 || istWeekday === 6,
    istMinutes,
    istTime: `${pad2(istDate.getUTCHours())}:${pad2(istDate.getUTCMinutes())}`,
    utcDate: `${utcYear}-${utcMonth}-${utcDay}`,
    utcMinutes,
    isoUtc: dateObj.toISOString(),
  };
}

/**
 * Decide whether to dispatch a new workflow_dispatch run based on recent GitHub runs and time.
 */
export function evaluateDispatch({ runs, todayIst, utcMinutes, istMinutes, config }) {
  const safeRuns = Array.isArray(runs) ? runs : [];

  for (const run of safeRuns) {
    if (!run || typeof run !== 'object') continue;
    const status = typeof run.status === 'string' ? run.status.toLowerCase() : '';
    if (ACTIVE_RUN_STATUSES.has(status)) {
      return {
        action: 'skip',
        reason: 'run_in_progress',
        runId: run.id ?? null,
        runStatus: status,
      };
    }
  }

  const fallbackAfterIstMinutes = (config.fallbackAfterUtcMinutes + 330) % 1440;
  const currentIstMinutes =
    typeof istMinutes === 'number' && Number.isFinite(istMinutes)
      ? istMinutes
      : (utcMinutes + 330) % 1440;

  let todayPreFallbackRuns = 0;
  let todayFallbackRuns = 0;

  for (const run of safeRuns) {
    if (!run || typeof run !== 'object') continue;
    if (run.event !== 'workflow_dispatch') continue;
    if (!run.created_at) continue;

    let runParts;
    try {
      runParts = getIstDateParts(run.created_at);
    } catch {
      continue;
    }
    if (runParts.todayIst !== todayIst) continue;
    if (runParts.istMinutes < POST_MARKET_START_IST_MINUTES) continue;

    if (runParts.istMinutes >= fallbackAfterIstMinutes) {
      todayFallbackRuns += 1;
    } else {
      todayPreFallbackRuns += 1;
    }
  }

  const isFallbackSlot = currentIstMinutes >= fallbackAfterIstMinutes;

  if (!isFallbackSlot) {
    if (todayPreFallbackRuns >= config.maxPreFallbackDispatches) {
      return {
        action: 'skip',
        reason: 'pre_fallback_cap_reached',
        todayPreFallbackRuns,
        todayFallbackRuns,
        cap: config.maxPreFallbackDispatches,
      };
    }
    return {
      action: 'dispatch',
      isFallbackSlot: false,
      allowFallback: false,
      waitSeconds: config.pollWaitSeconds,
      todayPreFallbackRuns,
      todayFallbackRuns,
    };
  }

  if (todayFallbackRuns >= config.maxFallbackDispatches) {
    return {
      action: 'skip',
      reason: 'fallback_cap_reached',
      todayPreFallbackRuns,
      todayFallbackRuns,
      cap: config.maxFallbackDispatches,
    };
  }

  return {
    action: 'dispatch',
    isFallbackSlot: true,
    allowFallback: true,
    waitSeconds: config.fallbackWaitSeconds,
    todayPreFallbackRuns,
    todayFallbackRuns,
  };
}

async function readBoundedText(response, maxBytes) {
  if (!response.body || typeof response.body.getReader !== 'function') {
    const text = await response.text();
    if (text.length > maxBytes) {
      throw new Error(`Response body exceeded ${maxBytes} byte limit`);
    }
    return text;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let totalBytes = 0;
  let result = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel('Response exceeded byte limit').catch(() => {});
        throw new Error(`Response body exceeded ${maxBytes} byte limit`);
      }
      result += decoder.decode(value, { stream: true });
    }
    result += decoder.decode();
    return result;
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  }
}

async function readBoundedJson(response, maxBytes = MAX_JSON_RESPONSE_BYTES) {
  const text = await readBoundedText(response, maxBytes);
  return JSON.parse(text);
}

async function drainResponseSafely(response) {
  if (!response) return '';
  try {
    if (!response.body || typeof response.body.getReader !== 'function') {
      const text = await response.text();
      return text.slice(0, MAX_ERROR_SNIPPET_BYTES);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let snippet = '';
    let collected = 0;
    try {
      while (collected < MAX_ERROR_SNIPPET_BYTES) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        const remaining = MAX_ERROR_SNIPPET_BYTES - collected;
        const slice = value.byteLength > remaining ? value.subarray(0, remaining) : value;
        snippet += decoder.decode(slice, { stream: true });
        collected += slice.byteLength;
      }
      snippet += decoder.decode();
    } finally {
      await reader.cancel().catch(() => {});
    }
    return snippet;
  } catch {
    return '';
  }
}

function logJson(logger, level, payload) {
  const line = JSON.stringify({
    worker: DEFAULT_CONFIG.workerName,
    ts: new Date().toISOString(),
    ...payload,
  });
  if (level === 'error') {
    logger.error(line);
  } else {
    logger.log(line);
  }
}

function buildGitHubHeaders(pat) {
  return {
    Authorization: `Bearer ${pat}`,
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
    'User-Agent': `${DEFAULT_CONFIG.workerName}/1.0`,
  };
}

function buildBootstrapCheckUrl(baseUrl, nowMs) {
  const sep = baseUrl.includes('?') ? '&' : '?';
  return `${baseUrl}${sep}t=${nowMs}`;
}

export async function runScheduledCheck({
  scheduledTime = Date.now(),
  cron = DEFAULT_CONFIG.cronExpression,
  env = {},
  fetchImpl = fetch,
  logger = console,
} = {}) {
  const config = resolveConfig(env);
  const nowMs = Number.isFinite(Number(scheduledTime)) ? Number(scheduledTime) : Date.now();
  const timeParts = getIstDateParts(nowMs);
  const { todayIst, isWeekend, utcMinutes, istMinutes, istTime } = timeParts;

  if (isWeekend) {
    const result = {
      event: 'skipped_weekend',
      todayIst,
      istTime,
      cron,
    };
    logJson(logger, 'info', result);
    return result;
  }

  // 1. Fast precheck against live GitHub Pages bootstrap.json (0 GitHub API calls once synced)
  try {
    const bootUrl = buildBootstrapCheckUrl(config.bootstrapUrl, nowMs);
    const bootRes = await fetchImpl(bootUrl, {
      method: 'GET',
      cache: 'no-store',
      headers: {
        Accept: 'application/json',
        'User-Agent': `${config.workerName}/1.0`,
      },
      signal: AbortSignal.timeout(DEFAULT_FETCH_TIMEOUT_MS),
    });

    if (bootRes.ok) {
      const bootJson = await readBoundedJson(bootRes);
      const latestDate = bootJson?.health?.latest_date;
      if (isIsoDateString(latestDate) && latestDate >= todayIst) {
        const result = {
          event: 'already_synced',
          todayIst,
          latestDate,
          cron,
        };
        logJson(logger, 'info', result);
        return result;
      }
      logJson(logger, 'info', {
        event: 'bootstrap_stale',
        todayIst,
        latestDate: latestDate ?? null,
        cron,
      });
    } else {
      await drainResponseSafely(bootRes);
      logJson(logger, 'error', {
        event: 'bootstrap_check_failed',
        todayIst,
        status: bootRes.status,
      });
    }
  } catch (err) {
    logJson(logger, 'error', {
      event: 'bootstrap_check_error',
      todayIst,
      error: err instanceof Error ? err.message : String(err),
    });
  }

  // 2. Verify GitHub PAT secret is configured
  const pat = typeof env?.GITHUB_PAT === 'string' ? env.GITHUB_PAT.trim() : '';
  if (!pat) {
    const result = {
      event: 'missing_secret',
      secret: 'GITHUB_PAT',
      todayIst,
      cron,
    };
    logJson(logger, 'error', result);
    return result;
  }

  const owner = encodeURIComponent(config.githubOwner);
  const repo = encodeURIComponent(config.githubRepo);
  const workflow = encodeURIComponent(config.githubWorkflow);
  const ghHeaders = buildGitHubHeaders(pat);

  // 3. Inspect recent GitHub Actions runs to prevent overlapping runs and holiday spam
  const runsUrl = `https://api.github.com/repos/${owner}/${repo}/actions/workflows/${workflow}/runs?per_page=10`;
  let recentRuns = [];
  try {
    const runsRes = await fetchImpl(runsUrl, {
      method: 'GET',
      headers: ghHeaders,
      signal: AbortSignal.timeout(DEFAULT_FETCH_TIMEOUT_MS),
    });
    if (!runsRes.ok) {
      const snippet = await drainResponseSafely(runsRes);
      const result = {
        event: 'github_runs_error',
        todayIst,
        status: runsRes.status,
        detail: snippet,
      };
      logJson(logger, 'error', result);
      return result;
    }
    const runsPayload = await readBoundedJson(runsRes);
    recentRuns = Array.isArray(runsPayload?.workflow_runs) ? runsPayload.workflow_runs : [];
  } catch (err) {
    const result = {
      event: 'github_runs_exception',
      todayIst,
      error: err instanceof Error ? err.message : String(err),
    };
    logJson(logger, 'error', result);
    return result;
  }

  const decision = evaluateDispatch({
    runs: recentRuns,
    todayIst,
    utcMinutes,
    istMinutes,
    config,
  });

  if (decision.action !== 'dispatch') {
    const result = {
      event: decision.reason,
      todayIst,
      istTime,
      cron,
      ...(decision.runId !== undefined ? { runId: decision.runId, runStatus: decision.runStatus } : {}),
      ...(decision.cap !== undefined ? { cap: decision.cap } : {}),
      ...(decision.todayPreFallbackRuns !== undefined
        ? { todayPreFallbackRuns: decision.todayPreFallbackRuns }
        : {}),
      ...(decision.todayFallbackRuns !== undefined
        ? { todayFallbackRuns: decision.todayFallbackRuns }
        : {}),
    };
    logJson(logger, 'info', result);
    return result;
  }

  // 4. Trigger GitHub workflow_dispatch (keeping date="" so deploy-pages.yml honors NSE holidays)
  const dispatchUrl = `https://api.github.com/repos/${owner}/${repo}/actions/workflows/${workflow}/dispatches`;
  const dispatchBody = {
    ref: config.githubRef,
    inputs: {
      date: '',
      force: 'false',
      wait_seconds: String(decision.waitSeconds),
      allow_yfinance_fallback: decision.allowFallback ? 'true' : 'false',
    },
  };

  try {
    const dispatchRes = await fetchImpl(dispatchUrl, {
      method: 'POST',
      headers: {
        ...ghHeaders,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(dispatchBody),
      signal: AbortSignal.timeout(DEFAULT_FETCH_TIMEOUT_MS),
    });

    if (!dispatchRes.ok) {
      const snippet = await drainResponseSafely(dispatchRes);
      const result = {
        event: 'dispatch_failed',
        todayIst,
        istTime,
        allowFallback: decision.allowFallback,
        waitSeconds: decision.waitSeconds,
        status: dispatchRes.status,
        detail: snippet,
      };
      logJson(logger, 'error', result);
      return result;
    }

    await drainResponseSafely(dispatchRes);
    const result = {
      event: 'dispatched',
      todayIst,
      istTime,
      cron,
      allowFallback: decision.allowFallback,
      waitSeconds: decision.waitSeconds,
      status: dispatchRes.status,
    };
    logJson(logger, 'info', result);
    return result;
  } catch (err) {
    const result = {
      event: 'dispatch_exception',
      todayIst,
      istTime,
      allowFallback: decision.allowFallback,
      waitSeconds: decision.waitSeconds,
      error: err instanceof Error ? err.message : String(err),
    };
    logJson(logger, 'error', result);
    return result;
  }
}

function jsonResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...extraHeaders,
    },
  });
}

export default {
  async scheduled(controller, env, _ctx) {
    await runScheduledCheck({
      scheduledTime: controller?.scheduledTime ?? Date.now(),
      cron: controller?.cron ?? DEFAULT_CONFIG.cronExpression,
      env,
    });
  },

  async fetch(request, env, _ctx) {
    if (request.method !== 'GET') {
      return jsonResponse(
        { ok: false, error: 'Method not allowed' },
        405,
        { Allow: 'GET' },
      );
    }

    const url = new URL(request.url);
    if (url.pathname === '/' || url.pathname === '/health') {
      const config = resolveConfig(env);
      const hasPat = typeof env?.GITHUB_PAT === 'string' && env.GITHUB_PAT.trim().length > 0;
      return jsonResponse({
        ok: true,
        worker: config.workerName,
        repo: `${config.githubOwner}/${config.githubRepo}`,
        workflow: config.githubWorkflow,
        cron: config.cronExpression,
        configured: hasPat,
      });
    }

    return jsonResponse({ ok: false, error: 'Not found' }, 404);
  },
};
