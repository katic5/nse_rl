import test from 'node:test';
import assert from 'node:assert/strict';

import worker, {
  evaluateDispatch,
  getIstDateParts,
  resolveConfig,
  runScheduledCheck,
} from '../src/index.js';

function createMemoryLogger() {
  const entries = [];
  return {
    entries,
    log(line) {
      entries.push({ level: 'info', line, parsed: JSON.parse(line) });
    },
    error(line) {
      entries.push({ level: 'error', line, parsed: JSON.parse(line) });
    },
  };
}

function jsonRes(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

test('getIstDateParts converts UTC timestamps cleanly across midnight and weekends', () => {
  // 2026-12-22 11:15 UTC = 2026-12-22 16:45 IST (Tuesday)
  const tue = getIstDateParts(Date.UTC(2026, 11, 22, 11, 15));
  assert.equal(tue.todayIst, '2026-12-22');
  assert.equal(tue.istTime, '16:45');
  assert.equal(tue.isWeekend, false);
  assert.equal(tue.utcMinutes, 11 * 60 + 15);

  // 2026-12-22 19:00 UTC = 2026-12-23 00:30 IST (Wednesday, crosses UTC midnight into next IST day)
  const cross = getIstDateParts(Date.UTC(2026, 11, 22, 19, 0));
  assert.equal(cross.utcDate, '2026-12-22');
  assert.equal(cross.todayIst, '2026-12-23');
  assert.equal(cross.istTime, '00:30');
  assert.equal(cross.isWeekend, false);

  // 2026-12-25 20:00 UTC (Friday UTC) = 2026-12-26 01:30 IST (Saturday IST)
  const satIst = getIstDateParts(Date.UTC(2026, 11, 25, 20, 0));
  assert.equal(satIst.todayIst, '2026-12-26');
  assert.equal(satIst.isWeekend, true);

  // 2026-12-27 11:15 UTC = Sunday IST
  const sunIst = getIstDateParts(Date.UTC(2026, 11, 27, 11, 15));
  assert.equal(sunIst.todayIst, '2026-12-27');
  assert.equal(sunIst.isWeekend, true);
});

test('scheduled check skips weekends without making any network requests', async () => {
  const logger = createMemoryLogger();
  let fetchCalls = 0;
  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 26, 11, 15), // Saturday IST
    env: { GITHUB_PAT: 'ghp_secret_value_should_never_appear' },
    fetchImpl: async () => {
      fetchCalls += 1;
      throw new Error('fetch should not be called on weekends');
    },
    logger,
  });

  assert.equal(result.event, 'skipped_weekend');
  assert.equal(result.todayIst, '2026-12-26');
  assert.equal(fetchCalls, 0);
});

test('already_synced short-circuits immediately with zero GitHub API calls', async () => {
  const logger = createMemoryLogger();
  const urls = [];
  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 45), // 17:15 IST Tuesday
    env: { GITHUB_PAT: 'ghp_super_secret_token' },
    fetchImpl: async (url) => {
      urls.push(url);
      return jsonRes({ health: { latest_date: '2026-12-22' } });
    },
    logger,
  });

  assert.equal(result.event, 'already_synced');
  assert.equal(result.todayIst, '2026-12-22');
  assert.equal(result.latestDate, '2026-12-22');
  assert.equal(urls.length, 1);
  assert.match(urls[0], /bootstrap\.json\?t=/);
});

test('missing GITHUB_PAT logs gracefully without throwing', async () => {
  const logger = createMemoryLogger();
  const urls = [];
  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 15),
    env: {},
    fetchImpl: async (url) => {
      urls.push(url);
      return jsonRes({ health: { latest_date: '2026-12-21' } });
    },
    logger,
  });

  assert.equal(result.event, 'missing_secret');
  assert.equal(result.secret, 'GITHUB_PAT');
  assert.equal(urls.length, 1);
  assert.ok(logger.entries.some((e) => e.parsed.event === 'missing_secret'));
});

test('active queued/in_progress run prevents duplicate dispatches', async () => {
  for (const activeStatus of ['queued', 'in_progress', 'waiting']) {
    const logger = createMemoryLogger();
    const calls = [];
    const result = await runScheduledCheck({
      scheduledTime: Date.UTC(2026, 11, 22, 11, 45),
      env: { GITHUB_PAT: 'ghp_test_token_123' },
      fetchImpl: async (url, init) => {
        calls.push({ url, method: init?.method });
        if (url.includes('bootstrap.json')) {
          return jsonRes({ health: { latest_date: '2026-12-21' } });
        }
        return jsonRes({
          workflow_runs: [
            {
              id: 987654,
              event: 'workflow_dispatch',
              status: activeStatus,
              created_at: '2026-12-22T11:15:01Z',
            },
          ],
        });
      },
      logger,
    });

    assert.equal(result.event, 'run_in_progress');
    assert.equal(result.runId, 987654);
    assert.equal(result.runStatus, activeStatus);
    assert.equal(calls.length, 2); // bootstrap + runs GET, NO dispatch POST
  }
});

test('early slot (16:45 IST) dispatches with NSE-only wait_seconds=600 and empty date', async () => {
  const logger = createMemoryLogger();
  const pat = 'ghp_early_secret_xyz';
  let dispatchPayload = null;
  let dispatchHeaders = null;

  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 15), // 11:15 UTC = 16:45 IST
    env: { GITHUB_PAT: pat },
    fetchImpl: async (url, init) => {
      if (url.includes('bootstrap.json')) {
        return jsonRes({ health: { latest_date: '2026-12-21' } });
      }
      if (url.includes('/runs?per_page=10')) {
        // Include a morning manual dispatch before 15:30 IST (should NOT count toward evening cap)
        return jsonRes({
          workflow_runs: [
            {
              id: 101,
              event: 'workflow_dispatch',
              status: 'completed',
              created_at: '2026-12-22T04:38:48Z',
            },
          ],
        });
      }
      if (url.includes('/dispatches')) {
        assert.equal(init.method, 'POST');
        dispatchHeaders = init.headers;
        dispatchPayload = JSON.parse(init.body);
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
    logger,
  });

  assert.equal(result.event, 'dispatched');
  assert.equal(result.allowFallback, false);
  assert.equal(result.waitSeconds, 600);
  assert.equal(result.status, 204);
  assert.deepEqual(dispatchPayload, {
    ref: 'main',
    inputs: {
      date: '',
      force: 'false',
      wait_seconds: '600',
      allow_yfinance_fallback: 'false',
    },
  });
  assert.equal(dispatchHeaders.Authorization, `Bearer ${pat}`);
  // Confirm secret never leaks to logs
  for (const entry of logger.entries) {
    assert.equal(entry.line.includes(pat), false);
    assert.equal(entry.line.includes('Authorization'), false);
  }
});

test('late fallback slot (20:15 IST) dispatches with allow_yfinance_fallback=true and wait_seconds=120', async () => {
  const logger = createMemoryLogger();
  let dispatchPayload = null;

  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 14, 45), // 14:45 UTC = 20:15 IST (>= 14:30 UTC)
    env: { GITHUB_PAT: 'ghp_fallback_token' },
    fetchImpl: async (url, init) => {
      if (url.includes('bootstrap.json')) {
        return jsonRes({ health: { latest_date: '2026-12-21' } });
      }
      if (url.includes('/runs?per_page=10')) {
        // 4 pre-fallback runs earlier today should NOT block the late fallback slot
        return jsonRes({
          workflow_runs: [
            { id: 1, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T11:15:00Z' },
            { id: 2, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T11:45:00Z' },
            { id: 3, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T12:15:00Z' },
            { id: 4, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T12:45:00Z' },
          ],
        });
      }
      if (url.includes('/dispatches')) {
        dispatchPayload = JSON.parse(init.body);
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
    logger,
  });

  assert.equal(result.event, 'dispatched');
  assert.equal(result.allowFallback, true);
  assert.equal(result.waitSeconds, 120);
  assert.deepEqual(dispatchPayload, {
    ref: 'main',
    inputs: {
      date: '',
      force: 'false',
      wait_seconds: '120',
      allow_yfinance_fallback: 'true',
    },
  });
});

test('holiday/retry caps prevent excessive pre-fallback and fallback dispatches', () => {
  const config = resolveConfig({});
  const preRuns = [
    { id: 1, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T11:15:00Z' },
    { id: 2, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T11:45:00Z' },
    { id: 3, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T12:15:00Z' },
    { id: 4, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T12:45:00Z' },
  ];

  // 13:15 UTC (still pre-fallback): capped at 4
  const preCap = evaluateDispatch({
    runs: preRuns,
    todayIst: '2026-12-25',
    utcMinutes: 13 * 60 + 15,
    config,
  });
  assert.equal(preCap.action, 'skip');
  assert.equal(preCap.reason, 'pre_fallback_cap_reached');
  assert.equal(preCap.todayPreFallbackRuns, 4);

  // 15:45 UTC (fallback window) after 2 fallback runs: capped at 2
  const fallbackRuns = [
    ...preRuns,
    { id: 5, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T14:45:00Z' },
    { id: 6, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-25T15:15:00Z' },
  ];
  const fbCap = evaluateDispatch({
    runs: fallbackRuns,
    todayIst: '2026-12-25',
    utcMinutes: 15 * 60 + 45,
    config,
  });
  assert.equal(fbCap.action, 'skip');
  assert.equal(fbCap.reason, 'fallback_cap_reached');
  assert.equal(fbCap.todayFallbackRuns, 2);
});

test('bootstrap.json 500 error logs warning and falls through cleanly to GitHub check + dispatch', async () => {
  const logger = createMemoryLogger();
  let dispatched = false;

  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 15),
    env: { GITHUB_PAT: 'ghp_boot500_token' },
    fetchImpl: async (url) => {
      if (url.includes('bootstrap.json')) {
        return new Response('Internal Server Error', { status: 500 });
      }
      if (url.includes('/runs?per_page=10')) {
        return jsonRes({ workflow_runs: [] });
      }
      if (url.includes('/dispatches')) {
        dispatched = true;
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
    logger,
  });

  assert.equal(dispatched, true);
  assert.equal(result.event, 'dispatched');
  assert.ok(logger.entries.some((e) => e.parsed.event === 'bootstrap_check_failed' && e.parsed.status === 500));
});

test('GitHub API 401/403/500 errors log structured errors without leaking PAT', async () => {
  const pat = 'ghp_top_secret_never_log_me';

  for (const status of [401, 403, 500]) {
    const logger = createMemoryLogger();
    const resRunsErr = await runScheduledCheck({
      scheduledTime: Date.UTC(2026, 11, 22, 11, 15),
      env: { GITHUB_PAT: pat },
      fetchImpl: async (url) => {
        if (url.includes('bootstrap.json')) {
          return jsonRes({ health: { latest_date: '2026-12-21' } });
        }
        return jsonRes({ message: 'Bad credentials or server error' }, status);
      },
      logger,
    });
    assert.equal(resRunsErr.event, 'github_runs_error');
    assert.equal(resRunsErr.status, status);
    for (const entry of logger.entries) {
      assert.equal(entry.line.includes(pat), false);
    }
  }

  // Also test 403 on POST /dispatches
  const logger2 = createMemoryLogger();
  const resDispatchErr = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 15),
    env: { GITHUB_PAT: pat },
    fetchImpl: async (url) => {
      if (url.includes('bootstrap.json')) {
        return jsonRes({ health: { latest_date: '2026-12-21' } });
      }
      if (url.includes('/runs?per_page=10')) {
        return jsonRes({ workflow_runs: [] });
      }
      return jsonRes({ message: 'Resource not accessible by personal access token' }, 403);
    },
    logger: logger2,
  });
  assert.equal(resDispatchErr.event, 'dispatch_failed');
  assert.equal(resDispatchErr.status, 403);
  for (const entry of logger2.entries) {
    assert.equal(entry.line.includes(pat), false);
  }
});

test('fetch() exposes read-only health on GET / and /health, 405 on POST, 404 on unknown paths, zero secret leak', async () => {
  const pat = 'ghp_health_secret_do_not_expose';
  const env = { GITHUB_PAT: pat };

  for (const path of ['/', '/health']) {
    const res = await worker.fetch(new Request(`https://example.workers.dev${path}`), env, {});
    assert.equal(res.status, 200);
    const text = await res.text();
    assert.equal(text.includes(pat), false);
    const data = JSON.parse(text);
    assert.deepEqual(data, {
      ok: true,
      worker: 'nse-rl-bhavcopy-cron',
      repo: 'katic5/nse_rl',
      workflow: 'deploy-pages.yml',
      cron: '15,45 11-15 * * 1-5',
      configured: true,
    });
  }

  // Missing PAT reports configured: false
  const unconf = await worker.fetch(new Request('https://example.workers.dev/health'), {}, {});
  assert.equal(unconf.status, 200);
  assert.equal((await unconf.json()).configured, false);

  // POST / returns 405 Method Not Allowed
  const postRes = await worker.fetch(
    new Request('https://example.workers.dev/', { method: 'POST' }),
    env,
    {},
  );
  assert.equal(postRes.status, 405);
  assert.equal(postRes.headers.get('Allow'), 'GET');

  // Unknown path returns 404
  const notFound = await worker.fetch(
    new Request('https://example.workers.dev/trigger'),
    env,
    {},
  );
  assert.equal(notFound.status, 404);
});

test('overnight 01:00 IST dispatch does not consume evening fallback cap', () => {
  const config = resolveConfig({});
  // 2026-12-22T19:30:00Z = 2026-12-23 01:00 IST (pre-market early morning on Dec 23 IST)
  const decision = evaluateDispatch({
    runs: [
      { id: 10, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T19:30:00Z' },
      { id: 11, event: 'workflow_dispatch', status: 'completed', created_at: '2026-12-22T20:00:00Z' },
    ],
    todayIst: '2026-12-23',
    utcMinutes: 14 * 60 + 45,
    istMinutes: 20 * 60 + 15,
    config,
  });

  assert.equal(decision.action, 'dispatch');
  assert.equal(decision.allowFallback, true);
  assert.equal(decision.todayFallbackRuns, 0);
});

test('oversized bootstrap.json (>512 KB) is rejected safely and falls through to GitHub', async () => {
  const logger = createMemoryLogger();
  let dispatched = false;
  const hugeBody = JSON.stringify({ pad: 'x'.repeat(600 * 1024) });

  const result = await runScheduledCheck({
    scheduledTime: Date.UTC(2026, 11, 22, 11, 15),
    env: { GITHUB_PAT: 'ghp_oversize_test' },
    fetchImpl: async (url) => {
      if (url.includes('bootstrap.json')) {
        return new Response(hugeBody, {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.includes('/runs?per_page=10')) {
        return jsonRes({ workflow_runs: [] });
      }
      if (url.includes('/dispatches')) {
        dispatched = true;
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
    logger,
  });

  assert.equal(dispatched, true);
  assert.equal(result.event, 'dispatched');
  assert.ok(logger.entries.some((e) => e.parsed.event === 'bootstrap_check_error'));
});

test('default export scheduled() handler executes cleanly', async () => {
  const originalFetch = globalThis.fetch;
  const originalLog = console.log;
  const logs = [];
  globalThis.fetch = async () => jsonRes({ health: { latest_date: '2026-12-22' } });
  console.log = (line) => logs.push(line);
  try {
    await worker.scheduled(
      { scheduledTime: Date.UTC(2026, 11, 22, 11, 15), cron: '15,45 11-15 * * 1-5' },
      { GITHUB_PAT: 'ghp_test_sched' },
      {},
    );
  } finally {
    globalThis.fetch = originalFetch;
    console.log = originalLog;
  }
  assert.equal(logs.length, 1);
  assert.equal(JSON.parse(logs[0]).event, 'already_synced');
});
