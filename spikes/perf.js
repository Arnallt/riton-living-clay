// @ts-nocheck — a Playwright snippet, not part of the site
// Playwright perf harness for the living-clay page (run via browser_run_code_unsafe with this file).
// Measures: transfer bytes, frame times while wheel-scrolling, long tasks, clay draws/sec when idle,
// and that the idle beat stops. Uses CDP for CPU throttling (4x as a rough mid-range phone proxy).
async (page) => {
  const URL = 'http://127.0.0.1:4323/';
  const res = {};
  await page.addInitScript(() => {
    window.__draws = 0;
    const d = CanvasRenderingContext2D.prototype.drawImage;
    CanvasRenderingContext2D.prototype.drawImage = function (...a) { window.__draws++; return d.apply(this, a); };
    window.__long = [];
    new PerformanceObserver((l) => l.getEntries().forEach((e) => window.__long.push(Math.round(e.duration)))).observe({ type: 'longtask', buffered: true });
  });
  const cdp = await page.context().newCDPSession(page);
  for (const [label, vw, vh, rate] of [['desktop-1440', 1440, 900, 1], ['phone-390-cpu4x', 390, 844, 4]]) {
    await cdp.send('Emulation.setCPUThrottlingRate', { rate });
    await page.setViewportSize({ width: vw, height: vh });
    await page.goto(URL, { waitUntil: 'load' });
    await page.waitForTimeout(2500);
    const lcp = await page.evaluate(() => new Promise((r) => new PerformanceObserver((l) => { const e = l.getEntries(); r(Math.round(e[e.length - 1].startTime)); }).observe({ type: 'largest-contentful-paint', buffered: true })));
    // frame times while scrolling the whole film with the wheel
    await page.evaluate(() => { window.__ft = []; let t = performance.now(); const f = (n) => { window.__ft.push(n - t); t = n; if (!window.__stop) requestAnimationFrame(f); }; requestAnimationFrame(f); });
    await page.mouse.move(vw / 2, vh / 2);
    const H = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
    for (let y = 0; y < H; y += 120) { await page.mouse.wheel(0, 120); await page.waitForTimeout(40); }
    await page.waitForTimeout(1500);
    const scroll = await page.evaluate(() => { window.__stop = true; const ft = window.__ft.slice(1); ft.sort((a, b) => a - b);
      return { frames: ft.length, p50: +ft[Math.floor(ft.length * 0.5)].toFixed(1), p95: +ft[Math.floor(ft.length * 0.95)].toFixed(1), over50ms: ft.filter((x) => x > 50).length }; });
    // idle: scroll to chapter IV's held pose, then count clay draws for 10 s without touching
    await page.evaluate(() => document.querySelector('#pattern-title').scrollIntoView({ block: 'center' }));
    await page.waitForTimeout(2500);
    const d0 = await page.evaluate(() => window.__draws);
    await page.waitForTimeout(10000);
    const idleDraws = (await page.evaluate(() => window.__draws)) - d0;
    const bytes = await page.evaluate(() => performance.getEntriesByType('resource').reduce((s, e) => s + (e.transferSize || e.encodedBodySize || 0), 0) + (performance.getEntriesByType('navigation')[0].transferSize || 0));
    const filmReqs = await page.evaluate(() => performance.getEntriesByType('resource').filter((e) => e.name.includes('/film/')).length);
    const long = await page.evaluate(() => window.__long);
    res[label] = { lcp, scroll, idleDrawsPer10s: idleDraws, bytesKB: Math.round(bytes / 1024), filmRequests: filmReqs, longTasks: long };
  }
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
  // rest: after 45 s untouched the beat should stop
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(URL, { waitUntil: 'load' });
  await page.waitForTimeout(47000);
  const r0 = await page.evaluate(() => window.__draws);
  await page.waitForTimeout(6000);
  res.drawsAfterRest6s = (await page.evaluate(() => window.__draws)) - r0;
  return res;
}
