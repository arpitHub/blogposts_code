// Usage: node render.js preview t1 t2 ...   |   node render.js video out.mp4 [workers]
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');
const FPS = 30;
const url = 'file://' + path.resolve(__dirname, 'reel.html');
async function openPage(browser) {
  const page = await browser.newPage({ viewport: { width: 1080, height: 1920 } });
  page.on('pageerror', e => console.error('PAGEERROR', e.message));
  await page.goto(url); await page.evaluate(() => window.ready);
  return page;
}
async function frame(page, t) {
  await page.evaluate(t => window.renderAt(t), t);
  return page.locator('canvas').screenshot({ type: 'jpeg', quality: 93 });
}
(async () => {
  const [mode, ...args] = process.argv.slice(2);
  const browser = await chromium.launch({ args: ['--disable-gpu-vsync'] });
  if (mode === 'preview') {
    const page = await openPage(browser);
    for (const t of args) { const b = await frame(page, +t); require('fs').writeFileSync(`build/prev_${t}.jpg`, b); }
  } else {
    const out = args[0], workers = +(args[1] || 4);
    const page0 = await openPage(browser);
    const dur = await page0.evaluate(() => window.DURATION);
    const total = Math.ceil(dur * FPS);
    console.log('frames', total, 'duration', dur);
    const per = Math.ceil(total / workers);
    await Promise.all([...Array(workers)].map(async (_, w) => {
      const page = w === 0 ? page0 : await openPage(browser);
      const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(FPS), `build/seg_${w}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
      for (let f = w * per; f < Math.min(total, (w + 1) * per); f++) {
        const b = await frame(page, f / FPS);
        if (!ff.stdin.write(b)) await new Promise(r => ff.stdin.once('drain', r));
        if (f % 150 === 0) console.log('worker', w, 'frame', f);
      }
      ff.stdin.end(); await new Promise(r => ff.on('close', r));
    }));
    require('fs').writeFileSync('build/segs.txt', [...Array(workers)].map((_, w) => `file 'seg_${w}.mp4'`).join('\n'));
  }
  await browser.close();
})();
