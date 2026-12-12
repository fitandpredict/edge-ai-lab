// Film the Mirage demo UI frame by frame (perfectly smooth: the page's clock is set per frame).
//   node demo_ui/capture_ui.mjs <mode> <out.mp4> [--draft] [--from 0] [--to 999]
//   node demo_ui/capture_ui.mjs <mode> <out_dir> --stills 3.2,7.5,...     PNG stills at those times
// Serve demo_ui/ first (python3 -m http.server 8767 -d demo_ui) or set UI_URL.
// Needs: npm i puppeteer-core, Google Chrome, ffmpeg.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const puppeteer = require("puppeteer-core");

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const [mode, out] = args.filter((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--")));
const draft = args.includes("--draft"), stills = opt("--stills", null);
const fps = 30, W = draft ? 960 : 1920, H = draft ? 540 : 1080;
const base = process.env.UI_URL || "http://localhost:8767/";
const url = base + (base.includes("?") ? "&" : "?") + `mode=${mode}&capture=1`;

const browser = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: "new", args: ["--hide-scrollbars"], defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: W / 1920 } });
const page = await browser.newPage();
await page.goto(url, { waitUntil: "networkidle0" });
await page.waitForFunction("window.ready && window.ready()", { timeout: 30000 });
const dur = await page.evaluate("window.DURATION");
const shot = async (t) => { await page.evaluate((t) => window.seek(t), t); return page.screenshot({ type: "png" }); };

if (stills) {
  mkdirSync(out, { recursive: true });
  for (const t of stills.split(",").map(Number)) writeFileSync(`${out}/${mode}_${t.toFixed(2)}.png`, await shot(t));
  console.log(`stills -> ${out} (duration ${dur.toFixed(1)} s)`);
} else {
  const from = +opt("--from", 0), to = Math.min(+opt("--to", dur + 0.5), dur + 0.5);
  const ff = spawn("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", String(fps),
    "-c:v", "png", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", draft ? "26" : "16", out], { stdio: ["pipe", "inherit", "inherit"] });
  const n = Math.round((to - from) * fps);
  for (let i = 0; i < n; i++) {
    const png = await shot(from + i / fps);
    if (!ff.stdin.write(png)) await new Promise((r) => ff.stdin.once("drain", r));
    if (i % 300 === 0) console.log(`${mode}: ${(i / fps).toFixed(0)} / ${(n / fps).toFixed(0)} s`);
  }
  ff.stdin.end(); await new Promise((r) => ff.on("close", r));
  console.log(`${out}: ${(n / fps).toFixed(1)} s`);
}
await browser.close();
