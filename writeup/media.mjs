// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// Screenshots and the cover image for the Kaggle Writeup: node writeup/media.mjs (serves docs/ itself).
// Every screen shows the demo's synthetic pets only.
import { createServer } from "node:http";
import { readFile, mkdir } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { chromium, devices } from "playwright";

const ROOT = new URL("..", import.meta.url).pathname;
const OUT = join(ROOT, "writeup", "media");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };

const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^\/+/, "");
  const file = join(ROOT, path.startsWith("writeup/") ? path : join("docs", path || "index.html"));
  if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
  try {
    res.writeHead(200, { "content-type": TYPES[extname(file)] || "application/octet-stream" }).end(await readFile(file));
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const base = `http://127.0.0.1:${server.address().port}`;
await mkdir(OUT, { recursive: true });
const browser = await chromium.launch(process.env.PW_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PW_CHROMIUM_EXECUTABLE } : {});

async function open(opts) {
  const ctx = await browser.newContext(opts);
  const page = await ctx.newPage();
  await page.clock.install({ time: new Date("2026-12-16T02:00:00Z") });
  await page.goto(`${base}/index.html`);
  await page.locator("#tags > li").first().waitFor();
  await page.locator("#guard-card dd").first().waitFor();
  await page.evaluate(() => document.fonts.ready);
  return { ctx, page };
}
const card = (page, name) => page.locator("#tags > li").filter({ has: page.getByRole("heading", { name, exact: true }) });

try {
  // Desktop: hero, feed, facts, sponsoring, a held sponsorship, the rescuer checker.
  let { ctx, page } = await open({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 });
  await page.screenshot({ path: join(OUT, "hero.png") });
  await page.locator("#feed").screenshot({ path: join(OUT, "feed.png") });
  await page.locator("#how .facts").screenshot({ path: join(OUT, "facts.png") });

  await page.setViewportSize({ width: 1280, height: 1600 }); // tall enough for the whole checkout dialog
  const name = await page.locator("#tags > li h3").first().textContent();
  await card(page, name).getByRole("button", { name: `Sponsor ${name}` }).click();
  const dialog = page.locator("#pet-dialog");
  await dialog.getByLabel("Email for the receipt").fill("aisha@example.com");
  await page.clock.fastForward(20_000);
  await dialog.getByRole("button", { name: /^Sponsor \d+ days for RM/ }).click();
  await dialog.getByRole("status").filter({ hasText: "Sponsored in test mode" }).waitFor();
  await page.waitForTimeout(1200); // let the newly covered days settle
  await dialog.screenshot({ path: join(OUT, "sponsored.png") });
  await dialog.getByRole("button", { name: "Close" }).click();

  await page.locator(".segmented label", { hasText: "Cats" }).click();
  const cats = (await page.locator("#tags > li h3").allTextContents()).slice(0, 5);
  for (let i = 0; i < cats.length; i++) {
    await card(page, cats[i]).getByRole("button", { name: `Sponsor ${cats[i]}` }).click();
    await dialog.getByLabel("Email for the receipt").fill(`buyer${i}@example.com`);
    await page.clock.fastForward(3_000);
    await dialog.getByRole("button", { name: /^Sponsor \d+ days for RM/ }).click();
    const status = dialog.getByRole("status");
    await status.filter({ hasText: /Sponsored in test mode|Held for review/ }).waitFor();
    if ((await status.textContent()).startsWith("Held for review")) {
      await dialog.screenshot({ path: join(OUT, "held.png") });
      break;
    }
    await dialog.getByRole("button", { name: "Close" }).click();
    await page.clock.fastForward(8_000);
  }
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 1280, height: 800 });
  const form = page.locator("#listing");
  await form.getByLabel("Photos").fill("1");
  await form.getByLabel("Age in months").fill("30");
  await page.locator("#listing-result .tips li").first().waitFor();
  await page.locator("#rescuers").screenshot({ path: join(OUT, "checker.png") });
  await ctx.close();

  // Phone: the feed as most sponsors will see it.
  ({ ctx, page } = await open({ ...devices["Pixel 7"] }));
  await page.locator("#feed").scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(OUT, "phone-feed.png") });
  await ctx.close();

  // Cover.
  const cover = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  await cover.goto(`${base}/writeup/cover.html`);
  await cover.evaluate(() => document.fonts.ready);
  await cover.screenshot({ path: join(OUT, "cover.png") });
  console.log(`wrote screenshots and cover to ${OUT}`);
} finally {
  await browser.close();
  server.close();
}
