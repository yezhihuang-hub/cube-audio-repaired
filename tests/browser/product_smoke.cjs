"use strict";

const path = require("path");
const { chromium } = require("playwright");

const baseUrl = process.env.PRODUCT_BASE_URL || "http://127.0.0.1:18088";
const projectRoot = path.resolve(__dirname, "..", "..");
const screenshotDir = path.join(projectRoot, "output", "playwright");
const sampleAudio = path.join(projectRoot, "src", "audio", "_assets", "asr_example.wav");

function check(condition, message) {
  if (!condition) throw new Error(message);
}

let activeBrowser = null;

(async () => {
  const browser = await chromium.launch({
    headless: true,
    channel: "chrome",
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
      `--use-file-for-fake-audio-capture=${sampleAudio}`,
    ],
  });
  activeBrowser = browser;
  const context = await browser.newContext({
    viewport: { width: 1440, height: 960 },
    permissions: ["microphone"],
  });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => consoleErrors.push(error.message));

  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
  check(await page.locator("text=声迹工作台").count(), "product brand is missing");
  for (const view of ["enroll", "voiceprint", "asr", "combined", "live"]) {
    check(await page.locator(`[data-view="${view}"]`).count(), `missing navigation: ${view}`);
    await page.locator(`[data-view="${view}"]`).click();
    check(
      await page.locator(`[data-panel="${view}"].active`).count(),
      `panel did not activate: ${view}`,
    );
  }
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(screenshotDir, "product-desktop.png"), fullPage: true });

  // Exercise the real file-composition endpoint through the product form.
  await page.locator('[data-view="combined"]').click();
  await page.locator("#combined-file").setInputFiles(sampleAudio);
  await page.locator('#combined-form button[type="submit"]').click();
  await page.waitForFunction(
    () => !document.querySelector("#combined-summary").textContent.includes("正在分析"),
    null,
    { timeout: 180000 },
  );
  check(
    await page.locator("#combined-result .segment").count(),
    "combined recognition rendered no transcript segment",
  );
  await page.screenshot({ path: path.join(screenshotDir, "combined-result.png"), fullPage: true });

  // Chrome's fake microphone plays the real project WAV through the actual
  // WebAudio -> PCM16 -> Uvicorn WebSocket -> model -> DOM path.
  await page.locator('[data-view="live"]').click();
  await page.locator("#live-toggle").click();
  await page.waitForFunction(() => document.querySelector("#live-toggle").classList.contains("active"), null, { timeout: 15000 });
  await page.locator("#live-result .segment").waitFor({ state: "visible", timeout: 45000 });
  const liveText = await page.locator("#live-result").innerText();
  check(
    liveText.includes("欢迎大家来体验") && liveText.trim().length > 8,
    `live speaker transcript was not appended: ${liveText}`,
  );
  await page.locator(".live-head h1").click();
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => !document.querySelector("#live-toggle").classList.contains("active"));
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(screenshotDir, "live-transcript.png"), fullPage: true });

  // Narrow-screen navigation remains usable.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator("#menu-button").click();
  check(await page.locator(".sidebar.open").count(), "mobile menu did not open");
  await page.locator('[data-view="enroll"]').click();
  check(await page.locator('[data-panel="enroll"].active').count(), "mobile navigation failed");
  await page.waitForFunction(() => !document.querySelector(".sidebar").classList.contains("open"));
  await page.waitForFunction(() => !document.querySelector(".toast"));
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(screenshotDir, "product-mobile.png"), fullPage: true });

  check(consoleErrors.length === 0, `browser console errors: ${consoleErrors.join(" | ")}`);
  console.log(JSON.stringify({
    status: "passed",
    baseUrl,
    combinedSegments: await page.locator("#combined-result .segment").count(),
    liveSegments: await page.locator("#live-result .segment").count(),
    consoleErrors,
  }));
  await browser.close();
  activeBrowser = null;
})().catch(async (error) => {
  if (activeBrowser) await activeBrowser.close().catch(() => {});
  console.error(error.stack || String(error));
  process.exitCode = 1;
});
