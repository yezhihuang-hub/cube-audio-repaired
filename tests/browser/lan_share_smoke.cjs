"use strict";

const path = require("path");
const { chromium } = require("playwright");

const baseUrl = process.env.LAN_PRODUCT_BASE_URL;
const accessCode = process.env.LAN_PRODUCT_ACCESS_CODE;
const projectRoot = path.resolve(__dirname, "..", "..");
const screenshotDir = path.join(projectRoot, "output", "playwright");
const sampleAudio = path.join(projectRoot, "src", "audio", "_assets", "asr_example.wav");

function check(condition, message) {
  if (!condition) throw new Error(message);
}

if (!baseUrl || !accessCode) {
  throw new Error("LAN_PRODUCT_BASE_URL and LAN_PRODUCT_ACCESS_CODE are required");
}

let activeBrowser = null;

(async () => {
  const browser = await chromium.launch({ headless: true, channel: "chrome" });
  activeBrowser = browser;
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => consoleErrors.push(error.message));

  await page.goto(`${baseUrl.replace(/\/$/, "")}/`, { waitUntil: "networkidle" });
  check(await page.locator("#lan-access-panel:not(.hidden)").count(), "LAN access panel is not visible");
  check(await page.locator("#lan-security-notice:not(.hidden)").count(), "HTTP microphone notice is not visible");
  check(await page.locator("#live-toggle:disabled").count(), "remote HTTP live microphone was not disabled");
  check(await page.locator("#enroll-record-button:disabled").count(), "remote HTTP enrollment recorder was not disabled");
  check(!page.url().includes(accessCode), "access code leaked into the URL");

  await page.locator("#lan-access-code").fill(accessCode);
  await page.locator('#lan-access-form button[type="submit"]').click();
  await page.waitForFunction(
    () => document.querySelector("#service-status span")?.textContent?.includes("共享服务就绪"),
    null,
    { timeout: 30000 },
  );
  const storage = await page.evaluate(() => ({
    session: sessionStorage.getItem("cubeLanAccessCode"),
    local: localStorage.getItem("cubeLanAccessCode"),
  }));
  check(storage.session === accessCode, "access code was not kept in sessionStorage");
  check(storage.local === null, "access code was persisted in localStorage");

  await page.locator('[data-view="combined"]').click();
  await page.locator("#combined-file").setInputFiles(sampleAudio);
  await page.locator('#combined-form button[type="submit"]').click();
  await page.waitForFunction(
    () => !document.querySelector("#combined-summary")?.textContent?.includes("正在分析"),
    null,
    { timeout: 180000 },
  );
  const combinedSegments = await page.locator("#combined-result .segment").count();
  check(combinedSegments > 0, "LAN combined recognition rendered no transcript segment");
  await page.waitForFunction(() => !document.querySelector(".toast"), null, { timeout: 10000 });

  await page.screenshot({
    path: path.join(screenshotDir, "lan-share-http.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(350);
  check(await page.locator("#lan-access-panel:not(.hidden)").count(), "mobile LAN access panel is not visible");
  check(!(await page.locator(".sidebar.open").count()), "mobile sidebar unexpectedly remained open");
  const hasHorizontalOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
  );
  check(!hasHorizontalOverflow, "mobile LAN layout has horizontal overflow");
  await page.screenshot({
    path: path.join(screenshotDir, "lan-share-http-mobile.png"),
    fullPage: true,
  });
  // The page intentionally probes protected APIs before the visitor has
  // entered a code; Chromium reports those expected 401 fetches as resource
  // errors. Everything else must remain clean.
  const unexpectedConsoleErrors = consoleErrors.filter(
    (message) => !message.includes("401 (Unauthorized)"),
  );
  check(
    unexpectedConsoleErrors.length === 0,
    `unexpected browser console errors: ${unexpectedConsoleErrors.join(" | ")}`,
  );

  console.log(JSON.stringify({
    status: "passed",
    baseUrl,
    accessPanel: true,
    accessCodeLocation: "sessionStorage-only",
    remoteHttpMicrophoneBlocked: true,
    mobileLayout: "passed",
    combinedSegments,
    expectedUnauthorizedConsoleErrors: consoleErrors.length - unexpectedConsoleErrors.length,
    unexpectedConsoleErrors,
  }));
  await browser.close();
  activeBrowser = null;
})().catch(async (error) => {
  if (activeBrowser) await activeBrowser.close().catch(() => {});
  console.error(error.stack || String(error));
  process.exitCode = 1;
});
