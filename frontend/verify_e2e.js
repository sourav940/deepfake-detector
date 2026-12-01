const puppeteer = require("puppeteer-core");
const path = require("path");
const fs = require("fs");

async function run() {
  console.log("[E2E] Launching Chrome via puppeteer-core...");
  const browser = await puppeteer.launch({
    executablePath: "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    headless: "new",
    args: ["--no-sandbox", "--disable-setuid-sandbox", "--window-size=1280,1000"],
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 1000 });

  console.log("[E2E] Navigating to http://localhost:3000...");
  await page.goto("http://localhost:3000", { waitUntil: "networkidle0", timeout: 30000 });

  // Locate the file input
  const fileInput = await page.$('input[type="file"]');
  if (!fileInput) {
    throw new Error("Could not find file input element on page");
  }

  const testVideoPath = "C:\\Users\\HP\\Documents\\deepfake-detector\\backend\\eval_data\\fake\\sdfvd\\vs1.mp4";
  console.log(`[E2E] Uploading test video: ${testVideoPath}`);
  await fileInput.uploadFile(testVideoPath);

  await new Promise((r) => setTimeout(r, 1000));

  console.log("[E2E] Finding 'Start Deepfake Analysis' button...");
  const buttons = await page.$$("button");
  let analyzeBtn = null;
  for (const b of buttons) {
    const text = await page.evaluate((el) => el.textContent, b);
    if (text && text.includes("Start Deepfake Analysis")) {
      analyzeBtn = b;
      break;
    }
  }

  if (!analyzeBtn) {
    throw new Error("Could not find 'Start Deepfake Analysis' button");
  }

  console.log("[E2E] Clicking 'Start Deepfake Analysis'...");
  await analyzeBtn.click();

  // Wait for analyzing state
  console.log("[E2E] Waiting for analyzing view...");
  await page.waitForFunction(
    () => document.body.innerText.includes("INSPECTION IN FLIGHT"),
    { timeout: 10000 }
  );
  console.log("[E2E] In-flight state confirmed. Now awaiting pipeline completion (typically ~30-40s)...");

  // Wait strictly for FINAL VERDICT or ERROR OCCURRED
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("FINAL VERDICT") ||
      document.body.innerText.includes("ERROR OCCURRED"),
    { timeout: 120000, polling: 1000 }
  );

  console.log("[E2E] Pipeline finished! Waiting 2s for UI animation stabilization...");
  await new Promise((r) => setTimeout(r, 2000));

  const resultScreenshot = path.join(__dirname, "verify_result.png");
  await page.screenshot({ path: resultScreenshot, fullPage: true });
  console.log(`[E2E] Full dashboard screenshot saved to ${resultScreenshot}`);

  // Extract structured values
  const extracted = await page.evaluate(() => {
    const bodyText = document.body.innerText;
    return {
      title: document.title,
      fullBody: bodyText,
    };
  });

  console.log("\n=======================================================");
  console.log("            REAL E2E DASHBOARD RENDER OUTPUT           ");
  console.log("=======================================================\n");
  console.log(extracted.fullBody);

  await browser.close();
}

run().catch((err) => {
  console.error("[E2E ERROR]:", err);
  process.exit(1);
});
