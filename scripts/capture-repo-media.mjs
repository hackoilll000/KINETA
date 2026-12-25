#!/usr/bin/env node
/**
 * Automated Studio Screenshot Capture Pipeline for KINETA.
 * Captures Desktop (1440x900) and Mobile (390x844) screenshots of KINETA Studio
 * into assets/screenshots/ using Playwright if installed.
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const OUT_DIR = path.resolve(process.cwd(), 'assets/screenshots');
fs.mkdirSync(OUT_DIR, { recursive: true });

async function waitForServer(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // Wait for Vite boot
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function main() {
  let chromium;
  try {
    const pw = await import('playwright');
    chromium = pw.chromium;
  } catch {
    console.error(
      '[kineta] Playwright is not installed. Install with `npm i -D playwright && npx playwright install chromium` to capture PNG screenshots.'
    );
    process.exit(1);
  }

  const devProc = spawn('npm', ['run', 'dev'], {
    stdio: 'ignore',
    detached: false,
  });

  const url = 'http://127.0.0.1:3000';
  try {
    await waitForServer(url);
    const browser = await chromium.launch();

    const desktopPage = await browser.newPage({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 2,
    });
    await desktopPage.goto(url, { waitUntil: 'networkidle' });
    await desktopPage.waitForTimeout(800);
    await desktopPage.screenshot({
      path: path.join(OUT_DIR, 'studio-desktop.png'),
    });

    const mobilePage = await browser.newPage({
      viewport: { width: 390, height: 844 },
      deviceScaleFactor: 2,
    });
    await mobilePage.goto(url, { waitUntil: 'networkidle' });
    await mobilePage.waitForTimeout(800);
    await mobilePage.screenshot({
      path: path.join(OUT_DIR, 'studio-mobile.png'),
    });

    await browser.close();
    console.log('[kineta] Captured assets/screenshots/studio-desktop.png & studio-mobile.png');
  } finally {
    devProc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
