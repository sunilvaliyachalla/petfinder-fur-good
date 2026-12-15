// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// End-to-end tests of the static site in docs/, on a desktop and a phone viewport.
// Every test records a video (test-results/<test>/video.webm).
import { defineConfig, devices } from "@playwright/test";

const PORT = Number(process.env.E2E_PORT || 8765);

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    video: "on",
    trace: "retain-on-failure",
    launchOptions: process.env.PW_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PW_CHROMIUM_EXECUTABLE } : {},
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 860 } } },
    { name: "phone", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: `python3 -m http.server ${PORT} --bind 127.0.0.1 --directory docs`,
    url: `http://127.0.0.1:${PORT}/index.html`,
    reuseExistingServer: false,
    timeout: 20_000,
    stdout: "ignore",
    stderr: "ignore",
  },
});
