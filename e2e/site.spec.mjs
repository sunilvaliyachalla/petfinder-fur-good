// Copyright 2026 Sunil Valiyachalla
// SPDX-License-Identifier: Apache-2.0
// The sponsor and rescuer journeys, the free checks and the donation guard, in a real browser.
// The page clock is fake, so "time to fill the form" and gaps between tries are exact.
import { test, expect } from "@playwright/test";

const beat = (page, ms = 600) => page.waitForTimeout(ms); // so the videos can be followed

async function start(page) {
  await page.clock.install({ time: new Date("2026-12-16T02:00:00Z") });
  await page.goto("/index.html");
  await expect(page.locator("#tags > li")).toHaveCount(12);
}

const card = (page, name) => page.locator("#tags > li").filter({ has: page.getByRole("heading", { name, exact: true }) });

async function covered(page, name) {
  const text = await card(page, name).locator(".goal").textContent();
  return Number(/(\d+) of \d+ days covered/.exec(text)[1]);
}

async function openPet(page, name) {
  await card(page, name).getByRole("button", { name: `Sponsor ${name}` }).click();
  const dialog = page.locator("#pet-dialog");
  await expect(dialog.getByRole("heading", { name, exact: true })).toBeVisible();
  return dialog;
}

async function pay(dialog) {
  await dialog.getByRole("button", { name: /^Sponsor \d+ days for RM/ }).click();
}

test("feed ranks waiting pets and can show every pet", async ({ page }) => {
  await start(page);
  await beat(page);
  await page.getByRole("button", { name: "Show all 36 pets" }).click();
  await expect(page.locator("#tags > li")).toHaveCount(36);
  await beat(page);
  await page.locator(".segmented label", { hasText: "Cats" }).click();
  const cats = await page.locator("#tags > li").count();
  expect(cats).toBeGreaterThan(0);
  expect(cats).toBeLessThan(36);
  await page.locator("#sort").selectOption("name");
  const names = await page.locator("#tags > li h3").allTextContents();
  expect(names).toEqual([...names].sort((a, b) => a.localeCompare(b)));
  await beat(page);
});

test("model cards and costs show measured numbers", async ({ page }) => {
  await start(page);
  const model = page.locator("#model-card dd");
  await expect(model).toHaveCount(4);
  await expect(model.filter({ hasText: "n/a" })).toHaveCount(0);
  const guard = page.locator("#guard-card dd");
  await expect(guard).toHaveCount(2);
  await expect(guard.nth(0)).toHaveText(/^\d+(\.\d)?%$/);
  await expect(guard.nth(1)).toHaveText(/^\d+(\.\d)?%$/);
  const costs = page.locator("#costs tbody tr");
  await expect(costs).toHaveCount(4);
  await expect(costs.nth(0)).toContainText(/downloads \d+(\.\d)? KB/);
  await expect(costs.nth(3)).toContainText(/reaches the shelter/);
  await expect(page.locator("#costs-sources a")).toHaveCount(4);
  await page.locator("#guard-card").scrollIntoViewIfNeeded();
  await beat(page, 1200);
});

test("a sponsor covers a pet's days in test mode", async ({ page }) => {
  await start(page);
  const name = await page.locator("#tags > li h3").first().textContent();
  const before = await covered(page, name);
  const dialog = await openPet(page, name);
  await beat(page);
  await dialog.getByLabel("Email for the receipt").fill("aisha@example.com");
  await page.clock.fastForward(20_000); // a person reading and typing
  await pay(dialog);
  await expect(dialog.getByRole("status")).toContainText("Sponsored in test mode");
  await expect(dialog.getByRole("status")).toContainText("No money moved");
  await beat(page, 1200);
  await dialog.getByRole("button", { name: "Close" }).click();
  await expect.poll(() => covered(page, name)).toBeGreaterThan(before);
  await card(page, name).scrollIntoViewIfNeeded();
  await beat(page);
});

test("free checks stop a form filled too fast, a bad email and the honeypot", async ({ page }) => {
  await start(page);
  const name = await page.locator("#tags > li h3").first().textContent();
  const dialog = await openPet(page, name);
  const status = dialog.getByRole("status");
  await dialog.getByLabel("Email for the receipt").fill("quick@example.com");
  await pay(dialog);
  await expect(status).toContainText("quicker than a person");
  await beat(page);
  await page.clock.fastForward(5_000);
  await dialog.getByLabel("Email for the receipt").fill("name@");
  await pay(dialog);
  await expect(status).toContainText("Enter an email address");
  await beat(page);
  await dialog.getByLabel("Email for the receipt").fill("name@example.com");
  await dialog.locator('input[name="website"]').evaluate((el) => { el.value = "https://spam.example"; });
  await pay(dialog);
  await expect(status).toContainText("could not be accepted");
  await beat(page);
  await dialog.getByRole("button", { name: "Close" }).click();
  expect(await covered(page, name)).toBe(0);
});

test("the guard holds a stolen-card test burst for review", async ({ page }) => {
  await start(page);
  await page.locator(".segmented label", { hasText: "Cats" }).click(); // the same small amount each time
  const names = (await page.locator("#tags > li h3").allTextContents()).slice(0, 5);
  let held = -1;
  for (let i = 0; i < names.length && held < 0; i++) {
    const before = await covered(page, names[i]);
    const dialog = await openPet(page, names[i]);
    await dialog.getByLabel("Email for the receipt").fill(`buyer${i}@example.com`);
    await page.clock.fastForward(3_000); // a script waiting just past the fill-time check
    await pay(dialog);
    const status = dialog.getByRole("status");
    await expect(status).toContainText(/Sponsored in test mode|Held for review/);
    if ((await status.textContent()).startsWith("Held for review")) {
      held = i;
      await expect(status).toContainText("nothing is charged");
      await beat(page, 1500);
      await dialog.getByRole("button", { name: "Close" }).click();
      expect(await covered(page, names[i])).toBe(before); // a held sponsorship covers nothing
    } else {
      await beat(page, 300);
      await dialog.getByRole("button", { name: "Close" }).click();
      await page.clock.fastForward(8_000);
    }
  }
  expect(held, "the guard should hold the burst before the 5-per-10-minutes limit").toBeGreaterThan(0);
});

test("a sponsorship is refused, not taken, when the guard cannot load", async ({ page }) => {
  await page.route("**/model/guard.json", (route) => route.fulfill({ status: 503, body: "down" }));
  await start(page);
  await expect(page.locator("#guard-card dl")).toContainText("could not load");
  const name = await page.locator("#tags > li h3").first().textContent();
  const dialog = await openPet(page, name);
  await dialog.getByLabel("Email for the receipt").fill("aisha@example.com");
  await page.clock.fastForward(20_000);
  await pay(dialog);
  await expect(dialog.getByRole("status")).toContainText("safety check could not load");
  await expect(dialog.getByRole("button", { name: /^Sponsor \d+ days for RM/ })).toBeEnabled();
  await beat(page);
  await dialog.getByRole("button", { name: "Close" }).click();
  expect(await covered(page, name)).toBe(0);
});

test("rescuer checker estimates the wait and suggests changes", async ({ page }) => {
  await start(page);
  const form = page.locator("#listing");
  const big = page.locator("#listing-result .big");
  await form.scrollIntoViewIfNeeded();
  await expect(big).toHaveText(/^\d+ days$/);
  const adult = await big.textContent();
  await form.getByLabel("Age in months").fill("2");
  await expect(big).not.toHaveText(adult);
  await beat(page);
  await form.getByLabel("Photos").fill("0");
  await expect(page.locator("#listing-result .tips li").first()).toBeVisible();
  await expect(page.locator("#listing-result")).toContainText("Changes that shorten the wait");
  await page.locator("#listing-result").scrollIntoViewIfNeeded();
  await beat(page, 1200);
});
