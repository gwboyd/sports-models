import { expect, test } from "@playwright/test";

// Methodology and insight routes reference live chart images. Keep browser traffic local.
test.beforeEach(async ({ context }) => {
  await context.route((url) => /^https?:$/.test(url.protocol) && url.hostname !== "127.0.0.1", (route) => route.abort());
});

test("root redirects to the mobile-first NFL games page", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveURL(/\/models\/nfl$/);
  await expect(page.getByRole("heading", { name: "NFL predictions" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Boyd's Picks" })).toBeVisible();
  await expect(page.getByRole("link", { name: "NFL" })).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("link", { name: "NBA" })).toHaveCount(0);
  await expect(page.getByText("Spread lock", { exact: true })).toBeVisible();
  await expect(page.getByText("Total lock", { exact: true })).toBeVisible();
});

test("CFB renders each game once and offers a conference filter", async ({ page }) => {
  await page.goto("/models/cfb");
  await expect(page.getByRole("heading", { name: "College Football predictions" })).toBeVisible();
  await expect(page.getByLabel("Conference")).toBeVisible();
  await expect(page.locator("[data-game-id='game-cfb-test-game']:visible")).toHaveCount(1);
});

for (const width of [390, 1280]) {
  test(`playoff labels and shareable results filters at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.goto("/models/cfb");
    await expect(page.getByText("2026 · CFP National Championship")).toBeVisible();
    await expect(page.getByText("No picks met the playoff Lock criteria for this round.")).toBeVisible();

    await page.goto("/models/nfl/results?season=2024");
    const filter = page.getByRole("combobox", { name: "Games" });
    const spread = page.locator("[aria-labelledby='season-summary'] article").nth(2);
    await expect(spread).toContainText("66.7% win rate");
    await filter.selectOption("playoffs");
    await expect(page).toHaveURL(/season=2024&phase=playoffs/);
    await page.reload();
    await expect(filter).toHaveValue("playoffs");
    await expect(page.getByText("Super Bowl", { exact: true }).filter({ visible: true })).toBeVisible();
    await expect(spread).toContainText("0.0% win rate");
    await expect(page.locator("[aria-labelledby='season-summary'] article").first()).toContainText("N/A");
    await filter.selectOption("regular");
    await expect(spread).toContainText("100.0% win rate");
    await expect(page.getByText("Super Bowl", { exact: true })).toHaveCount(0);
    await page.goBack();
    await expect(filter).toHaveValue("playoffs");
    await page.getByLabel("Season").selectOption("2023");
    await expect(page.getByText("No graded playoff games for this selection.")).toBeVisible();
    await expect(spread).toHaveCount(0);
    await page.getByLabel("Season").selectOption("all");
    await expect(spread).toContainText("0.0% win rate");
    await filter.selectOption("all");
    await expect(spread).toContainText("75.0% win rate");
    await expect(page).not.toHaveURL(/phase=/);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  });

  test(`selecting a searched game focuses the visible details control at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.goto("/models/nfl");
    await page.getByRole("button", { name: "Search games" }).click();
    await page.getByPlaceholder("Try 49ers, SF, SEC…").fill("Home");
    await page.getByRole("dialog").getByRole("button", { name: /HOME/ }).click();
    const game = page.locator("[data-game-id='game-test-game']:visible");
    const control = width === 390 ? game.locator("summary") : game.locator("[data-desktop-market='spread']");
    await expect(control).toBeFocused();
  });
}

test("dialogs contain keyboard focus and return it to the opener", async ({ page }) => {
  await page.goto("/models/nfl");
  const opener = page.getByRole("button", { name: "Search games" });
  await opener.click();
  const dialog = page.getByRole("dialog", { name: "Search NFL games" });
  await expect(dialog).toBeVisible();
  await expect(page.getByPlaceholder("Try 49ers, SF, SEC…")).toBeFocused();
  const close = dialog.getByRole("button", { name: "Close" });
  await close.focus();
  await page.keyboard.press("Shift+Tab");
  expect(await dialog.evaluate((element) => element.contains(document.activeElement))).toBe(true);
  await page.keyboard.press("Tab");
  await expect(close).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(opener).toBeFocused();
});

test("favorites are saved across reloads", async ({ page }) => {
  await page.goto("/models/nfl");
  await page.getByRole("button", { name: "Edit teams" }).click();
  await expect(page.locator("body")).toHaveCSS("position", "fixed");
  await page.getByPlaceholder("Search teams").fill("Home");
  await expect(page.getByRole("checkbox", { name: "Favorite Home" })).toBeVisible();
  await page.getByRole("checkbox", { name: "Favorite Home" }).check();
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.locator("body")).toHaveCSS("position", "static");
  await page.reload();
  const favorites = page.locator("[aria-labelledby='favorites-title']");
  const favoriteCard = favorites.locator("article");
  await expect(page.getByRole("heading", { name: "Favorites" })).toBeVisible();
  await expect(favoriteCard).toContainText("Spread lock");
  await expect(favoriteCard).toContainText("Total lock");
  await expect(favoriteCard).not.toContainText("Model score");
  await expect(favoriteCard).not.toContainText("win probability");
  await expect(favoriteCard.locator("[data-market-result='spread']")).toContainText("Final: HOME won by 4");
  await expect(favoriteCard.locator("[data-market-result='total']")).toContainText("Final: 44");
  await expect(favoriteCard).toHaveClass(/border-\[var\(--lock-border\)\]/);
  await expect(favoriteCard.locator("[data-favorite-market='spread']")).toHaveClass(/border-\[var\(--success\)\]/);
  await expect(favoriteCard.locator("[data-favorite-market='spread']")).toHaveAttribute("data-outcome", "win");
  await expect(favoriteCard.locator("[data-favorite-market='total']")).toHaveClass(/border-\[var\(--danger\)\]/);
  await expect(favoriteCard.locator("[data-favorite-market='total']")).toHaveAttribute("data-outcome", "loss");
});

for (const operation of ["getItem", "setItem"] as const) {
  test(`favorites work when storage ${operation} throws`, async ({ page }) => {
    await page.addInitScript((method) => {
      Storage.prototype[method] = () => { throw new DOMException("Storage unavailable", "SecurityError"); };
    }, operation);
    await page.goto("/models/nfl");
    await page.getByRole("button", { name: "Edit teams" }).click();
    await page.getByPlaceholder("Search teams").fill("Home");
    const checkbox = page.getByRole("checkbox", { name: "Favorite Home" });
    await checkbox.check();
    await expect(checkbox).toBeChecked();
    await expect(page.getByRole("dialog")).toContainText("until this page is reloaded");
    await page.getByRole("button", { name: "Close" }).click();
    await expect(page.locator("[aria-labelledby='favorites-title'] article")).toContainText("HOME");
  });
}

test("results support shareable season selection and CFB empty state", async ({ page }) => {
  await page.goto("/models/nfl/results?season=2024");
  await expect(page.getByRole("heading", { name: "NFL results" })).toBeVisible();
  await expect(page.getByLabel("Season")).toHaveValue("2024");
  await expect(page.getByText("2024 summary")).toBeVisible();
  const summaryLabels = await page.locator("[aria-labelledby='season-summary'] article > p:first-child").allTextContents();
  expect(summaryLabels).toEqual(["Spread locks", "Total locks", "All spreads", "All totals"]);
  await expect(page.getByText("Predicted games", { exact: true })).toHaveCount(0);

  await page.getByLabel("Season").selectOption("all");
  await expect(page.getByRole("heading", { name: "All-time summary" })).toBeVisible();
  await expect(page).toHaveURL(/season=all/);
  await page.reload();
  await expect(page.getByLabel("Season")).toHaveValue("all");
  await page.goBack();
  await expect(page.getByLabel("Season")).toHaveValue("2024");
  await expect(page.getByRole("heading", { name: "2024 summary" })).toBeVisible();
  await page.goForward();
  await expect(page.getByLabel("Season")).toHaveValue("all");
  await page.goto("/models/nfl/results?season=02024");
  await expect(page.getByRole("heading", { name: "2024 summary" })).toBeVisible();

  await page.goto("/models/cfb/results");
  await expect(page.getByText("Results will appear here after games have been completed and graded by the model workflow.")).toBeVisible();
});

test("legacy model information redirects into the NFL section", async ({ page }) => {
  await page.goto("/models/info");
  await expect(page).toHaveURL(/\/models\/nfl\/how-it-works$/);
  await expect(page.getByRole("heading", { name: "NFL Expected Points Model" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Other inputs and missing history" })).toBeVisible();
  await expect(page.getByAltText("Dynamic moving-average window example")).toBeVisible();

  await page.goto("/models/nfl/insights");
  await expect(page.getByRole("heading", { name: "Power rankings" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Feature importance" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Dynamic moving averages" })).toHaveCount(0);
});

test("CFB methodology is reachable from league navigation", async ({ page }) => {
  await page.goto("/models/cfb");
  const navigation = page.getByRole("navigation", { name: "CFB model navigation" });
  await navigation.getByRole("link", { name: "How it works" }).click();
  await expect(page).toHaveURL(/\/models\/cfb\/how-it-works$/);
  await expect(navigation.getByRole("link", { name: "How it works" })).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("heading", { name: "CFB Expected Points Model" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Opponent adjustment with ridge regression" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "FBS and FCS opponents" })).toBeVisible();
});

test("NBA route preserves the bankroll workflow", async ({ page }) => {
  await page.goto("/models/nba?bankroll=500");
  await expect(page.getByRole("heading", { name: "Pick history" })).toBeVisible();
  await expect(page.locator("input")).toHaveValue("500");
  await page.locator("input").fill("800");
  await expect(page).toHaveURL(/\/models\/nba\?bankroll=800$/);
});

test("Try Again recovers an NBA server failure at the same bankroll URL", async ({ page, request }) => {
  async function setOutage(enabled: boolean) {
    const response = await request.put(`http://127.0.0.1:4010/fixtures/nba-outage?enabled=${enabled}`, {
      headers: { Authorization: "test-token" },
    });
    expect(response.status()).toBe(204);
  }

  await setOutage(true);
  try {
    await page.goto("/models/nba?bankroll=500");
    await expect(page.getByRole("heading", { name: "NBA Data Unavailable" })).toBeVisible();
  } finally {
    await setOutage(false);
  }
  await page.getByRole("button", { name: "Try Again" }).click();
  await expect(page.getByRole("heading", { name: "Pick history" })).toBeVisible();
  await expect(page.getByLabel("Bankroll")).toHaveValue("500");
  await expect(page).toHaveURL(/\/models\/nba\?bankroll=500$/);
});

test("NBA bankroll retains decimals character by character and after a reload", async ({ page }) => {
  await page.goto("/models/nba?bankroll=500&view=test");
  const input = page.getByRole("textbox", { name: "Bankroll" });
  await input.clear();
  await expect(input).toHaveValue("");
  await input.pressSequentially("1234.");
  await expect(input).toHaveValue("1234.");
  await input.pressSequentially("50");
  await expect(input).toHaveValue("1234.50");
  await expect(page.getByRole("cell", { name: "$8", exact: true })).toBeVisible();
  await expect(page).toHaveURL(/bankroll=1234\.50&view=test$/);
  await page.reload();
  await expect(input).toHaveValue("1234.50");
  await page.evaluate(() => window.history.pushState(null, "", "?bankroll=400"));
  await expect(input).toHaveValue("400");
  await expect(page.getByRole("cell", { name: "$3", exact: true })).toBeVisible();
  await page.goBack();
  await expect(input).toHaveValue("1234.50");
  await expect(page.getByRole("cell", { name: "$8", exact: true })).toBeVisible();
  await page.goForward();
  await expect(input).toHaveValue("400");
});

test("NBA rejects invalid bankroll URLs and preserves unrelated parameters", async ({ page }) => {
  for (const bankroll of ["NaN", "Infinity", "-100"]) {
    await page.goto(`/models/nba?bankroll=${bankroll}&view=test`);
    await expect(page.getByLabel("Bankroll")).toHaveValue("0");
  }
  await page.getByLabel("Bankroll").fill("800");
  await expect(page).toHaveURL(/bankroll=800&view=test$/);
});

test("primary pages do not create horizontal document overflow on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const route of ["/models/nfl", "/models/cfb", "/models/nfl/results?season=2024", "/models/nfl/how-it-works", "/models/cfb/how-it-works"]) {
    await page.goto(route);
    const widths = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, client: document.documentElement.clientWidth }));
    expect(widths.scroll).toBeLessThanOrEqual(widths.client);
  }
});

test("graded outcomes override lock styling on every current-pick card type", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/models/nfl");
  const game = page.locator("[data-game-id='game-test-game']:visible");
  await expect(game.locator("[data-game-status='final']")).toContainText("Final");
  await expect(game.locator("[data-final-score]")).toHaveText("AWAY 20 · HOME 24");
  await expect(game.locator("[data-mobile-market='spread']")).toHaveClass(/border-\[var\(--success\)\]/);
  await expect(game.locator("[data-mobile-market='spread']")).toHaveClass(/bg-green-50/);
  await expect(game.locator("[data-market-result='spread']")).toContainText("Final: HOME won by 4");
  await expect(game.locator("[data-mobile-market='total']")).toHaveClass(/border-\[var\(--danger\)\]/);
  await expect(game.locator("[data-mobile-market='total']")).toHaveClass(/bg-red-50/);
  await expect(game.locator("[data-market-result='total']")).toContainText("Final: 44");
  await expect(game.getByText("Lock", { exact: true })).toHaveCount(2);
  await game.locator("summary").click();
  await expect(game.getByText("Pick won", { exact: true })).toBeVisible();
  await expect(game.getByText("Pick lost", { exact: true })).toBeVisible();
  await expect(page.locator("[data-lock-market='spread']")).toHaveClass(/border-\[var\(--success\)\]/);
  await expect(page.locator("[data-lock-market='spread']")).toHaveClass(/bg-green-50/);
  await expect(page.locator("[data-lock-market='spread'] [data-market-result='spread']")).toContainText("Final: HOME won by 4");
  await expect(page.locator("[data-lock-market='spread'] [data-final-score]")).toHaveText("AWAY 20 · HOME 24");
  await expect(page.locator("[data-lock-market='total']")).toHaveClass(/border-\[var\(--danger\)\]/);
  await expect(page.locator("[data-lock-market='total']")).toHaveClass(/bg-red-50/);

  const regularGame = page.locator("[data-game-id='game-regular-game']:visible");
  await expect(regularGame.locator("[data-market-result='spread']")).toHaveText("Pick won. Final: HOST won by 4");
  await expect(regularGame.locator("[data-mobile-market='spread']")).toHaveClass(/border-\[var\(--success\)\]/);
  await expect(regularGame.locator("[data-mobile-market='spread']")).toHaveClass(/bg-white/);
  await expect(regularGame.locator("[data-mobile-market='total']")).toHaveClass(/border-\[var\(--danger\)\]/);
  await expect(regularGame.locator("[data-mobile-market='total']")).toHaveClass(/bg-white/);
  await expect(regularGame.getByText("Lock", { exact: true })).toHaveCount(0);

  await page.setViewportSize({ width: 1280, height: 900 });
  await expect(page.locator("[data-game-id='game-test-game']:visible [data-final-score]")).toHaveText("AWAY 20 · HOME 24");
  await expect(page.locator("[data-game-id='game-test-game']:visible [data-desktop-market='spread']")).toHaveClass(/border-\[var\(--success\)\]/);
  await expect(page.locator("[data-game-id='game-test-game']:visible [data-desktop-market='spread']")).toHaveClass(/bg-green-50/);
  await expect(page.locator("[data-game-id='game-regular-game']:visible [data-desktop-market='total']")).toHaveClass(/border-\[var\(--danger\)\]/);
  await expect(page.locator("[data-game-id='game-regular-game']:visible [data-desktop-market='total']")).toHaveClass(/bg-white/);
});
