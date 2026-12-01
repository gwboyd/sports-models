import { render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import NflPage from "@/app/models/nfl/page";
import CfbPage from "@/app/models/cfb/page";
import NbaPage from "@/app/models/nba/page";

vi.mock("next/server", () => ({ connection: async () => undefined }));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

it.each([
  ["NFL", NflPage], ["college football", CfbPage], ["NBA", NbaPage],
] as const)("renders the %s empty slate for API 404", async (sport, Page) => {
  vi.stubEnv("ENDPOINT", "https://api.example.test");
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 404 })));
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  render(await Page());
  expect(screen.getByText(new RegExp(`No ${sport}`))).toBeVisible();
});

it("does not disguise a picks server failure as an empty slate", async () => {
  vi.stubEnv("ENDPOINT", "https://api.example.test");
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 503 })));
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  await expect(NflPage()).rejects.toMatchObject({ status: 503 });
});
