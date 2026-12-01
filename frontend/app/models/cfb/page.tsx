import type { Metadata } from "next";
import { connection } from "next/server";
import { CFB_PICK_RESULTS_KEY, CFB_PICKS_KEY, fetchOptionalApi, fetchSupplementalApi } from "@/app/lib/api";
import { currentSlateResults, sortFootballGames } from "@/app/lib/model-data";
import type { CFBPick, CFBResultsResponse } from "@/app/types/types";
import { FootballDashboard } from "../_components/expected-points/FootballDashboard";

export const metadata: Metadata = { title: "College Football Games" };

export default async function CfbModelPage() {
  await connection();
  const [picks, results] = await Promise.all([
    fetchOptionalApi<CFBPick[]>(CFB_PICKS_KEY),
    fetchSupplementalApi<CFBResultsResponse>(`${CFB_PICK_RESULTS_KEY}?latest=true`),
  ]);
  const data = sortFootballGames(picks ?? []);
  if (data.length === 0) return <main className="mx-auto max-w-7xl p-6 text-[var(--muted)]">No college football games are available.</main>;
  return <FootballDashboard league="cfb" games={data} results={currentSlateResults(data, results?.games)} />;
}
