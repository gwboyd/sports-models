import type { Metadata } from "next";
import { connection } from "next/server";
import { fetchOptionalApi, fetchSupplementalApi, NFL_PICK_RESULTS_KEY, NFL_PICKS_KEY } from "@/app/lib/api";
import { currentSlateResults, sortFootballGames } from "@/app/lib/model-data";
import type { NFLPick, NFLResultsResponse } from "@/app/types/types";
import { FootballDashboard } from "../_components/expected-points/FootballDashboard";

export const metadata: Metadata = { title: "NFL Games" };

export default async function NflModelPage() {
  await connection();
  const [picks, results] = await Promise.all([
    fetchOptionalApi<NFLPick[]>(NFL_PICKS_KEY),
    fetchSupplementalApi<NFLResultsResponse>(`${NFL_PICK_RESULTS_KEY}?latest=true`),
  ]);
  const data = sortFootballGames(picks ?? []);
  if (data.length === 0) return <main className="mx-auto max-w-7xl p-6 text-[var(--muted)]">No NFL games are available.</main>;
  return <FootballDashboard league="nfl" games={data} results={currentSlateResults(data, results?.games)} />;
}
