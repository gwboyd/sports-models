import type { Metadata } from "next";
import { summarizeResultHistory } from "@/app/lib/results-data";
import { connection } from "next/server";
import { fetchOptionalApi, NFL_PICK_RESULTS_KEY } from "@/app/lib/api";
import type { NFLResultsResponse } from "@/app/types/types";
import { ResultsDashboard, ResultsEmptyState } from "../../_components/expected-points/ResultsDashboard";

export const metadata: Metadata = { title: "NFL Results" };

export default async function NflResultsPage() {
  await connection();
  const response = await fetchOptionalApi<NFLResultsResponse>(NFL_PICK_RESULTS_KEY);
  if (!response?.games.length) return <ResultsEmptyState league="nfl" />;
  return <ResultsDashboard league="nfl" history={summarizeResultHistory(response.games)} />;
}
