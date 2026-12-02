import type { Metadata } from "next";
import { summarizeResultHistory } from "@/app/lib/results-data";
import { connection } from "next/server";
import { CFB_PICK_RESULTS_KEY, fetchOptionalApi } from "@/app/lib/api";
import type { CFBResultsResponse } from "@/app/types/types";
import { ResultsDashboard, ResultsEmptyState } from "../../_components/expected-points/ResultsDashboard";

export const metadata: Metadata = { title: "College Football Results" };

export default async function CfbResultsPage() {
  await connection();
  const response = await fetchOptionalApi<CFBResultsResponse>(CFB_PICK_RESULTS_KEY);
  if (!response?.games.length) return <ResultsEmptyState league="cfb" />;
  return <ResultsDashboard league="cfb" history={summarizeResultHistory(response.games)} />;
}
