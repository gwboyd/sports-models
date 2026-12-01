import type { ExpectedPointsPick, GameResult, NBAFirstBasketPick } from "@/app/types/types";

export function currentSlateResults(picks: ExpectedPointsPick[], results: GameResult[] = []): GameResult[] {
  const keys = new Set(picks.map((pick) => JSON.stringify([pick.year_week, pick.game_id])));
  return results.filter((result) => keys.has(JSON.stringify([result.year_week, result.game_id])));
}

// Both leagues supply zero-padded YYYY-MM-DD-HH:MM kickoff times in the same zone.
export function sortFootballGames<T extends ExpectedPointsPick>(picks: T[]): T[] {
  return [...picks].sort((a, b) => a.date_time.localeCompare(b.date_time));
}

export function prepareNbaData(picks: NBAFirstBasketPick[]) {
  return [...picks].sort((a, b) => a.sportsbook.localeCompare(b.sportsbook));
}
