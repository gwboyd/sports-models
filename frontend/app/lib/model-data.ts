import type { ExpectedPointsPick, GameResult, NBAFirstBasketPick } from "@/app/types/types";

export function gameResultKey(game: Pick<ExpectedPointsPick, "year_week" | "game_id">): string {
  return JSON.stringify([game.year_week, game.game_id]);
}

export function currentSlateResults(picks: ExpectedPointsPick[], results: GameResult[] = []): GameResult[] {
  const keys = new Set(picks.map(gameResultKey));
  return results.filter((result) => keys.has(gameResultKey(result)));
}

// Both leagues supply zero-padded YYYY-MM-DD-HH:MM kickoff times in the same zone.
export function sortFootballGames<T extends ExpectedPointsPick>(picks: T[]): T[] {
  return [...picks].sort((a, b) => a.date_time.localeCompare(b.date_time));
}

export function sortNbaPicks(picks: NBAFirstBasketPick[]) {
  return [...picks].sort((a, b) => b.date.localeCompare(a.date) || a.sportsbook.localeCompare(b.sportsbook));
}
