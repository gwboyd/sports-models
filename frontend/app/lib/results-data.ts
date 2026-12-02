import type { GameResult } from "@/app/types/types";

export type RecordSummary = {
  predictions: number;
  wins: number;
  losses: number;
  pushes: number;
  winPct: number | null;
};

export type ResultsSummary = {
  spread: RecordSummary;
  total: RecordSummary;
  spreadLocks: RecordSummary;
  totalLocks: RecordSummary;
};

function record(values: Array<number | null | undefined>): RecordSummary {
  const wins = values.filter((value) => value === 1).length;
  const losses = values.filter((value) => value === 0).length;
  const pushes = values.filter((value) => value == null).length;
  const decided = wins + losses;
  return { predictions: values.length, wins, losses, pushes, winPct: decided ? (100 * wins) / decided : null };
}

export function summarizeResults(games: GameResult[]): ResultsSummary {
  const spreadLocks = games.filter((game) => Boolean(game.spread_lock));
  const totalLocks = games.filter((game) => Boolean(game.total_lock));
  return {
    spread: record(games.map((game) => game.spread_win)),
    total: record(games.map((game) => game.total_win)),
    spreadLocks: record(spreadLocks.map((game) => game.spread_win)),
    totalLocks: record(totalLocks.map((game) => game.total_win)),
  };
}

function groupResults<K>(games: GameResult[], keyFor: (game: GameResult) => K): Map<K, GameResult[]> {
  const groups = new Map<K, GameResult[]>();
  for (const game of games) {
    const key = keyFor(game);
    const group = groups.get(key);
    if (group) group.push(game);
    else groups.set(key, [game]);
  }
  return groups;
}

export function summarizeResultHistory(games: GameResult[]) {
  const seasons = [...groupResults(games, (game) => game.season)]
    .sort(([a], [b]) => b - a)
    .map(([season, seasonGames]) => ({
      season,
      summary: summarizeResults(seasonGames),
      weeks: [...groupResults(seasonGames, (game) => game.week)]
        .sort(([a], [b]) => Number(b) - Number(a))
        .map(([week, weekGames]) => ({ season, week, summary: summarizeResults(weekGames) })),
    }));
  return { seasons, allTime: summarizeResults(games) };
}

export type ResultHistory = ReturnType<typeof summarizeResultHistory>;
