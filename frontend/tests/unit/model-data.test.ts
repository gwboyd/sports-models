import { describe, expect, it } from "vitest";
import { currentSlateResults, sortNbaPicks, sortFootballGames } from "@/app/lib/model-data";
import { displaySpread } from "@/app/lib/formatting";
import type { CFBPick, GameResult, NBAFirstBasketPick, NFLPick } from "@/app/types/types";

const basePick: NFLPick = {
  season: 2024,
  week: "1",
  home_team: "Home",
  away_team: "Away",
  home_score_pred: 24,
  away_score_pred: 21,
  spread_pred: 3,
  spread_line: 2.5,
  spread_play: "Home",
  spread_win_prob: 55,
  spread_lock: 0,
  total_pred: 45,
  total_line: 44.5,
  total_play: "Over",
  total_win_prob: 55,
  total_lock: 0,
  game_id: "game-1",
  year_week: "2024-1",
  date_time: "2024-09-08-13:00",
  write_time: "2024-09-01T00:00:00Z",
};

const baseCfbPick: CFBPick = {
  ...basePick,
  season: 2026,
  year_week: "2026_1",
  home_conference: "SEC",
  away_conference: "SEC",
};

describe("model data preparation", () => {
  it("sends only results matching the current slate to the browser", () => {
    const graded: GameResult = { ...basePick, home_score: 24, away_score: 21, true_spread: -3, true_total: 45, correct_spread_play: "Home", correct_total_play: "Over" };
    expect(currentSlateResults([basePick], [
      graded,
      { ...graded, year_week: "2023-1" },
      { ...graded, game_id: "unrelated" },
    ])).toEqual([graded]);
    expect(currentSlateResults([basePick])).toEqual([]);
  });

  it("orders football games across days and seasons, retaining input and tied kickoff order", () => {
    const dates = ["2025-01-05-13:00", "2024-12-29-16:05", "2024-12-29-13:00", "2024-12-29-16:05"];
    const picks = dates.map((date_time, index) => ({ ...basePick, date_time, game_id: String(index) }));
    expect(sortFootballGames(picks).map((pick) => pick.game_id)).toEqual(["2", "1", "3", "0"]);
    expect(picks.map((pick) => pick.game_id)).toEqual(["0", "1", "2", "3"]);
  });

  it("shows the newest NBA date first and groups sportsbooks within each date", () => {
    const picks: NBAFirstBasketPick[] = [
      { date: "2024-01-01", player_name: "B", team: "B", fb_model_prob: 0.2, fb_model_odds: 100, odds: 100, sportsbook: "Zulu", units: 1 },
      { date: "2024-01-01", player_name: "A", team: "A", fb_model_prob: 0.2, fb_model_odds: 100, odds: 100, sportsbook: "Alpha", units: 1 },
    ];

    picks.push({ ...picks[0], date: "2024-01-02", sportsbook: "Zenith" });
    expect(sortNbaPicks(picks).map((pick) => pick.sportsbook)).toEqual(["Zenith", "Alpha", "Zulu"]);
    expect(picks.map((pick) => pick.sportsbook)).toEqual(["Zulu", "Alpha", "Zenith"]);
  });

  it("preserves CFB game fields and includes a cross-conference game once", () => {
    const sameConference: CFBPick = {
      ...baseCfbPick,
      game_id: "sec-game",
      date_time: "2026-09-05-10:00",
    };
    const crossConference: CFBPick = {
      ...baseCfbPick,
      game_id: "cross-game",
      date_time: "2026-09-05-11:00",
      away_conference: "Big Ten",
      spread_lock: 1,
      spread_win_prob: 60,
    };
    const otherConference: CFBPick = {
      ...baseCfbPick,
      game_id: "other-game",
      date_time: "2026-09-05-12:00",
      home_conference: "Big Sky",
      away_conference: "Ivy",
    };

    const prepared = sortFootballGames([otherConference, crossConference, sameConference]);

    expect(prepared.map((game) => game.game_id)).toEqual([
      "sec-game",
      "cross-game",
      "other-game",
    ]);
    expect(new Set(prepared.map((game) => game.game_id)).size).toBe(3);
    expect(prepared[1]).toMatchObject({ home_conference: "SEC", away_conference: "Big Ten", spread_lock: 1 });
  });

  it("retains spread formatting", () => {
    expect(displaySpread(2.5)).toBe("+2.5");
    expect(displaySpread(-2.5, 2)).toBe("-2.50");
  });
});
