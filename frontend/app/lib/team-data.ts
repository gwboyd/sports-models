import type { ExpectedPointsPick, FootballLeague } from "@/app/types/types";
import cfbTeamsData from "@/app/generated/cfb-teams.json";
import nflTeamsData from "@/app/generated/nfl-teams.json";

export type TeamIdentity = {
  id: string;
  league: FootballLeague;
  displayName: string;
  abbreviation: string;
  aliases: string[];
  logoPath?: string;
  externalId?: number;
  mascot?: string;
  conference?: string;
  color?: string;
  alternateColor?: string;
};

type GeneratedTeam = Omit<TeamIdentity, "league">;

function normalize(value: string): string {
  return value.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function slugify(value: string): string {
  return normalize(value).replaceAll(" ", "-") || "team";
}

function fallbackAbbreviation(value: string): string {
  const words = value.replace(/[^A-Za-z0-9 ]/g, " ").split(/\s+/).filter(Boolean);
  if (words.length > 1) return words.map((word) => word[0]).join("").slice(0, 4).toUpperCase();
  return (words[0] ?? "TEAM").slice(0, 4).toUpperCase();
}

// These nicknames and historical abbreviations supplement the nflverse catalog.
const nflAliases: Record<string, string[]> = {
  LA: ["LAR", "LA Rams"],
  LAC: ["LA Chargers"],
  LV: ["Oakland"],
  NYG: ["NY Giants"],
  NYJ: ["NY Jets"],
  SF: ["Niners"],
  TB: ["Bucs"],
};

export const NFL_TEAM_MANIFEST: TeamIdentity[] = nflTeamsData.teams.map((team) => {
  const city = team.displayName.slice(0, team.displayName.lastIndexOf(" "));
  const sharedCity = city === "Los Angeles" || city === "New York";
  return {
    ...team,
    // The Rams have always used "lar" in device-local favorites.
    id: team.abbreviation === "LA" ? "lar" : team.id,
    league: "nfl",
    aliases: [...team.aliases, ...(sharedCity ? [] : [city]), ...(nflAliases[team.abbreviation] ?? [])],
  };
});

export const CFB_TEAM_MANIFEST: TeamIdentity[] = (cfbTeamsData.teams as GeneratedTeam[]).map((team) => ({
  ...team,
  league: "cfb",
  abbreviation: team.abbreviation || fallbackAbbreviation(team.displayName),
}));

function indexTeamNames(teams: TeamIdentity[]): Map<string, TeamIdentity> {
  const byName = new Map<string, TeamIdentity>();
  for (const team of teams) {
    for (const alias of [team.id, team.displayName, team.abbreviation, ...team.aliases]) {
      const key = normalize(alias);
      if (key && !byName.has(key)) byName.set(key, team);
    }
  }
  return byName;
}

const teamsByName = {
  nfl: indexTeamNames(NFL_TEAM_MANIFEST),
  cfb: indexTeamNames(CFB_TEAM_MANIFEST),
};

export function getTeamIdentity(name: string, league: FootballLeague): TeamIdentity {
  const match = teamsByName[league].get(normalize(name));
  if (match) return match;

  const id = slugify(name);
  return {
    id,
    league,
    displayName: name,
    abbreviation: fallbackAbbreviation(name),
    aliases: [name],
  };
}

export function getSlateTeams(games: ExpectedPointsPick[], league: FootballLeague): TeamIdentity[] {
  const teams = new Map<string, TeamIdentity>();
  for (const game of games) {
    for (const name of [game.away_team, game.home_team]) {
      const team = getTeamIdentity(name, league);
      teams.set(team.id, team);
    }
  }
  return [...teams.values()].sort((a, b) => a.displayName.localeCompare(b.displayName));
}

export function teamSearchText(team: TeamIdentity): string {
  return normalize([
    team.displayName,
    team.abbreviation,
    team.mascot,
    team.conference,
    ...team.aliases,
  ].filter(Boolean).join(" "));
}

export function normalizedSearch(value: string): string {
  return normalize(value);
}
