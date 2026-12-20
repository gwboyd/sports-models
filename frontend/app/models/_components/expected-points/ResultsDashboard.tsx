"use client";

import { useSearchParams } from "next/navigation";
import { summarizeWeeks, type RecordSummary, type ResultHistory } from "@/app/lib/results-data";
import type { FootballLeague } from "@/app/types/types";

function recordLabel(record: RecordSummary): string {
  return `${record.wins}–${record.losses}–${record.pushes}`;
}

function winRateLabel(record: RecordSummary): string {
  return record.winPct === null ? "N/A" : `${record.winPct.toFixed(1)}%`;
}

function StatCard({ label, record }: { label: string; record: RecordSummary }) {
  return (
    <article className="rounded-lg border border-[var(--border)] bg-white p-3.5">
      <p className="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">{label}</p>
      <p className="numbers-tabular mt-2 text-xl font-bold tracking-tight text-[var(--ink)]">{recordLabel(record)}</p>
      <p className="numbers-tabular mt-1 text-sm font-semibold text-[var(--success)]">{winRateLabel(record)} win rate</p>
      <p className="mt-1 text-xs text-[var(--muted)]">{record.predictions} graded picks</p>
    </article>
  );
}

function WeekRecord({ title, record, locks }: { title: string; record: RecordSummary; locks: RecordSummary }) {
  return (
    <div>
      <p className="text-[11px] font-bold uppercase tracking-wider text-[var(--muted)]">{title}</p>
      <p className="numbers-tabular mt-1 font-semibold text-[var(--ink)]">{recordLabel(record)} <span className="font-normal text-[var(--muted)]">· {winRateLabel(record)}</span></p>
      <p className="numbers-tabular mt-1 text-xs text-[var(--muted)]">Locks {recordLabel(locks)}</p>
    </div>
  );
}

export function ResultsDashboard({ league, history }: { league: FootballLeague; history: ResultHistory }) {
  const params = useSearchParams();
  const requested = params.get("season");
  const phase = params.get("phase");
  const filter = phase === "regular" || phase === "playoffs" ? phase : "all";
  const selected = requested === "all" ? undefined :
    history.seasons.find((item) => String(item.season) === requested) ?? history.seasons[0];
  const season = selected?.season ?? "all";
  const allWeeks = selected?.weeks ?? history.seasons.flatMap((item) => item.weeks);
  const weeks = filter === "all"
    ? allWeeks
    : allWeeks.filter((item) => filter === "playoffs" ? item.playoffRound : !item.playoffRound);
  const summary = filter === "all" ? selected?.summary ?? history.allTime : summarizeWeeks(weeks);
  const period = filter === "playoffs" ? "playoff" : filter === "regular" ? "regular season" : "";
  const summaryTitle = [season === "all" ? "All-time" : season, period, "summary"].filter(Boolean).join(" ");
  const leagueName = league === "nfl" ? "NFL" : "College Football";

  function changeFilter(key: "season" | "phase", value: string) {
    const url = new URL(window.location.href);
    if (key === "phase" && value === "all") url.searchParams.delete(key);
    else url.searchParams.set(key, value);
    window.history.pushState(null, "", url);
  }

  return (
    <main className="mx-auto w-full max-w-7xl px-4 py-5 pb-16 sm:px-6 sm:py-7 lg:px-8">
      <header className="flex flex-col gap-4 border-b border-[var(--border)] pb-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-sm font-semibold text-[var(--accent)]">Graded performance</p>
          <h1 className="mt-1 text-3xl font-bold tracking-tight text-[var(--ink)] sm:text-4xl">{leagueName} results</h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-[var(--muted)]">
            Compare all model picks and Locks by season, regular season or playoffs.
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-3">
          <label className="grid gap-1 text-sm font-medium text-[var(--muted)]">Season
            <select aria-label="Season" value={season} onChange={(event) => changeFilter("season", event.target.value)} className="min-h-11 rounded-lg border border-[var(--border)] bg-white px-3 font-semibold text-[var(--ink)]">
              {history.seasons.map(({ season: item }) => <option key={item} value={item}>{item}</option>)}
              <option value="all">All time</option>
            </select>
          </label>
          <label className="grid gap-1 text-sm font-medium text-[var(--muted)]">Games
            <select aria-label="Games" value={filter} onChange={(event) => changeFilter("phase", event.target.value)} className="min-h-11 rounded-lg border border-[var(--border)] bg-white px-3 font-semibold text-[var(--ink)]">
              <option value="all">All games</option>
              <option value="regular">Regular season</option>
              <option value="playoffs">{league === "cfb" ? "CFP only" : "Playoffs"}</option>
            </select>
          </label>
        </div>
      </header>

      {weeks.length === 0 ? (
        <p role="status" className="mt-7 rounded-lg border border-[var(--border)] bg-white p-4 text-sm text-[var(--muted)]">
          No graded {period} games for this selection.
        </p>
      ) : (
        <>
          <section className="mt-7" aria-labelledby="season-summary">
            <h2 id="season-summary" className="text-xl font-semibold tracking-tight text-[var(--ink)]">{summaryTitle}</h2>
            <div className="mt-3 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
              <StatCard label="Spread locks" record={summary.spreadLocks} />
              <StatCard label="Total locks" record={summary.totalLocks} />
              <StatCard label="All spreads" record={summary.spread} />
              <StatCard label="All totals" record={summary.total} />
            </div>
          </section>

          <section className="mt-8" aria-labelledby="weekly-breakdown">
            <h2 id="weekly-breakdown" className="text-xl font-semibold tracking-tight text-[var(--ink)]">
              {filter === "playoffs" ? "Round breakdown" : "Weekly breakdown"}
            </h2>
            <p className="mt-1 text-sm text-[var(--muted)]">Records are wins–losses–pushes. Win rate excludes pushes.</p>
            <div className="mt-3 space-y-2.5 md:hidden">
              {weeks.map((item) => (
                <article key={`${item.season}-${item.week}`} className="rounded-lg border border-[var(--border)] bg-white p-3.5">
                  <div className="mb-3 flex items-center justify-between gap-2">
                    <strong>{item.playoffRound ?? `Week ${item.week}`}</strong>
                    {season === "all" ? <span className="text-xs font-semibold text-[var(--muted)]">{item.season}</span> : null}
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    <WeekRecord title="Spread" record={item.summary.spread} locks={item.summary.spreadLocks} />
                    <WeekRecord title="Total" record={item.summary.total} locks={item.summary.totalLocks} />
                  </div>
                </article>
              ))}
            </div>
            <div className="mt-3 hidden overflow-x-auto rounded-lg border border-[var(--border)] bg-white md:block">
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-slate-50 text-xs uppercase tracking-wider text-[var(--muted)]">
                    {["Season", "Week or round", "Spread", "Spread locks", "Total", "Total locks"].map((heading) => (
                      <th key={heading} scope="col" className="px-4 py-3">{heading}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {weeks.map((item) => (
                    <tr key={`${item.season}-${item.week}`} className="border-b border-slate-100 last:border-0">
                      <td className="px-4 py-3 text-sm text-[var(--muted)]">{item.season}</td>
                      <th scope="row" className="px-4 py-3 font-semibold">{item.playoffRound ?? item.week}</th>
                      <td className="numbers-tabular px-4 py-3">{recordLabel(item.summary.spread)} · {winRateLabel(item.summary.spread)}</td>
                      <td className="numbers-tabular px-4 py-3">{recordLabel(item.summary.spreadLocks)}</td>
                      <td className="numbers-tabular px-4 py-3">{recordLabel(item.summary.total)} · {winRateLabel(item.summary.total)}</td>
                      <td className="numbers-tabular px-4 py-3">{recordLabel(item.summary.totalLocks)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </main>
  );
}

export function ResultsEmptyState({ league }: { league: FootballLeague }) {
  return <main className="mx-auto max-w-3xl px-4 py-14 text-center sm:px-6"><div className="rounded-lg border border-[var(--border)] bg-white p-6"><p className="text-sm font-semibold text-[var(--accent)]">Graded performance</p><h1 className="mt-2 text-3xl font-bold tracking-tight">{league === "nfl" ? "NFL" : "College Football"} results</h1><p className="mx-auto mt-3 max-w-lg text-sm leading-6 text-[var(--muted)]">Results will appear here after games have been completed and graded by the model workflow.</p></div></main>;
}
