# Frontend

Next.js frontend for viewing NFL, CFB, and NBA model outputs.

## Setup

Install dependencies:

```shell
npm install
```

From `frontend/`, copy `.env.example` to `.env` or `.env.local`. The local defaults are

```shell
ENDPOINT=http://127.0.0.1:3000
AUTHORIZATION_TOKEN=
```

- `ENDPOINT` is the backend base URL Server Components call
- `AUTHORIZATION_TOKEN` is sent as the backend `Authorization` header when present
- Both values are server-only. Do not rename either with a `NEXT_PUBLIC_` prefix.

## Local Testing

Run the frontend using the values in `frontend/.env`:

```shell
make frontend
```

That is the right choice when `frontend/.env` points at a deployed API.

Override the backend target for direct local backend testing:

```shell
make frontend-local
```

That uses `http://127.0.0.1:3000`.

Override the backend target for local SAM testing:

```shell
make frontend-sam
```

That uses `http://127.0.0.1:3001`.

If you prefer not to use `make`:

```shell
npm run dev
```

The frontend dev server binds to `127.0.0.1:5173`, leaving port `3000` available for FastAPI. Use SSH forwarding
to reach it from another machine.

The complete frontend toolchain requires Node.js `20.19+` on Node 20, `22.12+` on Node 22, or Node 24 and newer.
The package engine range includes the test tools' requirements as well as Next.js.

Useful routes:

- `http://127.0.0.1:5173/models/nfl`
- `http://127.0.0.1:5173/models/nfl/results`
- `http://127.0.0.1:5173/models/nfl/how-it-works`
- `http://127.0.0.1:5173/models/nfl/insights`
- `http://127.0.0.1:5173/models/cfb`
- `http://127.0.0.1:5173/models/cfb/results`
- `http://127.0.0.1:5173/models/cfb/how-it-works`
- `http://127.0.0.1:5173/models/nba?bankroll=500`

`/models/info` is retained as a redirect to `/models/nfl/how-it-works`.
The NBA route remains directly accessible, but its global navigation tab is temporarily hidden. The visible product
navigation is limited to NFL and CFB.

## Football UI

NFL and CFB share a mobile-first expected-points dashboard. Each slate is presented by game, with favorites first,
separate spread/total lock cards second, and the full chronological game list last. Desktop uses a semantic game
table; mobile uses expandable game cards. CFB games appear once and can be filtered by either team's conference.

Kickoff and model-update times are displayed in the browser device's timezone, including the applicable seasonal
timezone abbreviation on update timestamps. NFL and CFB share one kickoff contract: `date_time` is an
`America/New_York` wall-clock value in `YYYY-MM-DD-HH:MM` format, including daylight-saving transitions. Server
rendering starts in the shared source timezone, then switches to the device timezone after hydration without creating
a hydration mismatch.

The shared visual system is intentionally dense and restrained: neutral canvas and surfaces, eight-pixel card
corners, minimal shadows, and a custom electric ink blue (`#0B5FCC`) for interactions and lock emphasis. Lock and qualifying
favorite cards use a medium-blue outline and compact labels instead of a separate warning color. Keep 44px touch
targets even when reducing surrounding padding.
Favorite cards lead with larger spread and total pick blocks above the model score; each qualifying market receives
its own blue outline. The same market-level blue outline identifies locks in mobile all-game cards.

Favorites are device-local and stored under `sports-models:favorites:v1`, separated by league. Search covers the
current league slate and matches team names, abbreviations, aliases, and CFB conferences.
If browser storage is blocked or full, favorites remain usable in memory until reload and the manager explains
that they cannot be saved. Both storage reads and writes are guarded.
Favorite cards with a qualifying spread and/or total use the same light-blue outline as lock cards and display a
separate compact tag for each qualifying market.
When a current-slate game has a graded result, every presentation of its individual market pick uses a green win or
red loss outline. Standard picks remain unfilled, while locks add a light matching fill and retain a lock label.
Pushes use the same outlined-versus-filled distinction in neutral colors, and expanded model details state outcomes
in text as “Pick won,” “Pick lost,” or “Pick pushed.” Results are matched to current picks by `year_week` and `game_id`.
Graded cards replace their now-obsolete kickoff label with a compact `Final` status and the away/home final score.
This applies to favorites, lock cards, mobile game cards, and the desktop game-status column.
Current-picks pages treat results as supplemental data, so they still render ungraded picks if that request temporarily
fails; the dedicated results pages continue to surface non-404 upstream failures.
Current-slate pages render an empty state for a picks API `404`, including NBA. The football server pages filter
graded results to matching current-slate keys before passing them to the browser, avoiding historical payload growth
in the client props. They request `?latest=true` so historical rows are also excluded from the upstream response.
Results endpoints additionally accept validated `season` and `week` filters; omitted filters retain the full-history
response used by dedicated results pages. Server requests have a 20-second deadline, shortened to five seconds
for supplemental current-slate results so a stalled results service cannot hold up picks indefinitely.
Each finalized market states the relevant actual result in plain text: spreads use the picked team's perspective,
such as `Final: SAC lost by 11` or `Final: NDSU won by 26`, while totals show only the combined score, such as
`Final: 66`. Final favorite and lock surfaces omit their pregame-only detail blocks; expandable and hover details
retain deeper model context.
The slate header exposes only the game-search field; favorite-team management opens from the Favorites section's
`Edit teams` action. The manager keeps its search field fixed above an independently scrolling result list and resets
that list to the top whenever the query changes. Mobile sheets lock the document for their full open lifetime and
follow the browser's visual viewport, keeping filtered results above the iOS software keyboard.
Dialogs move focus to their search field, contain Tab/Shift+Tab navigation, close with Escape, and restore focus to
the opener. Section labels reference their visible headings. The NBA table supports keyboard sorting with announced
sort direction. The bankroll field supports typing decimal amounts, retains the entered precision in shareable URLs,
and preserves unrelated URL parameters. Invalid or negative URL amounts size bets using a zero bankroll.

Team metadata is generated into `app/generated/cfb-teams.json` and `app/generated/nfl-teams.json`; the shared resolver
in `app/lib/team-data.ts` consumes those files at build time. Logo images are cached under
`public/teams/<league>/`, so browsers never need to call CFBD, nflverse, or ESPN. Unmatched feed names and unavailable
assets retain the monogram fallback.

Refresh the 2026 CFB catalog from the repository root with:

```shell
make sync-cfb-teams YEAR=2026
```

The target loads `CFBD_API_KEY` from the root `.env`, calls the FBS teams endpoint, selects the standard 128px logo
when available, and atomically rewrites the deterministic manifest after caching the images. The bearer token is not
written into generated output. NFL uses the nflverse release catalog consumed by the model's
`nflreadpy.load_teams()` boundary:

```shell
make sync-nfl-teams
make sync-football-teams YEAR=2026
```

Commit changed manifests and logo assets after reviewing them. Re-running a sync is safe; unchanged manifests are not
rewritten, transient logo failures retain an existing cached file, and no account or runtime API credential is exposed
to the frontend.

The results routes use the existing pick-results responses. They calculate season-specific summaries from graded game
rows, keep the selected season in `?season=`, and show a designed empty state when results are not available. Summary
cards lead with spread and total locks, followed by all spread and total picks; there is no separate predicted-games
tile because every metric already includes its graded-pick count. Records without a win or loss show `N/A`, including
all-push records; the API represents those win rates as `null`. Public explanations are maintained in
`content/nfl-how-it-works.md` and `content/cfb-how-it-works.md`, served at each league's How It Works route and linked
from its navigation. Both pages use `ModelMethodology`, preserving nested headings, lists, links, inline code, and
responsive Markdown images. The NFL explanation retains the detailed former production Info-page content.

Write these pages as complete explanations of the current models, not release-centered narratives. Cover the
inputs, training, predictions, confidence, update behavior, and limitations alongside opponent adjustment.
For every model version change, review the relevant public Markdown alongside its `UNRELEASED.md` (or already
prepared `releases/vN.N.md`): update the
methodology version, shipped features, training window, opponent adjustments, limitations, confidence/lock rules,
and refresh timing. Remove completed future ideas. Review both pages for shared changes and coordinate frontend
publication with the backend model release. Mathematical explanations such as ridge regression belong here;
code paths, deployment steps, and backtest results do not. Release notes describe the differences, while these
pages describe the whole model. Operational instructions remain in developer READMEs. Large internal reports live
only in Git-ignored `.backtests/expected_points/reports/` at the repository root, alongside the existing detailed
comparison and experiment directories; they are not included in the site or pushed to Git.
Before the model change's original merge, run root `make prepare-model-release` and commit the resulting notes,
empty drafts, `model-versions.json`, and these methodology pages together. Git records a prepared release; Supabase
records deployment/live status. If model changes continue after preparation, reopen the consolidated draft from the
unpublished notes, update these methodology pages, and rerun preparation to amend that unpublished release. Nonblank
drafts block deployment. Backend deployment does not create another documentation commit.
Model Insights is limited to the live power-ranking and offensive/defensive EPA views. Power rankings come from a
supplemental LightGBM win classifier that averages home-and-away matchups; expected-points forecasts use ridge
regression. The dynamic moving-average explanation remains in How It Works.

## Checks

Typecheck:

```shell
npm run typecheck
```

Production build:

```shell
npm run build
```

Lint and unit tests:

```shell
npm run lint
npm run test
```

Browser tests use a local mock API and block browser requests to external hosts, including live chart images:

```shell
npx playwright install
npm run test:e2e
```

## Vercel

Keep `frontend` as the Vercel project root and allow Vercel to detect Next.js. Set
`ENDPOINT` and `AUTHORIZATION_TOKEN` in both Preview and Production environments.
NFL, CFB, and NBA pages render at request time while their backend data is cached for
five minutes. The production build also bundles Inter from the locked Fontsource package, so compilation needs no
model API or font service.

The football games pages fetch the current slate and supplemental results. Their results routes handle a missing
result set as an empty state, allowing the first season to launch before graded data exists.

## Generated API types

Regenerate `app/types/generated/openapi.ts` with `npm run codegen` against the current local backend after API changes.
The generated contract includes admin-only asynchronous current-slate update submission and
`GET /model-update-jobs/{run_key}`. These operational endpoints are not called by the public frontend; keep its
existing read-only credentials and UI.

The scoped `@typescript-eslint/typescript-estree` minimatch override supplies the patched 11.x matcher while
upstream still requires vulnerable 10.x. Remove the override when upstream accepts a patched release. Validate
with lint, TypeScript, unit tests, and the browser suite after changing it.
