# Sports models frontend

This Next.js App Router app displays weekly NFL and college football predictions, graded results, model explanations, and NBA first-basket pick history. Its server components call the read-only FastAPI endpoints. The browser handles searching, filtering, and device-local favorites.

## Local development

Use Node 20.19+ on the 20.x line, 22.12+ on 22.x, or 24+. From the repository root, install the locked dependencies and create the frontend's local configuration.

```sh
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

The app listens at `http://127.0.0.1:5173`. The example points `ENDPOINT` at the direct FastAPI server on port 3000. Use `make backend` in another terminal from the repository root to start it. When using a protected API, set `AUTHORIZATION_TOKEN` to its read credential. Both variables belong in the server environment. Use SSH forwarding to access the Studio server from another device.

The repository root also provides these launch commands.

| Command | Backend used by Next.js |
| --- | --- |
| `make frontend` | The configured `ENDPOINT` |
| `make frontend-local` | Direct FastAPI at `http://127.0.0.1:3000` |
| `make frontend-sam` | Local SAM API at `http://127.0.0.1:3001` |

## Routes and data contracts

| Route | What the reader sees |
| --- | --- |
| `/models/nfl`, `/models/cfb` | Favorites, spread and total Locks, then all games in kickoff order |
| `/models/{league}/results` | Weekly, playoff round, season and all-time records for spread and total picks, including Locks |
| `/models/{league}/how-it-works` | The league's complete model explanation |
| `/models/nfl/insights` | Power rankings and offensive and defensive EPA charts |
| `/models/nba?bankroll=500` | First-basket pick history, newest dates first and grouped by sportsbook within each date, with sortable columns and suggested stakes |

The league tabs expose NFL and CFB. NBA is accessible by its direct URL. The site root opens NFL games and the legacy `/models/info` route redirects to the NFL methodology.

- **Current games.** The server fetches picks and supplemental `?latest=true` grades in parallel. It filters grades by `(year_week, game_id)` before sending the matching rows to the dashboard. A missing slate displays an empty state. A failed grades request still allows picks to render. The results pages surface non-404 upstream failures. **Try Again** re-fetches the failed server route at the same URL.
- **Results.** The results routes aggregate the history on the server and send weekly, season, and all-time records to the browser. The season filter uses `?season=`. Unknown values select the latest available season. Add `phase=regular` or `phase=playoffs` to filter by competition stage. Both filters support reload, Back and Forward. Use the nullable `playoff_round` returned by the API for the current header, round names and phase grouping. Recompute filtered win rates from the summed decisions across matching weeks. Records use wins–losses–pushes. Win rate excludes pushes and displays `N/A` when there are no decisions.
- **Times and caching.** Football kickoffs arrive as `America/New_York` wall time in `YYYY-MM-DD-HH:MM`; model update times identify instants. The hydrated UI uses the device timezone for both and includes the timezone abbreviation on updates. Server data requests have a 20-second deadline, reduced to five seconds for supplemental grades. Development uses uncached fetches. Production requests the latest data at five-minute revalidation intervals.
- **NBA stakes.** The bankroll input keeps decimal precision in the URL and preserves other query parameters. Invalid or negative amounts size bets using a zero bankroll. The [NBA archive](../archive/nba/README.md) describes the historical training notebook.

## Dashboard behavior and accessibility

Use the shared football components under `app/models/_components/expected-points/`. The mobile view uses expandable games and a horizontally scrollable Lock rail. Desktop presents a semantic table with model details on focus or hover. CFB displays each game once. A cross-conference game matches either team's conference.

Search accepts team names, abbreviations, aliases, and CFB conferences, with or without accents. Selecting a game focuses its visible details control. Favorite teams are stored by league under `sports-models:favorites:v1`. When storage is unavailable, the manager explains that selections last until reload.

Keep 44px interaction targets, eight-pixel card radii, and the blue `#0B5FCC` accent. Tag Locks by market. Once a game is graded, show the final score and give each market its own outcome text and outline. Show a spread result from the picked team's perspective and a total as the combined score. Use green for wins, red for losses, and a neutral treatment for pushes. Only Locks receive the matching fill.

Dialogs focus the search field, contain Tab navigation, and close with Escape, returning focus to the opener. Mobile dialogs follow the visual viewport and lock page scrolling while the keyboard is open. Keep the favorite manager's search field visible and scroll its result list back to the top for a new query.

## Team assets and methodology

`app/lib/team-data.ts` resolves the generated catalogs in `app/generated/`. Logos are served from `public/teams/{league}/`, with a monogram fallback. Preserve team IDs used in stored favorites. From the repository root, run the target for the catalog you need.

```sh
make sync-nfl-teams
make sync-cfb-teams YEAR=2026
make sync-football-teams YEAR=2026
```

The CFB sync reads `CFBD_API_KEY` from the repository root's `.env`. NFL uses the nflverse team catalog. Review and commit the changed local assets and manifests. Team logos are local; NFL methodology and insights also reference published chart images.

Edit [NFL methodology](content/nfl-how-it-works.md) and [CFB methodology](content/cfb-how-it-works.md) for changes to the model readers use. The shared renderer supports headings through level three, lists, links, inline code, and responsive images. On a version change, check the complete explanation against the league recipe, including inputs, training history, opponent adjustment, confidence, Locks, update timing, and limitations. Coordinate publication with the backend release. The [evaluation and release guide](../docs/expected-points-backtesting.md#from-an-improvement-idea-to-a-release) owns the release preparation workflow.

## Verification and deployment

From `frontend/`, run the following checks. Playwright starts its own mock API on port 4010 and app on port 5173. Stop other development servers on those ports first. The browser suite blocks requests to outside hosts, including live chart images.

```sh
npm run lint
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

After an API schema change, start the local backend on port 3000, run `npm run codegen` in `frontend/`, and review `app/types/generated/openapi.ts`. The generated schema includes administrative endpoints. The public app requires only read access.

Vercel uses `frontend` as the project root and the Next.js preset. Configure `ENDPOINT` and `AUTHORIZATION_TOKEN` for Preview and Production. Data pages render on request. Inter is bundled locally, so building the app requires neither a live model endpoint nor a font service.

The scoped `minimatch` override in `package.json` keeps the ESLint TypeScript parser on the patched matcher. Revisit it when updating `@typescript-eslint/typescript-estree` and rerun lint and the frontend suite.
