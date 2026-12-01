# Engineering audit · November 30, 2026

The audit started from `a5cdb47` plus the Studio checkout’s existing edits. Local commit `c627c44` captures those edits as the review baseline. Compare the audit branch against that commit to see the fixes from this pass.

## Prioritized findings

Impact reflects the consequence for users, data, or operations. Risk reflects the scope and difficulty of changing and validating the affected behavior.

| Priority | Finding and evidence | Impact | Confidence | Change risk | Disposition |
| --- | --- | --- | --- | --- | --- |
| 1 | The API accepted the old example key as configured. An enabled localhost flag also granted local permissions inside a deployed Lambda runtime. | High | High | Low | Fixed. Runtime and deployment reject placeholder keys. The auth shortcut is limited to local execution and SAM. |
| 2 | Local coordinator invocation reached Scheduler and database initialization. A custom notebook client label could also skip the documented non-AWS write confirmation. | High | High | Low | Fixed. The coordinator checks runtime before opening clients. All enabled non-AWS notebook writes require the exact confirmation. |
| 3 | A batch containing only retained picks from an older recipe set the executing release’s live timestamp. That timestamp participates in deployed baseline selection. | High | High | Low | Fixed. Activation requires a persisted pick attributed to that release. Tested old-only and mixed batches. |
| 4 | A postponed game could be assigned a grading job for its feed week instead of the saved pick week. An existing result for the same game on another slate could suppress its grade. | High | High | Medium | Fixed. The plan and reads use the saved slate, final scores match by game ID within the season, and stored results use the composite key. Incomplete score observations are excluded. |
| 5 | A missing checksummed holdout counted as a cache hit and silently downgraded exact Lock replay. Equivalent historical market lines stored under different column names also failed preflight. | High | High | Low | Fixed. Missing declared evidence stops reuse. Comparison normalizes market aliases, checks the actual values, and retains each artifact’s original fingerprint. |
| 6 | The dependency audit reported advisories for Pillow 11.0.0 and PyArrow 20.0.0. Patched CPython 3.11 ARM64 wheels require glibc 2.27 and 2.28, respectively. The current Lambda base uses glibc 2.26. | High potential | High | High | **Open.** The coordinated Linux runtime, pandas, and native-library upgrade needs a separate approved change and target-container validation. See the [runtime upgrade notes](../README.md#pending-native-library-security-upgrades). |
| 7 | The NBA bankroll field normalized partially typed decimals. Rapid typing could also render an older URL value, changing the suggested stake. | High | High | Low | Fixed. The input keeps the current keystroke and synchronizes browser history. Browser coverage checks the dollar amounts after typing, reload, Back, and Forward. |
| 8 | Implicit dotenv discovery could load an ancestor checkout’s configuration. The Docker context also admitted local root files beyond the runtime inputs. | High | High | Medium | Fixed. Python loads the current checkout’s root environment. Root build inputs are allowlisted and both Docker context implementations were checked against the required files. |
| 9 | Invalid dates and duplicate player/date rows produced server errors on NBA upload, and non-finite numeric inputs could reach persistence. Fractional and boolean scheduler inputs could become a different integer week. | Medium | High | Low | Fixed. Invalid NBA batches return 422 and preserve existing data. The dispatcher rejects invalid numeric input before plan lookup. |
| 10 | Grading-only jobs read historical picks and results for the entire league. Importing the coordinator also loaded the model inspection transformer and its training dependencies. | Medium | High | Low | Fixed. Both grading reads are scoped in SQL. A fresh Studio coordinator import dropped from about 0.82 s and 183 MiB to 0.36 s and 113 MiB in the local before/after measurement. |
| 11 | The production frontend build failed when the Google Fonts service was unreachable. | Medium | High | Low | Fixed. Inter’s two existing weights use a licensed, lockfile-pinned package. |
| 12 | Football routes repeatedly reconstructed time zones while sorting fixed-format timestamps and built unused Lock lists. Expanded graded market details omitted whether the pick itself won, lost, or pushed. | Medium | High | Low | Fixed. The routes sort the canonical Eastern timestamps once. Market details display the grade, including when the picked team won outright but failed to cover. |
| 13 | The backend environment example needed quoting for shell use. Local env variants lacked a root Git exclusion. Setup documentation had a machine-specific link and an unnecessary system certifi installation. | Low | High | Low | Fixed. Examples are usable with the documented setup, credential files stay ignored, and documentation points to the checkout and its pinned Python package. |

## Verification

| Check | Baseline | Final |
| --- | --- | --- |
| Python tests | 525 passed. The synthetic Papermill test required loopback sockets. | 546 passed, including notebook preparation, tracking, API, scheduler, database, and release workflow tests. |
| Frontend unit and browser tests | 28 unit tests and 14 browser tests passed against fixtures. | 28 unit tests and 15 browser tests passed. Browser coverage includes keyboard entry, navigation history, mobile layout, favorite storage failures, dialogs, and graded cards. |
| Frontend lint, type check, production build | Lint and types passed. The build passed with Google Fonts available and failed with font access blocked. | ESLint, TypeScript, and the Next.js production build passed with bundled fonts. |
| Public API contract | Checked against the generated TypeScript contract. | Local FastAPI OpenAPI output regenerated the checked-in TypeScript file byte for byte. |
| Database | Existing tests used mock connections. | Applied setup SQL twice to disposable PostgreSQL 17.12. Checked RLS and browser-role schema privileges, scoped slate reads, recipe activation, scheduled transaction rollback, and NBA replacement rollback. |
| Packaging and static checks | Reviewed Docker, SAM, release scripts, dependency pins, and local execution instructions. | BuildKit and Docker SDK context filters include all required Python modules, both notebooks, and the selected CFB archive inputs. CloudFormation lint, core Ruff correctness checks, dependency consistency, and diff whitespace checks passed. |
| Dependencies | Checked public package advisories for the installed Python environment and the frontend lockfile. | npm reported zero advisories. Python findings remain on the two native packages listed above. |

The PostgreSQL checks used a private Unix socket. Browser tests used loopback fixtures with externally hosted chart requests blocked. The model recipes and version manifest have no changes in this pass. Historical model comparisons and production notebook updates were outside this verification.

The Studio had neither SAM CLI nor Docker Engine. Target ARM64 Lambda image execution remains a release verification item. Static template and context checks passed. The Python suite still emits dependency and pandas deprecation warnings, which are relevant to the pending runtime upgrade.
