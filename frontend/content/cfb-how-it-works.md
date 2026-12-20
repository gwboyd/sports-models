# CFB Expected Points Model

This page describes the **3.0 methodology**. Each saved pick keeps the model version that produced it, so historical results can include earlier versions.

The model predicts **how many points each college football team should score in a matchup**. Those expected scores produce a projected spread and total, which are compared with sportsbook lines to select a side and an Over or Under. Separate probability models estimate how likely each displayed pick is to hit.

College football teams face very different schedules. The model accounts for opponent strength, combines several measures of offensive and defensive efficiency, and trains on games beginning in **2018**. The **2020 COVID season is excluded** from training and team-strength calculations. Efficiency history begins in 2017 to give the earliest training games background information.

## Which games count

Regular-season forecasts use regular-season history. For the College Football Playoff (CFP), the model pools eligible regular-season games with earlier CFP games. That gives it a larger training sample than playoff games alone. The 2020 exclusion still applies. **Other bowl games are excluded** from training, Elo ratings, efficiency history and predictions.

A bowl counts only when the schedule identifies it as a CFP round between two FBS teams. The first round, quarterfinals, semifinals and national championship each get a separate forecast. Earlier four-team brackets have only semifinals and a title game. January games belong to the season that started the previous fall.

## From expected scores to picks

Suppose the model projects a team to win by seven points and the market spread is that team -3.5. The spread pick is **that team -3.5**. If the projected total is 55 and the market total is 51.5, the total pick is **Over 51.5**. The displayed line is the line used to grade the pick.

The model uses the median of available eligible sportsbook lines as its market reference. It chooses a direction against that consensus, then looks for a favorable execution line within the largest group of providers whose quotes are within two points of one another. This limits the influence of an isolated outlier quote. If the projected total exactly equals consensus, the direction is Over and normal line shopping follows. An execution line equal to the projection has zero model edge and, when the probability model is ready, 50% resolved-win probability; a more favorable execution quote can create a real edge. A final score exactly on the displayed line still grades as a push.

A game must include at least one FBS team and have an eligible sportsbook spread and total to receive a prediction. Regular-season FBS–FCS games can qualify. Nonpositive totals are invalid. A market with only one supporting provider can appear as a pick but cannot qualify as a Lock; Locks require corroborating quotes from at least two providers. If the supported quote cluster lies on the unfavorable side of the model projection, the consensus-selected pick remains visible but its negative execution edge prevents it from becoming a Lock.

## Team efficiency and matchup context

The score model uses three measures for both offense and defense:

- **Predicted Points Added (PPA):** The scoring value associated with plays, based on expected points in the game situation.
- **Success rate:** How consistently an offense produces successful plays, or a defense prevents them.
- **Explosiveness:** The scoring value of successful plays, capturing how much impact those plays have.

These measures describe different aspects of performance: overall value, consistency, and impact. They are adjusted for opponents and smoothed across past games. The model also uses pregame Elo ratings, whether the matchup is a conference game, the day of the week, and points implied by the market. Elo summarizes team strength from past game results. Its weekly snapshot uses only completed games available before the first kickoff of that week, including an eight-hour allowance for results. If a team plays twice in the same recorded week, both forecasts use that earlier snapshot; the first result cannot inform a forecast made before it happened.

## How the score model learns

The score model fits a ridge regression to each team's actual points. With home spread `s` and total `t`, the market implies `(t-s)/2` points for the home team and `(t+s)/2` for the away team. For example, a home favorite at -3 in a game with a 45-point total implies scores of 24 and 21. The model learns how much weight to give those estimates alongside the football inputs.

The forecast is `max(0, intercept + sum(weight × input))`. The zero floor keeps predicted scores nonnegative. Researchers can test the market's contribution by refitting the model without sportsbook inputs. Both versions use market lines afterward to select and grade picks.

Ridge penalizes large coefficients so weak or noisy inputs receive smaller weights. The model selects the penalty and how strongly to shrink the team-performance inputs using one chronological validation split inside the earlier training history. It can reduce the entire team-performance group to zero when that earlier validation favors market and context inputs. These choices are made again as training history grows; they are not chosen from the upcoming games.

Each game contributes a home-team and an away-team scoring example. Both examples stay together in every chronological split, and team-specific inputs rotate with the team being predicted. A home/away indicator lets the model learn venue context independently of the lines. Numerical inputs use medians and scales fitted only on the training partition, with indicators for missing values. Categorical inputs use a separate missing category; an unseen category can be handled without learning from the prediction slate.

A separate, later score holdout supplies confidence-training forecasts. Before each historical week in that holdout, the score model refits on the games available then using the already selected settings. It does not retune on the holdout. Earlier holdout results can inform later weeks only after they become available. A later confidence-health tail checks the probability and Lock selection process. Historical fitting assumes results become available eight hours after kickoff, and split boundaries allow that gap. Finally, the score model refits on eligible completed games before forecasting the upcoming slate. Ordinary training also applies the eight-hour availability guard at the prediction timestamp; an earlier week label cannot admit a postponed or still-unavailable result. The feed's completion status is also respected: partial scores from unfinished games cannot become training outcomes, update team ratings or efficiency history, or grade saved picks. Unfinished games remain on the schedule.

## Opponent adjustment with ridge regression

The same offensive performance means something different against a strong defense than against a weak one. For each efficiency metric, a **ridge regression** estimates offense and defense effects together, while accounting for venue and the FBS/FCS distinction:

**Observed efficiency ≈ average efficiency + offense effect + opposing defense effect + venue effect.**

This is a joint fit across earlier games. It handles the circular relationship between offense and defense without first assuming that either set of ratings is already correct. Ridge penalizes large effects, so estimates with little supporting evidence stay closer to neutral.

The model removes **half** of the estimated opponent effect from a historical performance. An offense gets more credit for producing against a difficult defense and less against an easy one; a defense is assessed against the offenses it faced. Applying half the correction keeps observed performance influential when opponent estimates are uncertain.

For illustration, if an opposing defense is estimated to inflate PPA by 0.10 points per play, an observed 0.20 becomes 0.15 after adjustment. The resulting efficiency history is smoothed before it enters the score model.

Opponent adjustment and score prediction are separate ridge fits. The first estimates the difficulty of past opponents; the second learns how the resulting matchup inputs predict team points.

### FBS and FCS opponents

FBS teams receive individual offense and defense estimates. FCS teams share a pooled offense estimate and a pooled defense estimate because the data available for individual FCS teams is more limited. The model learns these effects from the available history rather than assigning every FCS game a fixed penalty.

Pooling lets FCS matchups contribute without treating a handful of observations as a reliable individual rating. It also means the model does not distinguish stronger and weaker FCS teams through these opponent effects. That is a limitation of this version.

### Beginning of the season

The model carries earlier seasons into the opponent-rating fit with decreasing weight. Each season back halves a game's weight: 0.5 for the previous season and 0.25 for two seasons back, relative to a current-season game. Excluded 2020 games never contribute, and the discount follows calendar seasons even across that gap.

Ridge pulls poorly supported effects toward neutral, and an opponent without an estimated effect receives a neutral correction. This gives the model a starting point before many current-season games exist, but it cannot fully capture changes from the transfer portal, coaching moves, or player departures. Player-specific inputs are a future direction rather than part of this adjustment.

### Recent form and information timing

Adjusted game performances feed exponentially weighted moving averages, which give recent games more influence. The smoothing span is the larger of ten games and the target week number. Older games can still contribute; ten is not a hard cutoff on the number of games used.

Opponent ratings and efficiency history use only completed games whose results are available before the opening kickoff of the target game week, allowing more than eight hours after each historical kickoff. Earlier performances are reassessed as new weeks provide more evidence about opponents. No future game is used to construct an earlier week's efficiency inputs.

## Pick win probability and Locks

The probability layer uses chronological forecasts for games that were outside the score model's training sample when predicted. It measures errors in the projected margin for spreads and in the projected combined score for totals. Each forecast is refreshed using the earlier history available at that historical week, keeping its own outcome out of training.

Let `e` be the model's advantage in the selected pick's direction at the displayed execution line, and `F(|e|)` the fraction of earlier absolute prediction errors smaller than that advantage. The estimated resolved-bet win probability is `q = 0.5 + 0.1 × sign(e) × F(|e|)`. A positive advantage increases confidence; an adverse execution quote lowers it below 50% and cannot qualify as a Lock. The estimate is shrunk 80% toward 50%, using the same conservative probability rule as NFL. This assumes a symmetric error distribution that remains relevant to the next matchup. It is an approximation, not proof of perfect calibration. Fewer than 100 resolved examples or fewer than 25 wins or losses triggers a shrunken historical-rate fallback with no Locks.

At assumed −110 pricing, a one-unit win earns about 0.909 units and a loss costs one unit. With estimated push probability `s`, expected profit is `(1-s) × [0.909 × q - (1-q)]`. Push estimates use earlier integer-line outcomes. Actual prices can change the value of a pick. The probability applies to the displayed spread or total. A team's chance to win the game outright is a different question.

**Regular season.** The model ranks supported spread and total picks together by estimated win probability, breaking ties by expected profit, edge and stable game identifiers. It targets three Locks across both markets. Those three can fall below estimated break-even. The model keeps the original probabilities and can select fewer when support or training history is insufficient. Additional Locks require at least 57% estimated win probability, with a cap of ten combined. Each market needs two corroborating sportsbook quotes.

**Playoffs.** There is no minimum. A pick needs at least **52.5%** estimated win probability on decisions excluding pushes, positive estimated profit at −110 and the usual model and quote support. Qualifying picks rank by estimated profit. The 57% threshold after three and the ten-Lock cap still apply. A championship game offers only two markets, and both can miss the cutoff.

A saved Lock under kickoff protection keeps its original version and counts toward the limit even if that game leaves the next refresh. A Lock can lose.

## Prediction updates and results

A playoff forecast waits for confirmed opponents and available lines. If a matchup is missing when the round first appears, it can join a later refresh before kickoff. Check [playoff results](/models/cfb/results?season=all&phase=playoffs) to see graded picks by round.

During the active season, scheduled refreshes run daily at 5:00 AM Eastern. On game days, additional refreshes occur one hour before the first game in each occupied kickoff window: before 2:00 PM, 2:00–6:59 PM, and 7:00 PM or later, all Eastern. Offseason refreshes run weekly once a future slate is available.

Saved picks are preserved when their games enter the 30-minute kickoff protection window. No new prediction is created at or after kickoff. The site displays kickoff and update times in your device's timezone.

Completed games are graded on the next successful model update. The accompanying grading update also checks final saved picks when prediction refreshes have stopped, so the last slate can be graded without waiting for next season. It requires final scores and at least eight hours after kickoff, and leaves the original predictions unchanged. [Results](/models/cfb/results) show historical spread and total performance. A pick keeps the version that generated it even when a newer model later grades the result.

## Limits of historical evaluation

CFP history is small and spans two bracket formats. An entire round may contain only one or two games. A few outcomes can change a round's record sharply, and the model cannot establish a reliable playoff betting edge from that sample.

Walk-forward comparisons recreate weekly decisions using currently available historical feed values. They cannot recover every intraday line, injury update, or later data correction exactly as it appeared at the time. Repeated experiments on the same seasons also create selection risk. Score-error improvements and past winning records support model development, but neither guarantees that the next season will improve or be profitable.

## Glossary

**Model spread:** The scoring margin implied by the expected scores.

**Market reference:** The median eligible sportsbook line used to choose the pick's direction.

**Execution line:** The displayed sportsbook line used to measure the edge and grade the pick.

**Pick win probability:** The estimated chance that the selected spread or total pick hits.

**Lock** — A highlighted spread or total that meets the selection rules for its week or playoff round. A regular-season Lock can have negative estimated value.
