# NBA game simulator: known limitations and roadmap

This covers every part of the engine as of 2026-12-13: Possessions, Minutes/Rotations, Usage, Scoring, Assists, Rebounds, SimulateGame and TeamOutcome. Each section lists what the part doesn't handle yet, then what to add, ordered from highest return on effort to lowest.

**Effort:** S = an hour to a day · M = a few days · L = a week or more.

**Impact:** how much it should move accuracy of win probabilities, spreads, totals and player lines.

## Start here: highest ROI across the whole engine

| # | Addition | Part | Why | Effort |
|---|---|---|---|---|
| 1 | Backtest harness | All | Shows which of the items below actually matter; without it every other change is a guess | M |
| 2 | Minutes variance per simulation | SimulateGame / Rotations | Fixed minutes make player stat ranges too narrow, so over/under probabilities are overconfident | S |
| 3 | Opponent defense in shooting and turnovers | Scoring | Every team currently shoots the same against the best and worst defenses | S–M |
| 4 | Home-court advantage | Scoring / SimulateGame | Worth a couple of points per game; currently zero | S |
| 5 | With/without usage when a player is out | Usage | Injuries are the main reason projections change day to day; redistribution is currently proportional | M |
| 6 | Blowouts and end-of-game behavior | SimulateGame | Starters play full minutes in blowouts; overtime is too rare and margins too wide | M–L |

## Assumptions to verify on your real data

These were tested only on synthetic data. Check each once:

- **Possessions:** your team logs have a `PACE` column.
- **All box-score classes:** `min` is decimal minutes, not `"MM:SS"` text.
- **ID formats match:** `gameId` / `game_id` match (strings with leading zeros, e.g. `"0022600101"`), and `personId` / `player_id` have the same dtype. Mismatches raise errors in most classes.
- **Free-throw labels:** `pbp.loc[pbp.actionType == "Free Throw", "subType"].value_counts()` shows the "Free Throw 1 of 2" style.
- **Assist text:** `pbp.loc[pbp.actionType == "Made Shot", "description"].str.contains(r"\d+ AST\)").mean()` is roughly 0.6.
- **Heave rows:** `pbp.loc[pbp.actionType == "Heave", "isFieldGoal"].value_counts()`. If heaves are flagged as field goals, exclude them in `usage.pbp_plays`.
- **Lineup names:** `Usage(box, pbp=...)` raises no "lineup names not in box scores" warnings.
- **Shot areas:** `Scoring(box, pbp=...)` raises no "unmapped shotArea" warnings.
- **Event order:** `actionNumber` is in time order within a game, and a rebound row's `teamId` is the team that got the rebound.
- **Credited share:** `Rebounds.league_rates()["credited"]` comes out somewhat below 1.
- **Import paths:** `assists.py` and `rebounds.py` import from scoring using your package's path.

## 1. Possessions

### Known limitations

- **Pace formula:** expected pace is `pace_A × pace_B / league`, with each team's pace as a recency-weighted average of its games. Offensive pace (how fast a team plays) isn't separated from defensive pace (how fast it makes opponents play).
- **No early-season shrinkage:** with few games played, team pace is noisy and isn't blended with last season or the league average.
- **No game-context adjustments:** rest, back-to-backs, playoffs and home/away aren't accounted for.
- **No injury effect on pace:** a missing tempo-setter doesn't change the projection.
- **Game-to-game variation:** it's a symmetric normal with a fixed SD (4.5), not one measured from your backtest. `SimulateGame.pace_sd` has to be kept in sync with `Possessions.sd` by hand.
- **Recency is measured in games, not days:** the half-life counts games, so a long injury absence doesn't age a team's data.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Backtest predicted vs actual possessions (MAE, residual SD), and set `pace_sd` from the residuals | Calibrates the noise every simulation uses | S |
| 2 | Early-season shrinkage toward last season or league pace | Removes the biggest errors in the first month | S |
| 3 | Separate offensive and defensive pace (seconds per possession for and against, from play-by-play) | Better matchups for teams with a fast offense but slow defense, or the reverse | M |
| 4 | Roster-aware pace: adjust for who's playing, using on/off pace from lineups | Captures tempo changes when key players sit | M |
| 5 | Rest, back-to-back and playoff adjustments | Real effects, but small | S |

## 2. Minutes and Rotations (your code)

I haven't seen this code. These are limitations of how SimulateGame uses its output.

### Known limitations

- Minutes are fixed in every simulation. Real starters' minutes vary by several minutes from game to game, so simulated player stat ranges come out too narrow.
- **No blowout adjustment:** starters don't sit in lopsided games.
- **No foul trouble or in-game injuries.**
- **Overtime minutes are shared proportionally:** in reality, starters play most of overtime.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Draw each player's minutes per simulation around the projection (e.g. normal, SD from history), clip at 0 and renormalize to 240 | Fixes overconfident player lines; the biggest win for props | S |
| 2 | Blowout rule: when the margin passes a threshold late in the game, shift remaining minutes to the bench | Starters' lines in mismatches are too high today | M (needs a game-clock proxy in SimulateGame) |
| 3 | Overtime minutes go to the top 5–7 players | Small, but improves star lines in close games | S |
| 4 | Foul trouble: shorten minutes for foul-prone players in some simulations | Adds realistic downside | M (needs a fouls model) |

## 3. Usage

### Known limitations

- **Injury redistribution is proportional:** when a player is out, everyone else's usage scales up by the same percentage. In reality the second option takes most of the star's shots.
- **Box-score estimate of on-court plays:** box-score mode assumes the team's plays are spread evenly over a player's minutes. Play-by-play mode fixes this, but depends on matching lineup names to the box score.
- **No garbage-time filter:** mop-up minutes inflate bench players' usage.
- **Flat prior:** everyone is pulled toward 20% usage, and new players start at 20%, regardless of role.
- **No lineups in the simulation:** each player's share of plays is the same all game, whoever else is on the floor.
- Recency counts games, not days.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | With/without usage from play-by-play lineups: measure how each teammate's usage changes with a star off the floor, shrunk toward the current estimate | The biggest accuracy gain on injury days | M |
| 2 | Garbage-time filter: drop plays late in games with large margins | Cleaner bench usage | S |
| 3 | Role-based priors (by minutes tier or position) and last-season carryover | Better numbers for new and low-minute players | S |
| 4 | Lineup-aware play selection: pick among the five on the floor | Needs a substitution model; large change | L |

## 4. Scoring

### Known limitations

- **No opponent defense:** shooting percentages, shot mix and turnover rate don't depend on the defense.
- **No home-court advantage.**
- **No putbacks or transition:** after an offensive rebound, the next play is a fresh random pick, not a likely putback at the rim. Plays after steals or defensive rebounds aren't more efficient.
- **No game situation:** end of game and end of shot clock don't change anything.
- **One turnover type:** turnovers aren't split into live-ball and dead-ball, which steals and transition will need.
- **Box-score free-throw shortcut:** in box-score mode, each FT trip has a flat 27% chance of a third free throw, standing in for and-ones and 3-shot fouls.
- **Play-by-play simplifications:** technical free throws aren't simulated (a fraction of a point per game), missed and-one free throws are dead balls, and shots with an unmapped `shotArea` are dropped.
- **Fixed priors:** they're a set number of attempts toward the league average. 3P% stays noisy for low-volume shooters even so.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Opponent adjustment: scale each zone's FG% and the turnover rate by the opponent's allowed rate relative to league average (multiplicative, like the pace formula) | Largest missing matchup effect | S–M |
| 2 | Home-court advantage: an efficiency multiplier measured from home vs away points per possession | Cheap; directly moves spreads | S |
| 3 | Putbacks after offensive rebounds: higher chance the rebounder takes the next play, as a rim shot | More realistic big-man scoring and offensive rebound value | S–M |
| 4 | Live-ball vs dead-ball turnovers, from play-by-play | Needed for steals and transition | S |
| 5 | Transition boost after live-ball turnovers and defensive rebounds | Real efficiency gap between transition and half-court | M |
| 6 | Priors from the player's last season instead of league average | Better early-season shooting | S |
| 7 | Technical free throws and live rebounds on missed and-ones | Very small | S |

## 5. Assists

### Known limitations

- **The passer doesn't depend on the shooter:** no pairings, so a center's dunks aren't more likely to be assisted by the point guard.
- **Injuries behave differently by mode:** with a top passer out, box-score mode lowers the team's assisted share, while play-by-play mode keeps it and spreads his assists across teammates. The truth is likely in between.
- **Box-score mode ignores shot type:** a make has the same assisted chance whatever the shot.
- Assist detection depends on description text in the `(Name N AST)` form (see the checklist above).
- **No lineups:** passers are weighted by minutes, not by who's actually on the floor.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Check the assist detection rate on real data | Catches a silent failure | S |
| 2 | Playmaker-out adjustment: when a high-assist player is out, partly lower the team's assisted share and boost the next passer | Better assist lines on injury days | M |
| 3 | Shooter–passer pairings, by matching the assister's name in the description to the lineup | Better assist props for duos | M |
| 4 | Opponent effect: defenses that reduce assists | Small | S |

## 6. Rebounds

### Known limitations

- **The rebounder doesn't depend on who shot or where:** bigs don't get more rim misses, guards don't get more long rebounds, and shooters don't get their own misses back.
- Miss-type factors are league-wide, not team- or player-specific.
- **League-wide team rebounds:** the share of misses with no player credited is one league number, and team rebounds use the same offense/defense split as player rebounds.
- **No blocks yet:** blocked shots should go to the defense more often or out of bounds.
- Missed and-one free throws are dead balls (from Scoring).
- **No lineups:** team strength is the minutes-weighted average of the rotation.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Connect to Blocks once built: blocked misses get a lower offensive rebound chance and more out-of-bounds | Keeps rebounds consistent when blocks are added | S |
| 2 | Player rebound weights by miss type, from play-by-play (bigs on rim misses, guards on threes) | Better rebound props | M |
| 3 | Putbacks (shared with Scoring #3) | Links offensive rebounds to second-chance points | S–M |
| 4 | Team-specific credited share | Small | S |
| 5 | Lineup-based rebounding | Needs lineups in the simulation | L |

## 7. SimulateGame

### Known limitations

- **No end-of-game behavior:** no intentional fouling, clock management or lead protection. In tests only about 2% of games went to overtime (about 6% of real games do), and margins were wider than real. Win probabilities likely come out a little too close to 50%.
- **No game clock:** each team gets the same fixed number of possessions, alternating. Overtime has a fixed possession count, about `pace × 5 / 48`.
- **No blowouts or garbage time.**
- Minutes and play shares are fixed for the whole game (see Minutes and Rotations).
- **No home-court advantage.**
- **No fouls, foul trouble or ejections.** No steals or blocks yet.
- **No team form:** a team's cold shooting night comes only from play-to-play randomness, with no shared game-level form. Check this in the backtest.
- **Speed:** it's plain Python at about 0.9 ms per game, so 10,000 simulations take about 9 seconds.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Backtest harness: run past games with `before=game_date`, then compare win probability calibration (Brier score, reliability plot), spread and total errors against actuals and closing lines, and player line hit rates | Ranks every other item by real impact | M |
| 2 | Minutes variance per simulation (Minutes and Rotations #1) | Biggest fix for player lines | S |
| 3 | Home-court advantage (Scoring #2) | Moves every spread | S |
| 4 | Steals and blocks, inside `_possession` using outcome and shot | Completes the box score | S–M |
| 5 | Game-clock proxy (possession number ÷ total gives the quarter), then blowout minutes and end-of-game fouling | Fixes the overtime rate, margin spread and starter minutes in blowouts | M–L |
| 6 | Game-level team form: a small per-game efficiency draw for each team, sized from the backtest | Only if the backtest shows score ranges too narrow | S |
| 7 | Speed: precompute random numbers, or use numba | Only if backtests are too slow | M |
| 8 | Lineups and substitution patterns | Unlocks lineup-specific usage, rebounding and assists | L |

## 8. TeamOutcome

### Known limitations

- The box score shows averages. For skewed stats like points the average differs from the median, so judge lines with `player_line`, not the box score.
- **Monte Carlo error:** probabilities from 10,000 simulations are within about ±1 percentage point (95%), and less precise for rare events.
- **Sides are just "home" and "away":** no team labels.
- **No odds conversion, no comparison against market lines, and no same-game combinations.**
- Team stats leave out team rebounds.
- Players with 0 projected minutes aren't in the simulation, so `player_line` raises `KeyError` for them.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Fair odds and edge: convert probabilities to American odds, remove the vig from market odds, report the edge | Turns projections into decisions | S |
| 2 | Save every projection with its inputs (date, lines, probabilities) | Feeds the backtest and tracks results over time | S |
| 3 | Same-game combinations: joint probabilities from the same simulations (e.g. player over and team win) | The simulations already hold the correlations | S |
| 4 | Report Monte Carlo standard errors next to probabilities | Shows when more simulations are needed | S |
| 5 | Team labels and formatted output | Readability | S |

## Cross-cutting: data, priors, speed

### Known limitations

- Priors pull toward the league average. No class carries over last season, so early-season and new-player numbers are rough.
- Half-lives count games, not days, in every class.
- Each class recomputes its rates from scratch on every run call (`player_rates(before)` in pandas). Fine for a daily slate, slow for full-season backtests.
- Regular-season data only by default. Playoff rotations and pace differ.

### Additions, highest ROI first

| # | Addition | Why | Effort |
|---|---|---|---|
| 1 | Cache rates per date (compute once per day, reuse for every game that day) | Makes season backtests practical | S |
| 2 | Last-season priors in every class (blend last season's rate in place of league average) | Better October–November projections | S–M |
| 3 | Tune half-lives and priors with the backtest | Probably the same values for every class today | S once the backtest exists |
