# NBA slate simulator

`nba_simulator_v2/main.py` takes the games that have not tipped, runs each layer, and prints a prop card. It does not place a bet and it does not call a sportsbook. `--paper` only marks the Stage 5 log row as paper.

From the repository root, with the virtualenv already installed:

```bash
.venv/bin/python -u nba_simulator_v2/main.py --n 10 --book novig --paper
```

`-u` prints each line as the run goes. `--n` is the maximum number of picks. `--book` is `pinnacle`, `fanduel`, `novig`, or `prophetx`. The default book is Pinnacle. DraftKings scrapes are overs only, so that book is refused. `--decision-ts` defaults to the current UTC time. `--n-sims` is the number of usage paths per game and defaults to 2000.

The same command runs the slate again. The card is whoever this scrape selects.

## What the terminal shows

Game state prints the Pinnacle line, the shifted mean margin, and the shifted mean total, then:

```text
margin_sd=12.5
total_sd=18
```

Those two widths are one league-wide prior from `nba_simulator_v2/00_game_state/config.yaml`. They are the same on every game. The line and the means change with that game's spread and total.

After the simulations, the report starts with the card. One line per pick, in selection order, using the roster name:

```text
card
 1  Jeremiah Fears NOP  AST under 5.5  price 2.38  model 0.682  shrunk 0.550  ev_lcb 0.259  stake 0.008
```

`price` is decimal odds. `model` is the simulated win probability. `shrunk` mixes that with the de-vigged market price. `ev_lcb` is the lower bound the selector ranked on. `stake` is a fraction of bankroll, because no bankroll amount is configured. A run with nothing eligible prints `card  empty`.

The rest of the print is the portfolio report: qualified count, stress, exposure, config, and reject counts. The pick file is `nba_simulator_v2/05_evaluation/reports/picks_<slate date>.csv`. The draw file is `draws_<slate date>.parquet` in the same folder.

## Workflow

1. **Board.** The newest Pinnacle props file, Pinnacle team file, and Rotowire lineup at or before the decision time. A game is kept when the tip is still ahead, the team file has a full-game spread and total, and Rotowire has that lineup.
2. **Game state.** The spread and total become a home margin and a game total. Latent shocks are drawn and are not passed to pace.
3. **Pace.** Expected possessions come from the market line, not from the shifted mean and not from the latent shocks.
4. **Rotation.** The minutes model trains through the day before the slate. Each usage path draws minutes from that model's q10–q90 quantiles and retargets the template. The team still sums to 240 player-minutes. A shorter draw takes that player off the floor.
5. **Usage.** The fitted possession model simulates that path's lineup. Personal fouls are 0, because this model does not simulate them. Points, rebounds, assists, threes, and the combo props come from the same draw.
6. **Prices.** `--book` supplies the prop prices. Other books are mapped onto the Pinnacle matchup for the same two teams so the draws still join. The spread and total stay on the Pinnacle team file. A ladder keeps the two-way main line. A price older than 15 minutes is `stale_price` and never reaches the card.
7. **Names.** Accents are folded. A trailing Jr, Sr, or roman numeral is ignored. A longer spelling is kept only when one roster player fits, so Alexandre Sarr joins Alex Sarr and Hugo González Peña joins Hugo González. An ambiguous name stays unmatched.
8. **Card.** Stage 4 prices the props on the simulated floor. The selector logs every candidate, then prints the card. The log is `nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite`.

Selector defaults, caps, the kill switch, and the stress definitions are in `nba_simulator_v2/05_evaluation/README.md`.

When the draws already exist, the selector can run without simulating again:

```bash
.venv/bin/python -u nba_simulator_v2/05_evaluation/select_props.py \
  --date YYYY-MM-DD --decision-ts 2026-11-30T21:00:00+00:00 \
  --n 10 --config nba_simulator_v2/05_evaluation/select_props.yaml \
  --book novig --paper
```

That command still needs `draws_path` set to a saved parquet. `main.py` writes that file and then calls the selector.

## Tests

```bash
.venv/bin/python -m pytest nba_simulator_v2/tests nba_simulator_v2/05_evaluation/tests -q
```

Python 3.12 or newer. `pip install -r requirements.txt` installs the local environment. This is a local research project. There is no website or server to deploy.
