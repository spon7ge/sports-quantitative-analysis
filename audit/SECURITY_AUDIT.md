# Security audit

Scope: the committed tree at `8f78219` and its full history (50 commits). This is a local research repository with no server, no authentication and no multi-user surface. Security therefore comes down to credential hygiene, safe deserialization, external connections and data integrity. Secret values are redacted throughout.

**Overall: no critical or high security issue was found.** Both agents and the lead found no leaked personal credential in the tree or in history.

## Findings

| ID | Severity | Finding | Evidence | Recommendation | Confidence |
|---|---|---|---|---|---|
| S-01 | Low | `.gitignore` has no `*.pem` or `.env.*` rule. The Kalshi scraper defaults its private key to `./kalshi_private_key.pem` in the working directory, so a key dropped at the repo root would be committed by `git add .` | `src/scrapers/nba/kalshi_scraper.py:34`; `.gitignore` | Add `*.pem`, `*.key`, `.env.*` and `**/.session_cookie.txt` to `.gitignore`; default the key path to `~/.config/...` | High |
| S-02 | Low | Postgres connects with `sslmode=require`, which encrypts but does not authenticate the server | `src/utils/db.py:57` | Use `sslmode=verify-full` with the provider CA bundle | High |
| S-03 | Info | A FanDuel public web-client API key is hard-coded | `src/scrapers/nba/nba_fanduel.py:75`, `src/scrapers/mlb/mlb_fanduel.py:57` (value redacted) | It is a site-public key, not the owner's secret. Move it to one constant or config so rotation is a one-line change | High |
| S-04 | Info | Tracked `joblib` pickles are loaded with `joblib.load`, which executes code on load | `models/saved_models/*.joblib`; `minutes_distribution.py:215`; main.ipynb cell 2 | Acceptable for the owner's own artifacts. Never load pickles from forks or downloads. Consider XGBoost's native JSON format for the model (`save_model`) | High |
| S-05 | Info | Scrapers impersonate a browser to get past bot protection: TLS impersonation via curl_cffi, Playwright captcha flows, and attaching to the user's browser over CDP | `nba_prizepick.py:5,28-40,138-151`; `nba_draftking.py:444` | Likely conflicts with operator terms. If the same identity bets, there is a practical account-restriction risk. Keep scraping sessions separate from betting accounts | Medium |
| S-06 | Info | Session cookies are persisted to disk | `data/props/prizepicks/.session_cookie.txt` (gitignored through `data/`) | Covered by S-01's explicit ignore rule | High |
| S-07 | Info | Personal data in tracked content: `/Users/<name>/...` paths in notebook outputs; the author's email and hostname in commit metadata | `notebooks/nba/points/backtest.ipynb` (233 lines), `game_simulation_engine/main.ipynb` (4) | Strip notebook outputs (nbstripout). Commit metadata is normal for a private repo | High |

## Checked and clean

- **Secrets in history:** `git grep` over all commits for PEM keys, `postgres://user:pass@`, bearer tokens, `sk-`/AKIA keys, long cookies and `api_key|secret|token|password = "<16+ chars>"`. The only hit is S-03. The `eyJ…`/`AKIA…` matches are inside base64 PNG notebook outputs. No `.env`, `.pem`, cookie or storage-state file was ever committed.
- **Credential sourcing:** the SGO key (`nba_props.py:5`, `tennis_props.py:5`), `SUPABASE_DB_URL` (`db.py:48`) and Kalshi credentials (`kalshi_scraper.py:33-34`) all come from the environment or `.env`, and `.env` is ignored. `tests/scrapers/test_sgo_api_key.py` guards the SGO key by checking source strings.
- **SQL:** values are parameterized (`:league`, `execute_values`). Identifiers come from code constants or schema-aligned columns (`db.py:272-279`, `load_snapshots.py:712`). No injection path.
- **Code execution:** no `eval`/`exec`/`pickle.load`/`yaml.load` on external input. `box.eval(expr)` (`dfs_portfolio_optimization.py:156`) uses only expressions from fixed maps. Subprocesses use list form without a shell (`run_all_odds.py:177-181`).
- **TLS:** no `verify=False` anywhere.
- **Path traversal:** paths are built from code constants and ISO dates.

## Data-integrity items with a security flavour

These are tracked as reliability findings in `AUDIT_FINDINGS.md`:
- F-17: partial scrapes are treated as complete.
- F-18: the started-game filter fails open.

Both can feed the optimizer prices that are wrong or come from games already in play.
