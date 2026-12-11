-- Merge odds.{league}_{book} tables into odds.player_props and odds.team_lines.
--
-- Do not run this until you have read it. Run the whole file as one script,
-- on the direct database connection (not the transaction pooler):
--   psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -f sql/odds/001_player_props_and_team_lines.sql
-- Keep `python -m src.scrapers.run_all_odds` stopped for the whole run.
-- There is no ledger: one INSERT per old table copies every row. A collision
-- on the unique key, or a row-count mismatch, raises and rolls the transaction
-- back. Old tables are not dropped. That script is
-- sql/odds/002_drop_old_odds_tables_LATER.sql.
--
-- Disk, estimated 2026-12-10 from TABLESAMPLE column sizes, not from a copy:
--   player_props heap about 320 MB, team_lines heap about 23 MB
--   unique + latest-quote + (league, sportsbook, scraped_at) indexes about 320 MB
--   new objects about 680 MB
--   database was 717 MB, so both copies sit near 1.4 GB after checkpoint
--   the single transaction can also hold on the order of 680 MB of WAL
--     until commit, so leave at least 1.5 GB free and prefer 2 GB
-- Postgres cannot see free disk or the Supabase quota from this role.
-- Stop if the project disk is under about 2 GB free.
--
-- Default privileges on schema odds GRANT ALL to anon, authenticated, and
-- service_role. This script revokes anon and authenticated on the new tables
-- and their identity sequences. service_role keeps that default grant and
-- bypasses row level security. The scrapers connect as the table owner.

BEGIN;

SET LOCAL statement_timeout = 0;
SET LOCAL lock_timeout = '5s';

CREATE TABLE odds.player_props (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  league text NOT NULL,
  sportsbook text NOT NULL,
  source_game_id text,
  player text NOT NULL,
  market text NOT NULL,
  stats_category text,
  side text,
  line numeric NOT NULL,
  american_price integer,
  odds_type text,
  extra jsonb NOT NULL DEFAULT '{}'::jsonb,
  scraped_at timestamptz NOT NULL,
  fetched_at timestamptz NOT NULL
);

CREATE TABLE odds.team_lines (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  league text NOT NULL,
  sportsbook text NOT NULL,
  source_game_id text,
  home_team text NOT NULL,
  away_team text NOT NULL,
  market text NOT NULL,
  team text,
  side text NOT NULL,
  line numeric,
  american_price integer NOT NULL,
  period integer,
  is_alternate boolean,
  extra jsonb NOT NULL DEFAULT '{}'::jsonb,
  scraped_at timestamptz NOT NULL,
  fetched_at timestamptz NOT NULL
);

COMMENT ON COLUMN odds.player_props.extra IS
  'Source fields with no typed column: line_updated_at, payout_multiplier, away_team, home_team, start_time, stake, market_id, sub_type, is_main.';
COMMENT ON COLUMN odds.team_lines.extra IS
  'Source fields with no typed column: decimal_price, start_time, stake.';
COMMENT ON COLUMN odds.player_props.odds_type IS
  'PrizePicks demon/goblin/standard. Null for every other book. Part of the unique key.';
COMMENT ON COLUMN odds.player_props.source_game_id IS
  'event_id where the source had one. Null for DraftKings, FanDuel, Pinnacle props, PrizePicks, Underdog, and parlay.';
COMMENT ON COLUMN odds.team_lines.source_game_id IS
  'event_id or matchup_id from the source row.';

-- PrizePicks. odds_type stays its own column. line_updated_at goes to extra.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prizepicks', NULL, player_name, stat_type, NULL,
  NULL, line_score, NULL, odds_type,
  jsonb_strip_nulls(jsonb_build_object('line_updated_at', line_updated_at)),
  scraped_at, fetched_at
FROM odds.mlb_prizepicks;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prizepicks', NULL, player_name, stat_type, NULL,
  NULL, line_score, NULL, odds_type,
  jsonb_strip_nulls(jsonb_build_object('line_updated_at', line_updated_at)),
  scraped_at, fetched_at
FROM odds.nba_prizepicks;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prizepicks', NULL, player_name, stat_type, NULL,
  NULL, line_score, NULL, odds_type,
  jsonb_strip_nulls(jsonb_build_object('line_updated_at', line_updated_at)),
  scraped_at, fetched_at
FROM odds.wnba_prizepicks;

-- Underdog. The table name is plural; stored sportsbook matches the parlay rows.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'underdog', NULL, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'payout_multiplier', payout_multiplier,
    'line_updated_at', line_updated_at
  )),
  scraped_at, fetched_at
FROM odds.mlb_underdogs;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'underdog', NULL, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'payout_multiplier', payout_multiplier,
    'line_updated_at', line_updated_at
  )),
  scraped_at, fetched_at
FROM odds.nba_underdogs;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'underdog', NULL, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'payout_multiplier', payout_multiplier,
    'line_updated_at', line_updated_at
  )),
  scraped_at, fetched_at
FROM odds.wnba_underdogs;

-- Novig props. event_id is text.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.mlb_novig;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.nba_novig;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.wnba_novig;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.nfl_novig;

-- ProphetX props. event_id is bigint.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.mlb_prophetx;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.nba_prophetx;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.wnba_prophetx;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, player_name, stat_name, NULL,
  side, line_score, american_price, NULL,
  jsonb_strip_nulls(jsonb_build_object(
    'away_team', away_team,
    'home_team', home_team,
    'start_time', start_time,
    'stake', stake,
    'market_id', market_id,
    'sub_type', sub_type,
    'is_main', is_main
  )),
  scraped_at, fetched_at
FROM odds.nfl_prophetx;

-- DraftKings, FanDuel, Pinnacle props. No leftover columns.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'draftkings', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.mlb_draftkings;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'draftkings', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.nba_draftkings;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'fanduel', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.mlb_fanduel;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'fanduel', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.nba_fanduel;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.mlb_pinnacle;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.nba_pinnacle;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.wnba_pinnacle;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.nfl_pinnacle;

-- Parlay rows already carry sportsbook. League is the stored column.
INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, lower(btrim(sportsbook)), NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.mlb_parlay_api_odds;

INSERT INTO odds.player_props (
  league, sportsbook, source_game_id, player, market, stats_category,
  side, line, american_price, odds_type, extra, scraped_at, fetched_at
)
SELECT
  league, lower(btrim(sportsbook)), NULL, player_name, market_type, stat_category,
  side, line_score, american_price, NULL, '{}'::jsonb, scraped_at, fetched_at
FROM odds.wnba_parlay_api_odds;

-- Pinnacle team lines. period and is_alternate stay typed. decimal_price is extra.
INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', matchup_id::text, home_team, away_team, market_type, team,
  side, points, american_price, period, is_alternate,
  jsonb_strip_nulls(jsonb_build_object(
    'decimal_price', decimal_price,
    'start_time', start_time
  )),
  scraped_at, fetched_at
FROM odds.mlb_pinnacle_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', matchup_id::text, home_team, away_team, market_type, team,
  side, points, american_price, period, is_alternate,
  jsonb_strip_nulls(jsonb_build_object(
    'decimal_price', decimal_price,
    'start_time', start_time
  )),
  scraped_at, fetched_at
FROM odds.nba_pinnacle_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', matchup_id::text, home_team, away_team, market_type, team,
  side, points, american_price, period, is_alternate,
  jsonb_strip_nulls(jsonb_build_object(
    'decimal_price', decimal_price,
    'start_time', start_time
  )),
  scraped_at, fetched_at
FROM odds.wnba_pinnacle_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'pinnacle', matchup_id::text, home_team, away_team, market_type, team,
  side, points, american_price, period, is_alternate,
  jsonb_strip_nulls(jsonb_build_object(
    'decimal_price', decimal_price,
    'start_time', start_time
  )),
  scraped_at, fetched_at
FROM odds.nfl_pinnacle_team;

-- Novig team lines. event_id is text. period and is_alternate are null.
INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.mlb_novig_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.nba_novig_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.wnba_novig_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'novig', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.nfl_novig_team;

-- ProphetX team lines. event_id is bigint.
INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.mlb_prophetx_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.nba_prophetx_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.wnba_prophetx_team;

INSERT INTO odds.team_lines (
  league, sportsbook, source_game_id, home_team, away_team, market, team,
  side, line, american_price, period, is_alternate, extra, scraped_at, fetched_at
)
SELECT
  league, 'prophetx', event_id::text, home_team, away_team, market_type, team,
  side, points, american_price, NULL, NULL,
  jsonb_strip_nulls(jsonb_build_object('stake', stake, 'start_time', start_time)),
  scraped_at, fetched_at
FROM odds.nfl_prophetx_team;

-- Show colliding rows, then abort. GROUP BY already treats nulls as equal,
-- which is the same rule as NULLS NOT DISTINCT on the unique indexes below.
DO $collision$
DECLARE
  groups bigint;
  sample text;
BEGIN
  SELECT count(*) INTO groups
  FROM (
    SELECT 1
    FROM odds.player_props
    GROUP BY league, sportsbook, source_game_id, player, market,
             odds_type, side, line, scraped_at
    HAVING count(*) > 1
  ) collided;

  IF groups > 0 THEN
    SELECT string_agg(row_to_json(c)::text, E'\n') INTO sample
    FROM (
      SELECT *
      FROM (
        SELECT p.*, count(*) OVER (
          PARTITION BY league, sportsbook, source_game_id, player,
                       market, odds_type, side, line, scraped_at
        ) AS copies
        FROM odds.player_props p
      ) d
      WHERE copies > 1
      LIMIT 30
    ) c;
    RAISE EXCEPTION
      'player_props unique key has % colliding group(s). Rolled back. Sample rows:%',
      groups, E'\n' || coalesce(sample, '');
  END IF;

  SELECT count(*) INTO groups
  FROM (
    SELECT 1
    FROM odds.team_lines
    GROUP BY league, sportsbook, source_game_id, away_team, home_team, market,
             period, is_alternate, side, line, scraped_at
    HAVING count(*) > 1
  ) collided;

  IF groups > 0 THEN
    SELECT string_agg(row_to_json(c)::text, E'\n') INTO sample
    FROM (
      SELECT *
      FROM (
        SELECT p.*, count(*) OVER (
          PARTITION BY league, sportsbook, source_game_id, away_team, home_team,
                       market, period, is_alternate, side, line, scraped_at
        ) AS copies
        FROM odds.team_lines p
      ) d
      WHERE copies > 1
      LIMIT 30
    ) c;
    RAISE EXCEPTION
      'team_lines unique key has % colliding group(s). Rolled back. Sample rows:%',
      groups, E'\n' || coalesce(sample, '');
  END IF;
END
$collision$;

DO $counts$
DECLARE
  props_src bigint;
  props_dst bigint;
  team_src bigint;
  team_dst bigint;
BEGIN
  SELECT
      (SELECT count(*) FROM odds.mlb_prizepicks)
    + (SELECT count(*) FROM odds.nba_prizepicks)
    + (SELECT count(*) FROM odds.wnba_prizepicks)
    + (SELECT count(*) FROM odds.mlb_underdogs)
    + (SELECT count(*) FROM odds.nba_underdogs)
    + (SELECT count(*) FROM odds.wnba_underdogs)
    + (SELECT count(*) FROM odds.mlb_novig)
    + (SELECT count(*) FROM odds.nba_novig)
    + (SELECT count(*) FROM odds.wnba_novig)
    + (SELECT count(*) FROM odds.nfl_novig)
    + (SELECT count(*) FROM odds.mlb_prophetx)
    + (SELECT count(*) FROM odds.nba_prophetx)
    + (SELECT count(*) FROM odds.wnba_prophetx)
    + (SELECT count(*) FROM odds.nfl_prophetx)
    + (SELECT count(*) FROM odds.mlb_draftkings)
    + (SELECT count(*) FROM odds.nba_draftkings)
    + (SELECT count(*) FROM odds.mlb_fanduel)
    + (SELECT count(*) FROM odds.nba_fanduel)
    + (SELECT count(*) FROM odds.mlb_pinnacle)
    + (SELECT count(*) FROM odds.nba_pinnacle)
    + (SELECT count(*) FROM odds.wnba_pinnacle)
    + (SELECT count(*) FROM odds.nfl_pinnacle)
    + (SELECT count(*) FROM odds.mlb_parlay_api_odds)
    + (SELECT count(*) FROM odds.wnba_parlay_api_odds)
  INTO props_src;
  SELECT count(*) INTO props_dst FROM odds.player_props;
  IF props_src IS DISTINCT FROM props_dst THEN
    RAISE EXCEPTION
      'player_props has % rows, source tables have %. Rolled back.',
      props_dst, props_src;
  END IF;

  SELECT
      (SELECT count(*) FROM odds.mlb_pinnacle_team)
    + (SELECT count(*) FROM odds.nba_pinnacle_team)
    + (SELECT count(*) FROM odds.wnba_pinnacle_team)
    + (SELECT count(*) FROM odds.nfl_pinnacle_team)
    + (SELECT count(*) FROM odds.mlb_novig_team)
    + (SELECT count(*) FROM odds.nba_novig_team)
    + (SELECT count(*) FROM odds.wnba_novig_team)
    + (SELECT count(*) FROM odds.nfl_novig_team)
    + (SELECT count(*) FROM odds.mlb_prophetx_team)
    + (SELECT count(*) FROM odds.nba_prophetx_team)
    + (SELECT count(*) FROM odds.wnba_prophetx_team)
    + (SELECT count(*) FROM odds.nfl_prophetx_team)
  INTO team_src;
  SELECT count(*) INTO team_dst FROM odds.team_lines;
  IF team_src IS DISTINCT FROM team_dst THEN
    RAISE EXCEPTION
      'team_lines has % rows, source tables have %. Rolled back.',
      team_dst, team_src;
  END IF;

  RAISE NOTICE 'verified player_props=% team_lines=%', props_dst, team_dst;
END
$counts$;

CREATE UNIQUE INDEX player_props_quote_key
  ON odds.player_props (
    league, sportsbook, source_game_id, player, market,
    odds_type, side, line, scraped_at
  ) NULLS NOT DISTINCT;

CREATE INDEX player_props_latest_quote_idx
  ON odds.player_props (
    league, sportsbook, player, market, odds_type, side, source_game_id, scraped_at DESC
  );

CREATE INDEX player_props_league_sportsbook_scraped_at_idx
  ON odds.player_props (league, sportsbook, scraped_at DESC);

CREATE UNIQUE INDEX team_lines_quote_key
  ON odds.team_lines (
    league, sportsbook, source_game_id, away_team, home_team, market,
    period, is_alternate, side, line, scraped_at
  ) NULLS NOT DISTINCT;

CREATE INDEX team_lines_latest_quote_idx
  ON odds.team_lines (
    league, sportsbook, away_team, home_team, market,
    period, is_alternate, side, source_game_id, scraped_at DESC
  );

CREATE INDEX team_lines_league_sportsbook_scraped_at_idx
  ON odds.team_lines (league, sportsbook, scraped_at DESC);

REVOKE ALL ON TABLE odds.player_props FROM PUBLIC, anon, authenticated;
REVOKE ALL ON TABLE odds.team_lines FROM PUBLIC, anon, authenticated;

-- Identity sequence names follow the column. Resolve them so a rename cannot
-- leave anon with USAGE from the schema default privileges.
DO $revoke_seq$
DECLARE
  seq regclass;
BEGIN
  FOREACH seq IN ARRAY ARRAY[
    pg_get_serial_sequence('odds.player_props', 'id')::regclass,
    pg_get_serial_sequence('odds.team_lines', 'id')::regclass
  ]
  LOOP
    EXECUTE format(
      'REVOKE ALL ON SEQUENCE %s FROM PUBLIC, anon, authenticated',
      seq
    );
  END LOOP;
END
$revoke_seq$;

ALTER TABLE odds.player_props ENABLE ROW LEVEL SECURITY;
ALTER TABLE odds.team_lines ENABLE ROW LEVEL SECURITY;

COMMIT;
