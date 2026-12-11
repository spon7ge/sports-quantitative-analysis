-- Drop the per-book odds tables after 001 has been verified and the scrapers
-- have been writing to odds.player_props and odds.team_lines.
-- Do not run this with 001. Do not run it on the same day as the copy unless
-- you have checked the new row counts yourself.

BEGIN;

DROP TABLE odds.mlb_prizepicks;
DROP TABLE odds.nba_prizepicks;
DROP TABLE odds.wnba_prizepicks;
DROP TABLE odds.mlb_underdogs;
DROP TABLE odds.nba_underdogs;
DROP TABLE odds.wnba_underdogs;
DROP TABLE odds.mlb_novig;
DROP TABLE odds.nba_novig;
DROP TABLE odds.wnba_novig;
DROP TABLE odds.nfl_novig;
DROP TABLE odds.mlb_novig_team;
DROP TABLE odds.nba_novig_team;
DROP TABLE odds.wnba_novig_team;
DROP TABLE odds.nfl_novig_team;
DROP TABLE odds.mlb_prophetx;
DROP TABLE odds.nba_prophetx;
DROP TABLE odds.wnba_prophetx;
DROP TABLE odds.nfl_prophetx;
DROP TABLE odds.mlb_prophetx_team;
DROP TABLE odds.nba_prophetx_team;
DROP TABLE odds.wnba_prophetx_team;
DROP TABLE odds.nfl_prophetx_team;
DROP TABLE odds.mlb_draftkings;
DROP TABLE odds.nba_draftkings;
DROP TABLE odds.mlb_fanduel;
DROP TABLE odds.nba_fanduel;
DROP TABLE odds.mlb_pinnacle;
DROP TABLE odds.nba_pinnacle;
DROP TABLE odds.wnba_pinnacle;
DROP TABLE odds.nfl_pinnacle;
DROP TABLE odds.mlb_pinnacle_team;
DROP TABLE odds.nba_pinnacle_team;
DROP TABLE odds.wnba_pinnacle_team;
DROP TABLE odds.nfl_pinnacle_team;
DROP TABLE odds.mlb_parlay_api_odds;
DROP TABLE odds.wnba_parlay_api_odds;

COMMIT;
