"""The feature vector's columns and what each one means (see `features`).

Every row describes one game at one reference time (`as_of`). Columns are
game-level, or per team: each team feature appears twice, as `home_<name>`
and `away_<name>`. The vector is always seen from the home side, so home
advantage itself is the model's baseline; `home_venue_games_365d` tells a
real home game from a neutral site.

"Known" means the game's result was known at `as_of`: from 04:00 ET of the
day after it finished (`model.Game.result_known_at`). Rolling windows by
games (last 5 / last 10) run across season boundaries; "season" sums only
cover the game's own season. Day windows (1d, 3d, 7d, 365d) count games whose
result became known in the last N x 24 h before `as_of`. Rates use fixed
weights (FIP constant 3.10; wOBA weights 0.69 uBB, 0.72 HBP, 0.89 1B,
1.27 2B, 1.62 3B, 2.10 HR), so they compare across seasons only roughly; the
`season` feature lets a model adjust.

No feature is ever missing, except the lineup_* ones when the request has no
published lineup. Small samples are regressed (see `features` for the
weights): a rate observed over n is blended with a prior counting as k, as
(rate * n + prior * k) / (n + k). "This season" rates are regressed toward
last season's, and last season's toward the league average of the last 365
days, so on Opening Day they are last season's numbers and this season's take
over as they accumulate (cold start). Players with no MLB history get the
league average of their role: starters' or relievers' for pitchers, their
lineup position's for batters (rookies). A starter not announced (TBD,
`sp_known` 0, a low-confidence prediction) gets his team's rotation and
bullpen averages, weighted by the innings each covers in nine. An opener
(`sp_is_opener`) is blended with his team's bullpen by expected innings: his
usual short outing out of a league-average start. Sample sizes stay visible
(sp_season_ip, form_season_games, park_games, ...). The columns never change
with the data.
"""

GAME_FEATURES: dict[str, str] = {
    "season": "Season of the game (the league changes: 2020 short season, 2023 rules).",
    "is_postseason": "1 for postseason rounds (F, D, L, W), 0 for the regular season.",
    "is_night": "1 for a night game, 0 for a day game (schedule's day_night).",
    "park_factor": "Runs per game at the venue over the 3 prior seasons, divided by the "
    "league's runs per game in those seasons, regressed toward 1 by park_games "
    "(prior: 100 games). 1 for a new venue.",
    "park_games": "Games behind park_factor (0 for a new or neutral venue).",
    "home_venue_games_365d": "Known games the home team hosted at this venue in the last "
    "365 days: ~81 at its usual park, 0 at a neutral site or a brand new park.",
    "elo_home_prob": "P(home win) by the default Elo baseline, learned from known results.",
}

TEAM_FEATURES: dict[str, str] = {
    # Starting pitcher: the game's stored starter (the probable pitcher; for past
    # games the actual starter, openers included), all his appearances count.
    # The rates describe the starter slot: his own, an opener blended with the
    # bullpen, or for a TBD starter the team's rotation and bullpen.
    "sp_known": "1 if a starter is announced for the team, else 0.",
    "sp_is_opener": "1 if the announced starter looks like an opener (short outings lately).",
    "sp_season_ip": "Starter's innings pitched this season (known games); 0 if TBD.",
    "sp_season_ra9": "Starter's runs allowed per 9 innings this season, regressed toward "
    "sp_prev_ra9 (prior: 150 outs).",
    "sp_season_fip": "Starter's FIP this season, (13 HR + 3 (BB + HBP) - 2 K) / IP + 3.10, "
    "regressed toward sp_prev_fip (prior: 150 outs).",
    "sp_season_k_bb_pct": "Starter's (strikeouts - walks) / batters faced this season, "
    "regressed toward sp_prev_k_bb_pct (prior: 210 batters faced).",
    "sp_prev_ip": "Starter's innings pitched last season; 0 if TBD.",
    "sp_prev_ra9": "Starter's runs allowed per 9 innings last season, regressed toward the "
    "league's starters (relievers' for an opener), prior 150 outs.",
    "sp_prev_fip": "Starter's FIP last season, regressed like sp_prev_ra9.",
    "sp_prev_k_bb_pct": "Starter's (K - BB) / batters faced last season, regressed toward "
    "the league's (prior: 210 batters faced).",
    "sp_last5_ip_per_app": "Starter's innings per appearance over his last 5 appearances "
    "(no appearance: league innings per start; TBD: the rotation's).",
    "sp_last5_ra9": "Starter's runs allowed per 9 innings over his last 5 appearances "
    "(none: sp_season_ra9 without the opener blend; TBD: sp_season_ra9).",
    "sp_last5_fip": "Starter's FIP over his last 5 appearances (filled like sp_last5_ra9).",
    "sp_rest_days": "Days since the starter's last known appearance (5 if none or TBD).",
    "sp_last_pitches": "Pitches the starter threw in his last known appearance (none or "
    "TBD: the league's pitches per start).",
    # Offence.
    "off_season_rpg": "Runs scored per game this season, regressed toward last season's "
    "(30 games), itself regressed toward the league's (81 games).",
    "off_last10_rpg": "Runs scored per game over the last 10 games (none: off_season_rpg).",
    "off_season_woba": "Team wOBA this season, from its batter lines, regressed like "
    "off_season_rpg (38 PA per game).",
    "off_last10_woba": "Team wOBA over the last 10 games (none: off_season_woba).",
    "lineup_woba": "wOBA over the last 365 days of the published lineup's batters "
    "(pooled), each regressed toward his lineup position's league wOBA by 100 PA. "
    "Only for requests with_lineups and a published lineup; else NULL.",
    "lineup_pa": "Plate appearances behind lineup_woba (low: rookies, call-ups).",
    "lineup_batters_with_pa": "Lineup batters with any plate appearance in the last 365 days.",
    # Run prevention and the bullpen (relievers = pitchers who did not start).
    "def_season_rapg": "Runs allowed per game this season, regressed like off_season_rpg.",
    "bp_season_ip": "Bullpen innings this season.",
    "bp_season_ra9": "Bullpen runs allowed per 9 innings this season, regressed toward last "
    "season's bullpen, itself toward the league's relievers (150 outs each).",
    "bp_season_fip": "Bullpen FIP this season, regressed like bp_season_ra9.",
    "bp_pitches_1d": "Bullpen pitches in games known in the last 24 h (yesterday's game).",
    "bp_pitches_3d": "Bullpen pitches in games known in the last 72 h.",
    # Form and schedule.
    "form_season_games": "Known games this season.",
    "form_season_win_pct": "Win share this season (ties excluded), regressed toward last "
    "season's (30 games), itself regressed toward .500 (81 games).",
    "form_last10_win_pct": "Win share over the last 10 games (none: form_season_win_pct).",
    "form_last10_run_diff": "Run differential per game over the last 10 games (none: "
    "off_season_rpg - def_season_rapg).",
    "rest_days": "Days since the team's last known game (1 = played yesterday; 150 if "
    "it never played).",
    "venue_change": "1 if the team's last known game was at another venue (travel proxy).",
    "games_last_7d": "Known games in the last 7 days.",
    "elo": "Team Elo rating (default Elo, learned from known results, at this season).",
}

SIDES = ("home", "away")
FEATURE_NAMES: tuple[str, ...] = (
    *GAME_FEATURES,
    *(f"{side}_{name}" for side in SIDES for name in TEAM_FEATURES),
)
