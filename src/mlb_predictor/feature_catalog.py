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

Missing data is NULL, never a guess (cold starts, rookies, TBD starters and
openers are handled on top of this, issue #12): e.g. season features are NULL
before a team's or pitcher's first known game of the season, starter
features are NULL when no starter is announced (`sp_known` 0) or he has no
known appearances. The columns never change with the data.
"""

GAME_FEATURES: dict[str, str] = {
    "season": "Season of the game (the league changes: 2020 short season, 2023 rules).",
    "is_postseason": "1 for postseason rounds (F, D, L, W), 0 for the regular season.",
    "is_night": "1 for a night game, 0 for a day game (schedule's day_night).",
    "park_factor": "Runs per game at the venue over the 3 prior seasons, divided by the "
    "league's runs per game in those seasons. NULL if the venue had no games then.",
    "park_games": "Games behind park_factor (0 for a new or neutral venue).",
    "home_venue_games_365d": "Known games the home team hosted at this venue in the last "
    "365 days: ~81 at its usual park, 0 at a neutral site or a brand new park.",
    "elo_home_prob": "P(home win) by the default Elo baseline, learned from known results.",
}

TEAM_FEATURES: dict[str, str] = {
    # Starting pitcher: the game's stored starter (the probable pitcher; for past
    # games the actual starter, openers included), all his appearances count.
    "sp_known": "1 if a starter is announced for the team, else 0.",
    "sp_season_ip": "Starter's innings pitched this season (known games).",
    "sp_season_ra9": "Starter's runs allowed per 9 innings this season.",
    "sp_season_fip": "Starter's FIP this season: (13 HR + 3 (BB + HBP) - 2 K) / IP + 3.10.",
    "sp_season_k_bb_pct": "Starter's (strikeouts - walks) / batters faced this season.",
    "sp_prev_ip": "Starter's innings pitched last season.",
    "sp_prev_ra9": "Starter's runs allowed per 9 innings last season.",
    "sp_prev_fip": "Starter's FIP last season.",
    "sp_prev_k_bb_pct": "Starter's (K - BB) / batters faced last season.",
    "sp_last5_ip_per_app": "Starter's innings per appearance over his last 5 appearances.",
    "sp_last5_ra9": "Starter's runs allowed per 9 innings over his last 5 appearances.",
    "sp_last5_fip": "Starter's FIP over his last 5 appearances.",
    "sp_rest_days": "Days since the starter's last known appearance.",
    "sp_last_pitches": "Pitches the starter threw in his last known appearance.",
    # Offence.
    "off_season_rpg": "Runs scored per game this season.",
    "off_last10_rpg": "Runs scored per game over the last 10 games.",
    "off_season_woba": "Team wOBA this season, from its batter lines.",
    "off_last10_woba": "Team wOBA over the last 10 games.",
    "lineup_woba": "wOBA over the last 365 days of the published lineup's batters "
    "(pooled). Only for requests with_lineups and a published lineup; else NULL.",
    "lineup_pa": "Plate appearances behind lineup_woba (low: rookies, call-ups).",
    "lineup_batters_with_pa": "Lineup batters with any plate appearance in the last 365 days.",
    # Run prevention and the bullpen (relievers = pitchers who did not start).
    "def_season_rapg": "Runs allowed per game this season.",
    "bp_season_ip": "Bullpen innings this season.",
    "bp_season_ra9": "Bullpen runs allowed per 9 innings this season.",
    "bp_season_fip": "Bullpen FIP this season.",
    "bp_pitches_1d": "Bullpen pitches in games known in the last 24 h (yesterday's game).",
    "bp_pitches_3d": "Bullpen pitches in games known in the last 72 h.",
    # Form and schedule.
    "form_season_games": "Known games this season.",
    "form_season_win_pct": "Win share this season (ties excluded).",
    "form_last10_win_pct": "Win share over the last 10 games.",
    "form_last10_run_diff": "Run differential per game over the last 10 games.",
    "rest_days": "Days since the team's last known game (1 = played yesterday).",
    "venue_change": "1 if the team's last known game was at another venue (travel proxy).",
    "games_last_7d": "Known games in the last 7 days.",
    "elo": "Team Elo rating (default Elo, learned from known results, at this season).",
}

SIDES = ("home", "away")
FEATURE_NAMES: tuple[str, ...] = (
    *GAME_FEATURES,
    *(f"{side}_{name}" for side in SIDES for name in TEAM_FEATURES),
)
