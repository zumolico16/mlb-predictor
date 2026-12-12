"""Features: a game and a reference time in, its feature vector out.

Only data known at the reference time (`as_of`) is used. A game's score and
box lines are known from `Game.result_known_at` (04:00 ET of the day after it
finished, see `model`), the same convention as `History`: doubleheader games
never see each other, and a game finishing tonight only counts tomorrow.
What a game *is* (teams, venue, date, day/night, the stored starters) is
schedule information and is used for the game being described; so is its
published lineup, read only when a request asks `with_lineups` (the caller
says the lineup was out at `as_of`).

    compute_features(store, [FeatureRequest(game_pk, as_of, with_lineups)])
        -> pyarrow Table with `store.FEATURES.schema`, one row per request
    build_features(store, first, last)  # every game of the seasons, stored

No feature is missing (the lineup ones aside, when no lineup is asked for or
published): small samples are regressed toward a prior, see the weights
below and `feature_catalog`.

- Cold start: this season's rates are regressed toward last season's, and
  last season's toward the league's of the last 365 days. On Opening Day the
  features are last season's; this season's take over as innings, games and
  plate appearances accumulate.
- No MLB history (rookies, new teams): the league average of the role, i.e.
  starters' (or relievers' for an opener) for pitchers, the lineup position's
  for batters (pitchers batting are far below the rest), .500 and league
  runs for teams. The first day of the data has no league yet: fixed
  2015-2026 averages (`FALLBACK_LEAGUE`).
- TBD starter (`sp_known` 0, see `low_confidence`): the starter slot gets the
  team's rotation and bullpen rates, weighted by the innings each covers in
  nine (rotation innings per start, regressed toward the league's).
- Openers: the bulk pitcher is not announced, so an opener is told by his
  own recent use. An announced starter is an opener if at least 3 of his
  last 5 appearances are known, they averaged under 2 IP, and any starts
  among them averaged under 2.5 IP. His rates then cover his usual outing
  (innings per recent start, else per appearance) out of a league-average
  start (~5.3 IP); the team's bullpen covers the rest, standing in for the
  bulk pitcher. Limits: a first-time opener (a regular reliever announced as
  starter) is caught, but a starter used as an opener once is not; an injured
  starter's short outings never reach 3 of 5 under 2 IP; a reliever being
  stretched out into a starter is caught until his first start of 2.5+ IP.
  On 2018-2026 data about 2/3 of flagged starts last 2 IP or less (the rest
  are mostly bullpen games and spot starts that ran long); flagged starters
  average 2.2 IP against 5.3 for the others.

The columns are listed and explained in `feature_catalog`. One SQL query
computes any number of requests at once (running sums per team, pitcher and
batter, then as-of joins on the instant results became known), so one game
alone gets exactly what it gets in a batch of all 28k games. Elo is learned
in Python, online, in reference-time order.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa

from mlb_predictor.elo import MEAN_RATING, Elo
from mlb_predictor.evaluation import reference_time
from mlb_predictor.feature_catalog import FEATURE_NAMES, GAME_FEATURES, SIDES
from mlb_predictor.model import History, load_games
from mlb_predictor.store import FEATURES, Store


@dataclass(frozen=True)
class FeatureRequest:
    game_pk: int
    as_of: datetime
    with_lineups: bool = False


# Regression weights: a rate observed over n is blended with its prior as
# (rate * n + prior * k) / (n + k), so the prior counts as k of observation.
PITCHER_PRIOR_OUTS = 150  # 50 IP: this season vs last, last season vs the league
PITCHER_PRIOR_BF = 210  # the same for rates per batter faced (~4.2 BF per IP)
ROTATION_PRIOR_STARTS = 10  # a rotation's innings per start
TEAM_PRIOR_GAMES = 30  # team rates this season vs last season
TEAM_PREV_PRIOR_GAMES = 81  # team rates last season vs the league
TEAM_PA_PER_GAME = 38
BATTER_PRIOR_PA = 100  # a lineup batter's wOBA vs his position's league wOBA
PARK_PRIOR_GAMES = 100  # park factor vs 1

# Openers: an announced starter with at least OPENER_MIN_APPS known
# appearances among his last five, fewer than OPENER_MAX_IP_PER_APP innings per
# appearance, and (if any of those were starts) fewer than
# OPENER_MAX_IP_PER_START innings per start.
OPENER_MIN_APPS = 3
OPENER_MAX_IP_PER_APP = 2.0
OPENER_MAX_IP_PER_START = 2.5

TYPICAL_REST_DAYS = 5  # a starter with no known appearance (debut, TBD)
OFFSEASON_REST_DAYS = 150  # a team with no known game at all

# League averages used when no game is known in the last 365 days (the first
# day of the data): MLB 2015-2026 averages with this module's formulas.
FALLBACK_LEAGUE = {
    "sp_ra9": 4.59,
    "sp_fip": 4.20,
    "sp_k_bb_pct": 0.137,
    "sp_ip": 5.27,
    "sp_pitches": 86.7,
    "rp_ra9": 4.49,
    "rp_fip": 4.05,
    "rp_k_bb_pct": 0.139,
    "rpg": 4.49,
    "woba": 0.320,
}
FALLBACK_WOBA_P = 0.147  # pitchers batting, when their position has no history

_PARAMETERS = {
    **FALLBACK_LEAGUE,
    "fallback_woba_p": FALLBACK_WOBA_P,
    "k_outs": PITCHER_PRIOR_OUTS,
    "k_bf": PITCHER_PRIOR_BF,
    "k_starts": ROTATION_PRIOR_STARTS,
    "k_team": TEAM_PRIOR_GAMES,
    "k_team_prev": TEAM_PREV_PRIOR_GAMES,
    "k_team_pa": TEAM_PRIOR_GAMES * TEAM_PA_PER_GAME,
    "k_team_prev_pa": TEAM_PREV_PRIOR_GAMES * TEAM_PA_PER_GAME,
    "k_batter_pa": BATTER_PRIOR_PA,
    "k_park_games": PARK_PRIOR_GAMES,
    "opener_min_apps": OPENER_MIN_APPS,
    "opener_max_ip_per_app": OPENER_MAX_IP_PER_APP,
    "opener_max_ip_per_start": OPENER_MAX_IP_PER_START,
    "typical_rest_days": TYPICAL_REST_DAYS,
    "offseason_rest_days": OFFSEASON_REST_DAYS,
}

_REQUEST_SCHEMA = pa.schema(
    [
        ("game_pk", pa.int64()),
        ("as_of", pa.timestamp("us", tz="UTC")),
        ("with_lineups", pa.bool_()),
    ]
)

# Every game that is over, with the instant its result became known.
_DONE = """
done AS (
    SELECT *, timezone('America/New_York',
        (coalesce(resumed_on, official_date) + 1)::TIMESTAMP + INTERVAL 4 HOUR) AS known_at
    FROM games WHERE status_code IN ('F', 'O') AND home_score IS NOT NULL
)"""

# One row per team and finished game.
_TEAM_GAMES = """
relief AS (
    SELECT game_pk, team_id, sum(outs) AS bp_outs, sum(runs) AS bp_runs, sum(walks) AS bp_bb,
        sum(hit_by_pitch) AS bp_hbp, sum(strikeouts) AS bp_so, sum(home_runs) AS bp_hr,
        sum(batters_faced) AS bp_bf, sum(pitches) AS bp_pitches
    FROM pitcher_appearances WHERE NOT is_starter GROUP BY ALL
),
rotation AS (
    SELECT game_pk, team_id, count(*) AS rot_starts, sum(outs) AS rot_outs,
        sum(runs) AS rot_runs, sum(walks) AS rot_bb, sum(hit_by_pitch) AS rot_hbp,
        sum(strikeouts) AS rot_so, sum(home_runs) AS rot_hr, sum(batters_faced) AS rot_bf
    FROM pitcher_appearances WHERE is_starter GROUP BY ALL
),
batting AS (
    SELECT game_pk, team_id, player_id, position, is_starter, plate_appearances AS pa,
        woba_num(walks, intentional_walks, hit_by_pitch, hits, doubles, triples, home_runs)
            AS woba_num,
        woba_den(at_bats, walks, intentional_walks, sac_flies, hit_by_pitch) AS woba_den
    FROM batter_games
),
team_batting AS (
    SELECT game_pk, team_id, sum(woba_num) AS woba_num, sum(woba_den) AS woba_den
    FROM batting GROUP BY ALL
),
team_results AS (
    SELECT home_team_id AS team_id, game_pk, season, official_date, start_time, known_at,
        venue_id, home_score AS runs_for, away_score AS runs_against,
        CASE WHEN home_win IS NULL THEN NULL ELSE home_win::INTEGER END AS win
    FROM done
    UNION ALL
    SELECT away_team_id, game_pk, season, official_date, start_time, known_at,
        venue_id, away_score, home_score,
        CASE WHEN home_win IS NULL THEN NULL ELSE (NOT home_win)::INTEGER END
    FROM done
),
team_games AS (
    SELECT * FROM team_results
    LEFT JOIN relief USING (game_pk, team_id)
    LEFT JOIN rotation USING (game_pk, team_id)
    LEFT JOIN team_batting USING (game_pk, team_id)
),
team_log AS (
    SELECT *,
        count(*) OVER season_w AS s_games,
        count(win) OVER season_w AS s_decided,
        sum(win) OVER season_w AS s_wins,
        sum(runs_for) OVER season_w AS s_rf,
        sum(runs_against) OVER season_w AS s_ra,
        count(*) OVER last10 AS l10_games,
        count(win) OVER last10 AS l10_decided,
        sum(win) OVER last10 AS l10_wins,
        sum(runs_for) OVER last10 AS l10_rf,
        sum(runs_against) OVER last10 AS l10_ra,
        sum(bp_outs) OVER season_w AS s_bp_outs, sum(bp_runs) OVER season_w AS s_bp_runs,
        sum(bp_bb) OVER season_w AS s_bp_bb, sum(bp_hbp) OVER season_w AS s_bp_hbp,
        sum(bp_so) OVER season_w AS s_bp_so, sum(bp_hr) OVER season_w AS s_bp_hr,
        sum(bp_bf) OVER season_w AS s_bp_bf,
        sum(rot_starts) OVER season_w AS s_rot_starts, sum(rot_outs) OVER season_w AS s_rot_outs,
        sum(rot_runs) OVER season_w AS s_rot_runs, sum(rot_bb) OVER season_w AS s_rot_bb,
        sum(rot_hbp) OVER season_w AS s_rot_hbp, sum(rot_so) OVER season_w AS s_rot_so,
        sum(rot_hr) OVER season_w AS s_rot_hr, sum(rot_bf) OVER season_w AS s_rot_bf,
        sum(woba_num) OVER season_w AS s_woba_num, sum(woba_den) OVER season_w AS s_woba_den,
        sum(woba_num) OVER last10 AS l10_woba_num, sum(woba_den) OVER last10 AS l10_woba_den,
        sum(coalesce(bp_pitches, 0)) OVER ever AS c_bp_pitches,
        count(*) OVER ever AS c_games
    FROM team_games
    WINDOW
        season_w AS (PARTITION BY team_id, season ORDER BY known_at, start_time, game_pk
            ROWS UNBOUNDED PRECEDING),
        last10 AS (PARTITION BY team_id ORDER BY known_at, start_time, game_pk
            ROWS 9 PRECEDING),
        ever AS (PARTITION BY team_id ORDER BY known_at, start_time, game_pk
            ROWS UNBOUNDED PRECEDING)
    -- Games known at the same instant (doubleheaders) become known together.
    QUALIFY row_number() OVER (PARTITION BY team_id, known_at
        ORDER BY start_time DESC, game_pk DESC) = 1
)"""

# One row per pitcher and finished game; season-to-date and last-five sums.
_PITCHER_GAMES = """
pitcher_log AS (
    SELECT p.player_id, p.game_pk, d.season, d.official_date, d.start_time, d.known_at,
        p.pitches,
        sum(p.outs) OVER season_w AS s_outs, sum(p.batters_faced) OVER season_w AS s_bf,
        sum(p.runs) OVER season_w AS s_runs, sum(p.walks) OVER season_w AS s_bb,
        sum(p.hit_by_pitch) OVER season_w AS s_hbp, sum(p.strikeouts) OVER season_w AS s_so,
        sum(p.home_runs) OVER season_w AS s_hr,
        count(*) OVER last5 AS l5_apps,
        sum(p.outs) OVER last5 AS l5_outs, sum(p.runs) OVER last5 AS l5_runs,
        sum(p.walks) OVER last5 AS l5_bb, sum(p.hit_by_pitch) OVER last5 AS l5_hbp,
        sum(p.strikeouts) OVER last5 AS l5_so, sum(p.home_runs) OVER last5 AS l5_hr,
        sum(p.is_starter::INTEGER) OVER last5 AS l5_starts,
        sum(CASE WHEN p.is_starter THEN p.outs ELSE 0 END) OVER last5 AS l5_start_outs
    FROM pitcher_appearances p JOIN done d USING (game_pk)
    WINDOW
        season_w AS (PARTITION BY p.player_id, d.season
            ORDER BY d.known_at, d.start_time, p.game_pk, p.team_id ROWS UNBOUNDED PRECEDING),
        last5 AS (PARTITION BY p.player_id
            ORDER BY d.known_at, d.start_time, p.game_pk, p.team_id ROWS 4 PRECEDING)
    QUALIFY row_number() OVER (PARTITION BY p.player_id, d.known_at
        ORDER BY d.start_time DESC, p.game_pk DESC, p.team_id DESC) = 1
)"""

# Every batter's running totals over his whole career, for one-year windows.
_BATTER_GAMES = """
batter_log AS (
    SELECT b.player_id, d.known_at,
        sum(b.pa) OVER ever AS c_pa,
        sum(b.woba_num) OVER ever AS c_woba_num,
        sum(b.woba_den) OVER ever AS c_woba_den
    FROM batting b JOIN done d USING (game_pk)
    -- team_id breaks ties: a player traded during a suspended game batted for both sides.
    WINDOW ever AS (PARTITION BY b.player_id
        ORDER BY d.known_at, d.start_time, b.game_pk, b.team_id ROWS UNBOUNDED PRECEDING)
    QUALIFY row_number() OVER (PARTITION BY b.player_id, d.known_at
        ORDER BY d.start_time DESC, b.game_pk DESC, b.team_id DESC) = 1
),
lineup_batters AS (
    SELECT s.request_index, s.side,
        coalesce(cur.c_pa, 0) - coalesce(ago.c_pa, 0) AS pa,
        coalesce(cur.c_woba_num, 0) - coalesce(ago.c_woba_num, 0) AS woba_num,
        coalesce(cur.c_woba_den, 0) - coalesce(ago.c_woba_den, 0) AS woba_den,
        coalesce(
            (pos.c_woba_num - coalesce(pos_ago.c_woba_num, 0))
                / nullif(pos.c_woba_den - coalesce(pos_ago.c_woba_den, 0), 0),
            CASE WHEN l.position = 'P' THEN {fallback_woba_p} ELSE lg.lg_woba END
        ) AS lg_pos_woba
    FROM sides s
    JOIN lineups l ON l.game_pk = s.game_pk AND l.side = s.side
    JOIN league_rates lg ON lg.request_index = s.request_index
    ASOF LEFT JOIN batter_log cur
        ON cur.player_id = l.player_id AND cur.known_at <= s.as_of
    ASOF LEFT JOIN batter_log ago
        ON ago.player_id = l.player_id AND ago.known_at <= s.as_of - INTERVAL 365 DAY
    ASOF LEFT JOIN position_log pos
        ON pos.position = l.position AND pos.known_at <= s.as_of
    ASOF LEFT JOIN position_log pos_ago
        ON pos_ago.position = l.position AND pos_ago.known_at <= s.as_of - INTERVAL 365 DAY
    WHERE s.with_lineups
),
-- Each batter's wOBA regressed toward his position's league wOBA: a debut
-- counts as a league-average batter at his position.
lineup_features AS (
    SELECT request_index, side,
        sum(woba_num + lg_pos_woba * {k_batter_pa}) / sum(woba_den + {k_batter_pa})
            AS lineup_woba,
        sum(pa) AS lineup_pa,
        count(*) FILTER (pa > 0) AS lineup_batters_with_pa
    FROM lineup_batters GROUP BY ALL
)"""

# League averages over the last 365 days of known games: the prior of every
# regressed rate, and the stand-in for players and teams with no history.
_LEAGUE_SUMS = (
    "games", "runs", "sp_apps", "sp_outs", "sp_runs", "sp_bb", "sp_hbp", "sp_so", "sp_hr",
    "sp_bf", "sp_pitches", "rp_outs", "rp_runs", "rp_bb", "rp_hbp", "rp_so", "rp_hr", "rp_bf",
    "woba_num", "woba_den",
)  # fmt: skip
_LEAGUE = f"""
league_instant AS (
    SELECT known_at, count(*) AS games, sum(home_score + away_score) AS runs
    FROM done GROUP BY ALL
),
league_pitching AS (
    SELECT d.known_at,
        count(*) FILTER (p.is_starter) AS sp_apps,
        sum(p.outs) FILTER (p.is_starter) AS sp_outs,
        sum(p.runs) FILTER (p.is_starter) AS sp_runs,
        sum(p.walks) FILTER (p.is_starter) AS sp_bb,
        sum(p.hit_by_pitch) FILTER (p.is_starter) AS sp_hbp,
        sum(p.strikeouts) FILTER (p.is_starter) AS sp_so,
        sum(p.home_runs) FILTER (p.is_starter) AS sp_hr,
        sum(p.batters_faced) FILTER (p.is_starter) AS sp_bf,
        sum(p.pitches) FILTER (p.is_starter) AS sp_pitches,
        sum(p.outs) FILTER (NOT p.is_starter) AS rp_outs,
        sum(p.runs) FILTER (NOT p.is_starter) AS rp_runs,
        sum(p.walks) FILTER (NOT p.is_starter) AS rp_bb,
        sum(p.hit_by_pitch) FILTER (NOT p.is_starter) AS rp_hbp,
        sum(p.strikeouts) FILTER (NOT p.is_starter) AS rp_so,
        sum(p.home_runs) FILTER (NOT p.is_starter) AS rp_hr,
        sum(p.batters_faced) FILTER (NOT p.is_starter) AS rp_bf
    FROM pitcher_appearances p JOIN done d USING (game_pk) GROUP BY ALL
),
league_batting AS (
    SELECT d.known_at, sum(b.woba_num) AS woba_num, sum(b.woba_den) AS woba_den
    FROM batting b JOIN done d USING (game_pk) GROUP BY ALL
),
league_log AS (
    SELECT known_at,
        {", ".join(f"sum(coalesce({c}, 0)) OVER ever AS c_{c}" for c in _LEAGUE_SUMS)}
    FROM league_instant
    LEFT JOIN league_pitching USING (known_at)
    LEFT JOIN league_batting USING (known_at)
    WINDOW ever AS (ORDER BY known_at ROWS UNBOUNDED PRECEDING)
),
league AS (
    SELECT t.request_index,
        {", ".join(f"coalesce(cur.c_{c}, 0) - coalesce(ago.c_{c}, 0) AS {c}" for c in _LEAGUE_SUMS)}
    FROM targets t
    ASOF LEFT JOIN league_log cur ON cur.known_at <= t.as_of
    ASOF LEFT JOIN league_log ago ON ago.known_at <= t.as_of - INTERVAL 365 DAY
),
league_rates AS (
    SELECT request_index,
        coalesce(ra9(sp_runs, sp_outs), {{sp_ra9}}) AS lg_sp_ra9,
        coalesce(fip(sp_hr, sp_bb, sp_hbp, sp_so, sp_outs), {{sp_fip}}) AS lg_sp_fip,
        coalesce((sp_so - sp_bb) / nullif(sp_bf, 0), {{sp_k_bb_pct}}) AS lg_sp_k_bb_pct,
        coalesce(sp_outs / 3 / nullif(sp_apps, 0), {{sp_ip}}) AS lg_sp_ip,
        coalesce(sp_pitches / nullif(sp_apps, 0), {{sp_pitches}}) AS lg_sp_pitches,
        coalesce(ra9(rp_runs, rp_outs), {{rp_ra9}}) AS lg_rp_ra9,
        coalesce(fip(rp_hr, rp_bb, rp_hbp, rp_so, rp_outs), {{rp_fip}}) AS lg_rp_fip,
        coalesce((rp_so - rp_bb) / nullif(rp_bf, 0), {{rp_k_bb_pct}}) AS lg_rp_k_bb_pct,
        coalesce(runs / nullif(2 * games, 0), {{rpg}}) AS lg_rpg,
        coalesce(woba_num / nullif(woba_den, 0), {{woba}}) AS lg_woba
    FROM league
),
position_log AS (
    SELECT b.position, d.known_at,
        sum(sum(b.woba_num)) OVER pos_w AS c_woba_num,
        sum(sum(b.woba_den)) OVER pos_w AS c_woba_den
    FROM batting b JOIN done d USING (game_pk)
    WHERE b.is_starter
    GROUP BY b.position, d.known_at
    WINDOW pos_w AS (PARTITION BY b.position ORDER BY d.known_at ROWS UNBOUNDED PRECEDING)
)"""

_TARGETS = """
targets AS (
    SELECT r.request_index, r.game_pk, r.as_of, r.with_lineups,
        g.season, g.official_date, g.venue_id, g.game_type, g.day_night, g.home_team_id
    FROM requests r JOIN games g USING (game_pk)
),
sides AS (
    SELECT t.*, 'home' AS side, g.home_team_id AS team_id, g.home_starter_id AS starter_id
    FROM targets t JOIN games g USING (game_pk)
    UNION ALL
    SELECT t.*, 'away', g.away_team_id, g.away_starter_id
    FROM targets t JOIN games g USING (game_pk)
)"""

_SIDE_FEATURES = """
side_raw AS (
    SELECT s.request_index, s.side, s.starter_id,
        ps.s_outs AS ps_outs, ps.s_bf AS ps_bf,
        ra9(ps.s_runs, ps.s_outs) AS ps_ra9,
        fip(ps.s_hr, ps.s_bb, ps.s_hbp, ps.s_so, ps.s_outs) AS ps_fip,
        (ps.s_so - ps.s_bb) / nullif(ps.s_bf, 0) AS ps_k_bb_pct,
        pp.s_outs AS pp_outs, pp.s_bf AS pp_bf,
        ra9(pp.s_runs, pp.s_outs) AS pp_ra9,
        fip(pp.s_hr, pp.s_bb, pp.s_hbp, pp.s_so, pp.s_outs) AS pp_fip,
        (pp.s_so - pp.s_bb) / nullif(pp.s_bf, 0) AS pp_k_bb_pct,
        pl.l5_apps, pl.l5_starts,
        pl.l5_outs / 3 / pl.l5_apps AS l5_ip,
        pl.l5_start_outs / 3 / nullif(pl.l5_starts, 0) AS l5_start_ip,
        ra9(pl.l5_runs, pl.l5_outs) AS l5_ra9,
        fip(pl.l5_hr, pl.l5_bb, pl.l5_hbp, pl.l5_so, pl.l5_outs) AS l5_fip,
        s.official_date - pl.official_date AS sp_rest_days,
        pl.pitches AS sp_last_pitches,
        ts.s_games, ts.s_decided, ts.s_wins / ts.s_decided AS s_win_pct,
        ts.s_rf / ts.s_games AS s_rpg, ts.s_ra / ts.s_games AS s_rapg,
        ts.s_woba_den, ts.s_woba_num / nullif(ts.s_woba_den, 0) AS s_woba,
        tp.s_games AS p_games, tp.s_decided AS p_decided, tp.s_wins / tp.s_decided AS p_win_pct,
        tp.s_rf / tp.s_games AS p_rpg, tp.s_ra / tp.s_games AS p_rapg,
        tp.s_woba_den AS p_woba_den, tp.s_woba_num / nullif(tp.s_woba_den, 0) AS p_woba,
        tl.l10_wins / tl.l10_decided AS form_last10_win_pct,
        (tl.l10_rf - tl.l10_ra) / tl.l10_games AS form_last10_run_diff,
        tl.l10_rf / tl.l10_games AS off_last10_rpg,
        tl.l10_woba_num / nullif(tl.l10_woba_den, 0) AS off_last10_woba,
        lf.lineup_woba, lf.lineup_pa, lf.lineup_batters_with_pa,
        ts.s_bp_outs, ts.s_bp_bf,
        ra9(ts.s_bp_runs, ts.s_bp_outs) AS s_bp_ra9,
        fip(ts.s_bp_hr, ts.s_bp_bb, ts.s_bp_hbp, ts.s_bp_so, ts.s_bp_outs) AS s_bp_fip,
        (ts.s_bp_so - ts.s_bp_bb) / nullif(ts.s_bp_bf, 0) AS s_bp_k_bb_pct,
        tp.s_bp_outs AS p_bp_outs, tp.s_bp_bf AS p_bp_bf,
        ra9(tp.s_bp_runs, tp.s_bp_outs) AS p_bp_ra9,
        fip(tp.s_bp_hr, tp.s_bp_bb, tp.s_bp_hbp, tp.s_bp_so, tp.s_bp_outs) AS p_bp_fip,
        (tp.s_bp_so - tp.s_bp_bb) / nullif(tp.s_bp_bf, 0) AS p_bp_k_bb_pct,
        ts.s_rot_starts, ts.s_rot_outs, ts.s_rot_bf,
        ts.s_rot_outs / 3 / ts.s_rot_starts AS s_rot_ip,
        ra9(ts.s_rot_runs, ts.s_rot_outs) AS s_rot_ra9,
        fip(ts.s_rot_hr, ts.s_rot_bb, ts.s_rot_hbp, ts.s_rot_so, ts.s_rot_outs) AS s_rot_fip,
        (ts.s_rot_so - ts.s_rot_bb) / nullif(ts.s_rot_bf, 0) AS s_rot_k_bb_pct,
        tp.s_rot_starts AS p_rot_starts, tp.s_rot_outs AS p_rot_outs, tp.s_rot_bf AS p_rot_bf,
        tp.s_rot_outs / 3 / tp.s_rot_starts AS p_rot_ip,
        ra9(tp.s_rot_runs, tp.s_rot_outs) AS p_rot_ra9,
        fip(tp.s_rot_hr, tp.s_rot_bb, tp.s_rot_hbp, tp.s_rot_so, tp.s_rot_outs) AS p_rot_fip,
        (tp.s_rot_so - tp.s_rot_bb) / nullif(tp.s_rot_bf, 0) AS p_rot_k_bb_pct,
        coalesce(tl.c_bp_pitches, 0) - coalesce(t1.c_bp_pitches, 0) AS bp_pitches_1d,
        coalesce(tl.c_bp_pitches, 0) - coalesce(t3.c_bp_pitches, 0) AS bp_pitches_3d,
        s.official_date - tl.official_date AS rest_days,
        (tl.venue_id <> s.venue_id)::INTEGER AS venue_change,
        coalesce(tl.c_games, 0) - coalesce(t7.c_games, 0) AS games_last_7d
    FROM sides s
    LEFT JOIN lineup_features lf USING (request_index, side)
    ASOF LEFT JOIN team_log ts
        ON ts.team_id = s.team_id AND ts.season = s.season AND ts.known_at <= s.as_of
    ASOF LEFT JOIN team_log tp
        ON tp.team_id = s.team_id AND tp.season = s.season - 1 AND tp.known_at <= s.as_of
    ASOF LEFT JOIN team_log tl
        ON tl.team_id = s.team_id AND tl.known_at <= s.as_of
    ASOF LEFT JOIN team_log t1
        ON t1.team_id = s.team_id AND t1.known_at <= s.as_of - INTERVAL 1 DAY
    ASOF LEFT JOIN team_log t3
        ON t3.team_id = s.team_id AND t3.known_at <= s.as_of - INTERVAL 3 DAY
    ASOF LEFT JOIN team_log t7
        ON t7.team_id = s.team_id AND t7.known_at <= s.as_of - INTERVAL 7 DAY
    ASOF LEFT JOIN pitcher_log ps
        ON ps.player_id = s.starter_id AND ps.season = s.season AND ps.known_at <= s.as_of
    ASOF LEFT JOIN pitcher_log pp
        ON pp.player_id = s.starter_id AND pp.season = s.season - 1 AND pp.known_at <= s.as_of
    ASOF LEFT JOIN pitcher_log pl
        ON pl.player_id = s.starter_id AND pl.known_at <= s.as_of
),
-- Openers: an announced starter who has been throwing short outings lately.
side_role AS (
    SELECT r.*, lg.*,
        coalesce(r.starter_id IS NOT NULL AND r.l5_apps >= {opener_min_apps}
            AND r.l5_ip < {opener_max_ip_per_app}
            AND coalesce(r.l5_start_ip < {opener_max_ip_per_start}, TRUE), FALSE) AS is_opener,
        CASE WHEN is_opener THEN lg.lg_rp_ra9 ELSE lg.lg_sp_ra9 END AS role_ra9,
        CASE WHEN is_opener THEN lg.lg_rp_fip ELSE lg.lg_sp_fip END AS role_fip,
        CASE WHEN is_opener THEN lg.lg_rp_k_bb_pct ELSE lg.lg_sp_k_bb_pct END AS role_k_bb_pct
    FROM side_raw r JOIN league_rates lg USING (request_index)
),
-- Cold start: this season's rate regressed toward last season's, itself
-- regressed toward the league's (starters, relievers, teams).
side_est AS (
    SELECT *,
        blend(pp_ra9, pp_outs, role_ra9, {k_outs}) AS own_prev_ra9,
        blend(pp_fip, pp_outs, role_fip, {k_outs}) AS own_prev_fip,
        blend(pp_k_bb_pct, pp_bf, role_k_bb_pct, {k_bf}) AS own_prev_k_bb_pct,
        blend(ps_ra9, ps_outs, own_prev_ra9, {k_outs}) AS own_ra9,
        blend(ps_fip, ps_outs, own_prev_fip, {k_outs}) AS own_fip,
        blend(ps_k_bb_pct, ps_bf, own_prev_k_bb_pct, {k_bf}) AS own_k_bb_pct,
        blend(p_bp_ra9, p_bp_outs, lg_rp_ra9, {k_outs}) AS bp_prev_ra9,
        blend(p_bp_fip, p_bp_outs, lg_rp_fip, {k_outs}) AS bp_prev_fip,
        blend(p_bp_k_bb_pct, p_bp_bf, lg_rp_k_bb_pct, {k_bf}) AS bp_prev_k_bb_pct,
        blend(s_bp_ra9, s_bp_outs, bp_prev_ra9, {k_outs}) AS bp_ra9,
        blend(s_bp_fip, s_bp_outs, bp_prev_fip, {k_outs}) AS bp_fip,
        blend(s_bp_k_bb_pct, s_bp_bf, bp_prev_k_bb_pct, {k_bf}) AS bp_k_bb_pct,
        blend(p_rot_ra9, p_rot_outs, lg_sp_ra9, {k_outs}) AS rot_prev_ra9,
        blend(p_rot_fip, p_rot_outs, lg_sp_fip, {k_outs}) AS rot_prev_fip,
        blend(p_rot_k_bb_pct, p_rot_bf, lg_sp_k_bb_pct, {k_bf}) AS rot_prev_k_bb_pct,
        blend(s_rot_ra9, s_rot_outs, rot_prev_ra9, {k_outs}) AS rot_ra9,
        blend(s_rot_fip, s_rot_outs, rot_prev_fip, {k_outs}) AS rot_fip,
        blend(s_rot_k_bb_pct, s_rot_bf, rot_prev_k_bb_pct, {k_bf}) AS rot_k_bb_pct,
        least(blend(s_rot_ip, s_rot_starts,
            blend(p_rot_ip, p_rot_starts, lg_sp_ip, {k_starts}), {k_starts}), 9) AS rot_ip,
        -- TBD: an unknown pitcher of the staff, rotation and bullpen weighted by
        -- the innings each covers in a nine-inning game.
        rot_ip / 9 AS tbd_rot_w,
        -- Opener: he covers his usual short outing, the bullpen the rest of a
        -- normal start (league innings per start).
        least(coalesce(l5_start_ip, l5_ip), lg_sp_ip) / lg_sp_ip AS opener_w,
        blend(p_win_pct, p_decided, 0.5, {k_team_prev}) AS prev_win_pct,
        blend(p_rpg, p_games, lg_rpg, {k_team_prev}) AS prev_rpg,
        blend(p_rapg, p_games, lg_rpg, {k_team_prev}) AS prev_rapg,
        blend(p_woba, p_woba_den, lg_woba, {k_team_prev_pa}) AS prev_woba,
        blend(s_win_pct, s_decided, prev_win_pct, {k_team}) AS win_pct,
        blend(s_rpg, s_games, prev_rpg, {k_team}) AS rpg,
        blend(s_rapg, s_games, prev_rapg, {k_team}) AS rapg,
        blend(s_woba, s_woba_den, prev_woba, {k_team_pa}) AS woba
    FROM side_role
),
side_features AS (
    SELECT request_index, side,
        (starter_id IS NOT NULL)::INTEGER AS sp_known,
        is_opener::INTEGER AS sp_is_opener,
        coalesce(ps_outs, 0) / 3 AS sp_season_ip,
        {slot_season}
        coalesce(pp_outs, 0) / 3 AS sp_prev_ip,
        {slot_prev}
        CASE WHEN starter_id IS NULL THEN rot_ip ELSE coalesce(l5_ip, lg_sp_ip) END
            AS sp_last5_ip_per_app,
        CASE WHEN starter_id IS NULL THEN sp_season_ra9 ELSE coalesce(l5_ra9, own_ra9) END
            AS sp_last5_ra9,
        CASE WHEN starter_id IS NULL THEN sp_season_fip ELSE coalesce(l5_fip, own_fip) END
            AS sp_last5_fip,
        coalesce(sp_rest_days, {typical_rest_days}) AS sp_rest_days,
        coalesce(sp_last_pitches, lg_sp_pitches) AS sp_last_pitches,
        coalesce(s_games, 0) AS form_season_games,
        win_pct AS form_season_win_pct,
        coalesce(form_last10_win_pct, win_pct) AS form_last10_win_pct,
        coalesce(form_last10_run_diff, rpg - rapg) AS form_last10_run_diff,
        rpg AS off_season_rpg,
        coalesce(off_last10_rpg, rpg) AS off_last10_rpg,
        woba AS off_season_woba,
        coalesce(off_last10_woba, woba) AS off_last10_woba,
        lineup_woba, lineup_pa, lineup_batters_with_pa,
        rapg AS def_season_rapg,
        coalesce(s_bp_outs, 0) / 3 AS bp_season_ip,
        bp_ra9 AS bp_season_ra9,
        bp_fip AS bp_season_fip,
        bp_pitches_1d, bp_pitches_3d,
        coalesce(rest_days, {offseason_rest_days}) AS rest_days,
        coalesce(venue_change, 0) AS venue_change,
        games_last_7d
    FROM side_est
)"""


def _slot(rate: str, own: str, rot: str, bp: str) -> str:
    """The starter slot's estimate of one rate: the announced starter's own,
    an opener blended with the bullpen, or a TBD starter's staff average."""
    return (
        f"CASE WHEN starter_id IS NULL THEN {rot} * tbd_rot_w + {bp} * (1 - tbd_rot_w)\n"
        f"            WHEN is_opener THEN {own} * opener_w + {bp} * (1 - opener_w)\n"
        f"            ELSE {own} END AS {rate},\n        "
    )


_SIDE_FEATURES = _SIDE_FEATURES.replace(
    "{slot_season}",
    "".join(
        _slot(f"sp_season_{r}", f"own_{r}", f"rot_{r}", f"bp_{r}")
        for r in ("ra9", "fip", "k_bb_pct")
    ),
).replace(
    "{slot_prev}",
    "".join(
        _slot(f"sp_prev_{r}", f"own_prev_{r}", f"rot_prev_{r}", f"bp_prev_{r}")
        for r in ("ra9", "fip", "k_bb_pct")
    ),
)

# Park factor: runs per game at the venue over the three prior seasons, over
# the league's, regressed toward 1 by games; a season counts only once all its
# results are known.
_GAME_FEATURES = """
venue_seasons AS (
    SELECT venue_id, season, sum(home_score + away_score) AS runs, count(*) AS games
    FROM done GROUP BY ALL
),
league_seasons AS (
    SELECT season, sum(home_score + away_score) AS runs, count(*) AS games,
        max(known_at) AS last_known
    FROM done GROUP BY ALL
),
park AS (
    SELECT t.request_index, sum(v.runs) AS v_runs, sum(v.games) AS v_games,
        sum(l.runs) AS l_runs, sum(l.games) AS l_games
    FROM targets t
    JOIN league_seasons l
        ON l.season BETWEEN t.season - 3 AND t.season - 1 AND l.last_known <= t.as_of
    LEFT JOIN venue_seasons v ON v.season = l.season AND v.venue_id = t.venue_id
    GROUP BY t.request_index
),
home_venue_log AS (
    SELECT home_team_id AS team_id, venue_id, known_at,
        count(*) OVER (PARTITION BY home_team_id, venue_id
            ORDER BY known_at, start_time, game_pk ROWS UNBOUNDED PRECEDING) AS c_games
    FROM done
    QUALIFY row_number() OVER (PARTITION BY home_team_id, venue_id, known_at
        ORDER BY start_time DESC, game_pk DESC) = 1
),
game_features AS (
    SELECT t.request_index, t.season,
        (t.game_type IN ('F', 'D', 'L', 'W'))::INTEGER AS is_postseason,
        (t.day_night = 'night')::INTEGER AS is_night,
        blend((p.v_runs / p.v_games) / (p.l_runs / p.l_games), p.v_games, 1.0, {k_park_games})
            AS park_factor,
        coalesce(p.v_games, 0) AS park_games,
        coalesce(hv.c_games, 0) - coalesce(hv_ago.c_games, 0) AS home_venue_games_365d
    FROM targets t
    LEFT JOIN park p USING (request_index)
    ASOF LEFT JOIN home_venue_log hv
        ON hv.team_id = t.home_team_id AND hv.venue_id = t.venue_id AND hv.known_at <= t.as_of
    ASOF LEFT JOIN home_venue_log hv_ago
        ON hv_ago.team_id = t.home_team_id AND hv_ago.venue_id = t.venue_id
        AND hv_ago.known_at <= t.as_of - INTERVAL 365 DAY
)"""

_MACROS = """
CREATE OR REPLACE TEMP MACRO woba_num(bb, ibb, hbp, h, d, t, hr) AS
    0.69 * (bb - ibb) + 0.72 * hbp + 0.89 * (h - d - t - hr) + 1.27 * d + 1.62 * t + 2.10 * hr;
CREATE OR REPLACE TEMP MACRO woba_den(ab, bb, ibb, sf, hbp) AS ab + bb - ibb + sf + hbp;
CREATE OR REPLACE TEMP MACRO ra9(runs, outs) AS
    CASE WHEN outs > 0 THEN runs * 27.0 / outs END;
CREATE OR REPLACE TEMP MACRO fip(hr, bb, hbp, so, outs) AS
    CASE WHEN outs > 0 THEN (13 * hr + 3 * (bb + hbp) - 2 * so) * 3.0 / outs + 3.10 END;
CREATE OR REPLACE TEMP MACRO blend(rate, n, prior, k) AS
    CASE WHEN n > 0 AND rate IS NOT NULL THEN (rate * n + prior * k) / (n + k) ELSE prior END;
"""


def compute_features(store: Store, requests: Sequence[FeatureRequest]) -> pa.Table:
    """The feature vector of each requested game at its reference time, one
    row per request in request order."""
    req = pa.Table.from_pylist(
        [
            {"game_pk": r.game_pk, "as_of": _aware(r.as_of), "with_lineups": r.with_lineups}
            for r in requests
        ],
        schema=_REQUEST_SCHEMA,
    ).append_column("request_index", pa.array(range(len(requests)), pa.int64()))
    elo = _elo_features(store, requests)
    columns = ",\n        ".join(
        f"CAST({_source(name)} AS {'INTEGER' if name == 'season' else 'FLOAT'}) AS {name}"
        for name in FEATURE_NAMES
    )
    sql = f"""
    WITH {_DONE}, {_TEAM_GAMES}, {_PITCHER_GAMES}, {_TARGETS}, {_LEAGUE}, {_BATTER_GAMES},
        {_SIDE_FEATURES}, {_GAME_FEATURES}
    SELECT r.game_pk, r.as_of, r.with_lineups,
        {columns}
    FROM requests r
    LEFT JOIN game_features g ON g.request_index = r.request_index
    LEFT JOIN elo e ON e.request_index = r.request_index
    LEFT JOIN side_features h ON h.request_index = r.request_index AND h.side = 'home'
    LEFT JOIN side_features a ON a.request_index = r.request_index AND a.side = 'away'
    ORDER BY r.request_index
    """
    sql = sql.format(**_PARAMETERS)
    with store.connect() as con:
        con.execute(_MACROS)
        con.register("requests", req)
        con.register("elo", elo)
        return con.sql(sql).to_arrow_table().cast(FEATURES.schema)


def low_confidence(row: Mapping[str, object]) -> bool:
    """A feature row whose prediction deserves less trust: a starter is not
    announced (TBD), so his features are only the team's staff average."""
    return any(row[f"{side}_sp_known"] == 0 for side in SIDES)


def build_features(store: Store, first: int, last: int, *, with_lineups: bool = True) -> int:
    """Compute and store the features of every game of seasons `first`..`last`
    at its evaluation reference time (`evaluation.reference_time`). Returns
    the number of rows written. Lineups are included by default: the morning
    vector is the same row with the lineup_* columns set to NULL."""
    games = [g for g in load_games(store, last) if g.season >= first]
    requests = [FeatureRequest(g.game_pk, reference_time(g), with_lineups) for g in games]
    table = compute_features(store, requests)
    return store.upsert(FEATURES, table.to_pylist())


def _source(name: str) -> str:
    """Where the SQL finds a feature column."""
    if name in GAME_FEATURES:
        return f"e.{name}" if name == "elo_home_prob" else f"g.{name}"
    side, feature = name.split("_", 1)
    return f"e.{name}" if feature == "elo" else f"{side[0]}.{feature}"


def _elo_features(store: Store, requests: Sequence[FeatureRequest]) -> pa.Table:
    """Default Elo, learned online from the results known at each reference
    time: P(home win) and both teams' ratings."""
    games = load_games(store)
    by_pk = {g.game_pk: g for g in games}
    history = History(games)
    elo = Elo()
    rows = []
    order = sorted(range(len(requests)), key=lambda i: requests[i].as_of)
    for i in order:
        game = by_pk.get(requests[i].game_pk)
        if game is None:
            continue
        (prob,) = elo.predict([game], history.until(requests[i].as_of))
        ratings = elo.ratings(game.season)
        rows.append(
            {
                "request_index": i,
                "elo_home_prob": prob,
                "home_elo": ratings.get(game.home_team_id, MEAN_RATING),
                "away_elo": ratings.get(game.away_team_id, MEAN_RATING),
            }
        )
    return pa.Table.from_pylist(rows, schema=_ELO_SCHEMA)


_ELO_SCHEMA = pa.schema(
    [
        ("request_index", pa.int64()),
        ("elo_home_prob", pa.float64()),
        ("home_elo", pa.float64()),
        ("away_elo", pa.float64()),
    ]
)


def _aware(instant: datetime) -> datetime:
    if instant.tzinfo is None:
        raise ValueError("as_of must carry a timezone")
    return instant
