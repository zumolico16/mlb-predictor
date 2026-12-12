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

The columns are listed and explained in `feature_catalog`. One SQL query
computes any number of requests at once (running sums per team, pitcher and
batter, then as-of joins on the instant results became known), so one game
alone gets exactly what it gets in a batch of all 28k games. Elo is learned
in Python, online, in reference-time order.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa

from mlb_predictor.elo import MEAN_RATING, Elo
from mlb_predictor.evaluation import reference_time
from mlb_predictor.feature_catalog import FEATURE_NAMES, GAME_FEATURES
from mlb_predictor.model import History, load_games
from mlb_predictor.store import FEATURES, Store


@dataclass(frozen=True)
class FeatureRequest:
    game_pk: int
    as_of: datetime
    with_lineups: bool = False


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
        sum(pitches) AS bp_pitches
    FROM pitcher_appearances WHERE NOT is_starter GROUP BY ALL
),
batting AS (
    SELECT game_pk, team_id, player_id, plate_appearances AS pa,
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
        sum(p.strikeouts) OVER last5 AS l5_so, sum(p.home_runs) OVER last5 AS l5_hr
    FROM pitcher_appearances p JOIN done d USING (game_pk)
    WINDOW
        season_w AS (PARTITION BY p.player_id, d.season
            ORDER BY d.known_at, d.start_time, p.game_pk ROWS UNBOUNDED PRECEDING),
        last5 AS (PARTITION BY p.player_id
            ORDER BY d.known_at, d.start_time, p.game_pk ROWS 4 PRECEDING)
    QUALIFY row_number() OVER (PARTITION BY p.player_id, d.known_at
        ORDER BY d.start_time DESC, p.game_pk DESC) = 1
)"""

# Every batter's running totals over his whole career, for one-year windows.
_BATTER_GAMES = """
batter_log AS (
    SELECT b.player_id, d.known_at,
        sum(b.pa) OVER ever AS c_pa,
        sum(b.woba_num) OVER ever AS c_woba_num,
        sum(b.woba_den) OVER ever AS c_woba_den
    FROM batting b JOIN done d USING (game_pk)
    WINDOW ever AS (PARTITION BY b.player_id ORDER BY d.known_at, d.start_time, b.game_pk
        ROWS UNBOUNDED PRECEDING)
    QUALIFY row_number() OVER (PARTITION BY b.player_id, d.known_at
        ORDER BY d.start_time DESC, b.game_pk DESC) = 1
),
lineup_batters AS (
    SELECT s.request_index, s.side,
        coalesce(cur.c_pa, 0) - coalesce(ago.c_pa, 0) AS pa,
        coalesce(cur.c_woba_num, 0) - coalesce(ago.c_woba_num, 0) AS woba_num,
        coalesce(cur.c_woba_den, 0) - coalesce(ago.c_woba_den, 0) AS woba_den
    FROM sides s
    JOIN lineups l ON l.game_pk = s.game_pk AND l.side = s.side
    ASOF LEFT JOIN batter_log cur
        ON cur.player_id = l.player_id AND cur.known_at <= s.as_of
    ASOF LEFT JOIN batter_log ago
        ON ago.player_id = l.player_id AND ago.known_at <= s.as_of - INTERVAL 365 DAY
    WHERE s.with_lineups
),
lineup_features AS (
    SELECT request_index, side,
        sum(woba_num) / nullif(sum(woba_den), 0) AS lineup_woba,
        sum(pa) AS lineup_pa,
        count(*) FILTER (pa > 0) AS lineup_batters_with_pa
    FROM lineup_batters GROUP BY ALL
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
side_features AS (
    SELECT s.request_index, s.side,
        (s.starter_id IS NOT NULL)::INTEGER AS sp_known,
        ps.s_outs / 3 AS sp_season_ip,
        ra9(ps.s_runs, ps.s_outs) AS sp_season_ra9,
        fip(ps.s_hr, ps.s_bb, ps.s_hbp, ps.s_so, ps.s_outs) AS sp_season_fip,
        (ps.s_so - ps.s_bb) / nullif(ps.s_bf, 0) AS sp_season_k_bb_pct,
        pp.s_outs / 3 AS sp_prev_ip,
        ra9(pp.s_runs, pp.s_outs) AS sp_prev_ra9,
        fip(pp.s_hr, pp.s_bb, pp.s_hbp, pp.s_so, pp.s_outs) AS sp_prev_fip,
        (pp.s_so - pp.s_bb) / nullif(pp.s_bf, 0) AS sp_prev_k_bb_pct,
        pl.l5_outs / 3 / pl.l5_apps AS sp_last5_ip_per_app,
        ra9(pl.l5_runs, pl.l5_outs) AS sp_last5_ra9,
        fip(pl.l5_hr, pl.l5_bb, pl.l5_hbp, pl.l5_so, pl.l5_outs) AS sp_last5_fip,
        s.official_date - pl.official_date AS sp_rest_days,
        pl.pitches AS sp_last_pitches,
        ts.s_games AS form_season_games,
        ts.s_wins / ts.s_decided AS form_season_win_pct,
        tl.l10_wins / tl.l10_decided AS form_last10_win_pct,
        (tl.l10_rf - tl.l10_ra) / tl.l10_games AS form_last10_run_diff,
        ts.s_rf / ts.s_games AS off_season_rpg,
        tl.l10_rf / tl.l10_games AS off_last10_rpg,
        ts.s_woba_num / nullif(ts.s_woba_den, 0) AS off_season_woba,
        tl.l10_woba_num / nullif(tl.l10_woba_den, 0) AS off_last10_woba,
        lf.lineup_woba, lf.lineup_pa, lf.lineup_batters_with_pa,
        ts.s_ra / ts.s_games AS def_season_rapg,
        ts.s_bp_outs / 3 AS bp_season_ip,
        ra9(ts.s_bp_runs, ts.s_bp_outs) AS bp_season_ra9,
        fip(ts.s_bp_hr, ts.s_bp_bb, ts.s_bp_hbp, ts.s_bp_so, ts.s_bp_outs) AS bp_season_fip,
        coalesce(tl.c_bp_pitches, 0) - coalesce(t1.c_bp_pitches, 0) AS bp_pitches_1d,
        coalesce(tl.c_bp_pitches, 0) - coalesce(t3.c_bp_pitches, 0) AS bp_pitches_3d,
        s.official_date - tl.official_date AS rest_days,
        (tl.venue_id <> s.venue_id)::INTEGER AS venue_change,
        coalesce(tl.c_games, 0) - coalesce(t7.c_games, 0) AS games_last_7d
    FROM sides s
    LEFT JOIN lineup_features lf USING (request_index, side)
    ASOF LEFT JOIN team_log ts
        ON ts.team_id = s.team_id AND ts.season = s.season AND ts.known_at <= s.as_of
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
)"""

# Park factor: runs per game at the venue over the three prior seasons, over
# the league's; a season counts only once all its results are known.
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
        (p.v_runs / p.v_games) / (p.l_runs / p.l_games) AS park_factor,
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
    WITH {_DONE}, {_TEAM_GAMES}, {_PITCHER_GAMES}, {_TARGETS}, {_BATTER_GAMES},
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
    with store.connect() as con:
        con.execute(_MACROS)
        con.register("requests", req)
        con.register("elo", elo)
        return con.sql(sql).to_arrow_table().cast(FEATURES.schema)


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
