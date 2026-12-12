"""The Histórico page's queries over the sample store (conftest.py) and small known cases."""

import math
from datetime import date

import pytest

from mlb_predictor.app_history import (
    PastPrediction,
    by_confidence,
    cumulative,
    evaluate,
    filter_predictions,
    months_of,
    paired,
    past_predictions,
    teams_of,
    versions_of,
)


def test_past_predictions_put_each_prediction_beside_its_result(sample_store):
    rows = past_predictions(sample_store)

    final = next(r for r in rows if r.game_pk == 824414 and r.kind == "final")
    assert final.official_date == date(2026, 7, 18)
    assert final.away_team == "Pittsburgh Pirates"
    assert final.home_team == "Cleveland Guardians"
    assert (final.away_score, final.home_score) == (7, 1)
    assert final.p_home == 0.57
    assert final.home_win is False
    assert final.hit is False
    assert final.model_version == "lightgbm-20260713T090000Z"
    assert final.model_kind == "lightgbm"
    hit = next(r for r in rows if r.game_pk == 824412)
    assert hit.hit is True
    # 3 + 2 finals on 07-18, one morning per 07-17 game
    assert len([r for r in rows if r.official_date == date(2026, 7, 18)]) == 5


def _p(
    game_pk,
    p_home,
    home_win,
    *,
    day=date(2026, 7, 1),
    kind="morning",
    version="lightgbm-a",
    away=1,
    home=2,
    low=False,
):
    return PastPrediction(
        game_pk=game_pk,
        official_date=day,
        kind=kind,
        model_version=version,
        p_home=p_home,
        low_confidence=low,
        away_team_id=away,
        home_team_id=home,
        away_team=f"T{away}",
        home_team=f"T{home}",
        away_score=None,
        home_score=None,
        home_win=home_win,
    )


def test_filters_by_month_team_model_kind_version_and_prediction_kind():
    rows = [
        _p(1, 0.6, True, day=date(2026, 6, 30), away=1, home=2),
        _p(2, 0.6, True, day=date(2026, 7, 1), away=3, home=1, version="elo-x"),
        _p(3, 0.6, True, day=date(2026, 7, 2), away=3, home=4, kind="final"),
    ]

    def pks(**filters):
        return [r.game_pk for r in filter_predictions(rows, **filters)]

    assert pks() == [1, 2, 3]
    assert pks(months=[(2026, 7)]) == [2, 3]
    assert pks(teams=[1]) == [1, 2]  # home or away
    assert pks(model_kinds=["lightgbm"]) == [1, 3]
    assert pks(versions=["elo-x"]) == [2]
    assert pks(kinds=["final"]) == [3]
    assert pks(months=[(2026, 7)], teams=[3], kinds=["morning"]) == [2]


def test_evaluate_scores_only_judged_predictions():
    rows = [_p(1, 0.8, True), _p(2, 0.6, False), _p(3, 0.7, None)]

    m = evaluate(rows)

    assert m.n_games == 2
    assert m.accuracy == 0.5
    assert m.brier == pytest.approx((0.2**2 + 0.6**2) / 2)
    assert m.log_loss == pytest.approx(-(math.log(0.8) + math.log(0.4)) / 2)
    assert evaluate([_p(3, 0.7, None)]) is None


def test_cumulative_metrics_grow_day_by_day():
    rows = [
        _p(1, 0.8, True, day=date(2026, 7, 1)),
        _p(2, 0.6, False, day=date(2026, 7, 2)),
        _p(3, 0.7, True, day=date(2026, 7, 2)),
        _p(4, 0.9, None, day=date(2026, 7, 3)),  # not judged: no point
    ]

    points = cumulative(rows)

    assert [(pt.day, pt.n_games) for pt in points] == [(date(2026, 7, 1), 1), (date(2026, 7, 2), 3)]
    assert points[0].accuracy == 1.0
    assert points[1].accuracy == pytest.approx(2 / 3)
    assert points[1].brier == pytest.approx((0.04 + 0.36 + 0.09) / 3)
    assert points[1].log_loss == pytest.approx(-(math.log(0.8) + math.log(0.4) + math.log(0.7)) / 3)


def test_paired_keeps_games_with_both_a_morning_and_a_final_prediction():
    rows = [
        _p(1, 0.6, True),
        _p(1, 0.7, True, kind="final"),
        _p(2, 0.6, False),
        _p(3, 0.4, True, kind="final"),
    ]

    assert [(r.game_pk, r.kind) for r in paired(rows)] == [(1, "morning"), (1, "final")]


def test_by_confidence_splits_low_confidence_predictions_from_the_rest():
    rows = [
        _p(1, 0.6, True, low=True),
        _p(2, 0.6, False),
        _p(3, 0.6, True),
        _p(4, 0.3, None, low=True),
    ]

    split = by_confidence(rows)

    assert split["low"].n_games == 1
    assert split["low"].accuracy == 1.0
    assert split["normal"].n_games == 2
    assert split["normal"].accuracy == 0.5


def test_by_confidence_has_no_entry_for_a_group_without_judged_games():
    assert by_confidence([_p(1, 0.6, True)]) == {"normal": evaluate([_p(1, 0.6, True)])}


def test_choices_for_the_filters(sample_store):
    rows = past_predictions(sample_store)

    assert months_of(rows) == [(2026, 7)]
    teams = teams_of(rows)
    assert teams[114] == "Cleveland Guardians"
    assert list(teams.values()) == sorted(teams.values())
    assert versions_of(rows) == {"lightgbm": ["lightgbm-20260713T090000Z"]}


def test_sample_store_history_scores_known_values(sample_store):
    rows = past_predictions(sample_store)

    finals = evaluate(filter_predictions(rows, kinds=["final"]))
    assert finals.n_games == 2  # 824414 (.57, home lost) and 824657 (.38, home won)
    assert finals.accuracy == 0.0
    assert finals.brier == pytest.approx((0.57**2 + 0.62**2) / 2)
