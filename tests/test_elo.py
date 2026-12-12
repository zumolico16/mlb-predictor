"""Elo through the common model interface (`WinModel`).

Expected numbers are worked out from the Elo definition: with ratings R and
home advantage H, P(home) = 1 / (1 + 10^(-(R_home + H - R_away) / 400)), and
after the game each rating moves by K * (result - P).
"""

from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.elo import Elo
from mlb_predictor.model import Game, History

NYY, BOS, TB = 147, 111, 139


def game(pk, day, home, away, home_win, *, season=None, game_type="R", resumed_on=None):
    return Game(
        game_pk=pk,
        season=season or day.year,
        game_type=game_type,
        official_date=day,
        start_time=datetime(day.year, day.month, day.day, 23, 5, tzinfo=UTC),
        home_team_id=home,
        away_team_id=away,
        home_win=home_win,
        resumed_on=resumed_on,
    )


def morning(day):
    return datetime(day.year, day.month, day.day, 14, 0, tzinfo=UTC)  # 10:00 EDT


def predict_one(model, target, history_games):
    history = History(history_games).until(morning(target.official_date))
    return model.predict([target], history)[0]


def test_equal_teams_favour_the_home_side_by_the_home_advantage():
    model = Elo(k=4, home_advantage=24)
    target = game(1, date(2026, 4, 1), NYY, BOS, None)

    assert predict_one(model, target, []) == pytest.approx(0.534484, abs=1e-6)


def test_a_result_moves_both_ratings_by_k_times_the_surprise():
    model = Elo(k=4, home_advantage=24)
    first = game(1, date(2026, 4, 1), NYY, BOS, True)
    second = game(2, date(2026, 4, 2), NYY, BOS, None)

    # NYY +1.862, BOS -1.862 after the first game
    assert predict_one(model, second, [first]) == pytest.approx(0.539814, abs=1e-6)


def test_ratings_regress_toward_the_mean_between_seasons():
    model = Elo(k=4, home_advantage=24, season_regression=1 / 3)
    last_year = game(1, date(2025, 9, 1), NYY, BOS, True)
    opening_day = game(2, date(2026, 3, 26), NYY, BOS, None)

    # a gap of 2 * 1.862 shrinks to two thirds of it
    assert predict_one(model, opening_day, [last_year]) == pytest.approx(0.538038, abs=1e-6)


def test_ties_cancelled_and_unplayed_games_teach_nothing():
    model = Elo(k=4, home_advantage=24)
    tie = game(1, date(2016, 9, 29), NYY, BOS, None)  # like game 449244, 1-1
    target = game(2, date(2016, 9, 30), NYY, BOS, None)

    assert predict_one(model, target, [tie]) == pytest.approx(0.534484, abs=1e-6)


def test_fitting_then_predicting_matches_learning_everything_online():
    games = [
        game(1, date(2025, 6, 1), NYY, BOS, True),
        game(2, date(2025, 6, 2), BOS, TB, False),
        game(3, date(2026, 4, 1), TB, NYY, True),
    ]
    target = game(4, date(2026, 4, 2), NYY, TB, None)
    fitted = Elo()
    fitted.fit(History(games[:2]))

    assert predict_one(fitted, target, games) == pytest.approx(predict_one(Elo(), target, games))


def test_results_not_yet_known_at_the_reference_time_are_not_used():
    model = Elo()
    day = date(2026, 5, 10)
    doubleheader_1 = game(1, day, NYY, BOS, True)
    doubleheader_2 = game(2, day, NYY, BOS, None)
    future = game(3, day + timedelta(days=1), NYY, BOS, False)

    with_results = predict_one(model, doubleheader_2, [doubleheader_1, future])

    assert with_results == pytest.approx(predict_one(Elo(), doubleheader_2, []))


def test_a_suspended_game_counts_only_once_it_has_been_resumed():
    suspended = game(1, date(2026, 5, 1), NYY, BOS, True, resumed_on=date(2026, 5, 20))
    target = game(2, date(2026, 5, 10), NYY, BOS, None)

    assert predict_one(Elo(), target, [suspended]) == pytest.approx(predict_one(Elo(), target, []))


def test_a_model_refuses_a_history_older_than_what_it_already_learned():
    games = [game(1, date(2026, 5, 1), NYY, BOS, True)]
    model = Elo()
    model.fit(History(games))
    target = game(2, date(2026, 4, 1), NYY, BOS, None)

    with pytest.raises(ValueError, match="already learned"):
        predict_one(model, target, games)


def test_postseason_games_can_count_more():
    october = game(1, date(2025, 10, 5), NYY, BOS, True, game_type="D")
    target = game(2, date(2025, 10, 6), NYY, BOS, None, game_type="D")

    plain = predict_one(Elo(k=4, home_advantage=24), target, [october])
    heavier = predict_one(Elo(k=4, home_advantage=24, postseason_k_factor=2), target, [october])

    assert plain == pytest.approx(0.539814, abs=1e-6)
    assert heavier > plain
