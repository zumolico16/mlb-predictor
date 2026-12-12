"""Probability metrics on tiny cases worked out by hand."""

import math

import pytest

from mlb_predictor.metrics import CalibrationBin, favourite, favourite_won, score


def test_perfectly_confident_and_right_scores_zero_loss():
    metrics = score([1.0, 0.0], [True, False])

    assert metrics.n_games == 2
    assert metrics.log_loss == pytest.approx(0.0, abs=1e-12)
    assert metrics.brier == 0.0
    assert metrics.accuracy == 1.0


def test_coin_flip_scores_ln2_log_loss_and_quarter_brier():
    metrics = score([0.5, 0.5, 0.5, 0.5], [True, False, True, True])

    assert metrics.log_loss == pytest.approx(math.log(2))
    assert metrics.brier == pytest.approx(0.25)


def test_a_worked_example():
    # p = 0.8 home wins, 0.6 home loses, 0.3 home loses
    metrics = score([0.8, 0.6, 0.3], [True, False, False])

    # -(ln 0.8 + ln 0.4 + ln 0.7) / 3 = (0.22314 + 0.91629 + 0.35667) / 3
    assert metrics.log_loss == pytest.approx(0.498703, abs=1e-6)
    # (0.2² + 0.6² + 0.3²) / 3
    assert metrics.brier == pytest.approx(0.163333, abs=1e-6)
    assert metrics.accuracy == pytest.approx(2 / 3)


def test_a_probability_of_exactly_one_half_picks_the_home_team():
    assert score([0.5], [True]).accuracy == 1.0
    assert score([0.5], [False]).accuracy == 0.0


def test_certain_and_wrong_gives_a_large_but_finite_log_loss():
    metrics = score([1.0], [False])

    assert math.isfinite(metrics.log_loss)
    assert metrics.log_loss > 30


def test_calibration_groups_predictions_into_tenths_and_skips_empty_bins():
    metrics = score([0.05, 0.55, 0.58, 0.61, 1.0], [False, True, False, True, True])

    assert metrics.calibration == [
        CalibrationBin(lower=0.0, upper=0.1, n_games=1, mean_predicted=0.05, observed=0.0),
        CalibrationBin(
            lower=0.5, upper=0.6, n_games=2, mean_predicted=pytest.approx(0.565), observed=0.5
        ),
        CalibrationBin(lower=0.6, upper=0.7, n_games=1, mean_predicted=0.61, observed=1.0),
        CalibrationBin(lower=0.9, upper=1.0, n_games=1, mean_predicted=1.0, observed=1.0),
    ]


def test_scoring_nothing_is_an_error():
    with pytest.raises(ValueError, match="no games"):
        score([], [])


@pytest.mark.parametrize(
    ("p_home", "side", "won_if_home_wins"),
    [(0.62, "home", True), (0.5, "home", True), (0.41, "away", False)],
)
def test_the_favourite_is_home_from_even_odds_up_and_won_when_its_side_did(
    p_home, side, won_if_home_wins
):
    assert favourite(p_home) == side
    assert favourite_won(p_home, home_win=True) is won_if_home_wins
    assert favourite_won(p_home, home_win=False) is not won_if_home_wins
