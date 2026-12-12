"""Scoring home-win probabilities against results.

`score(probabilities, home_wins)` gives log-loss (natural log), Brier score,
accuracy and calibration bins. A probability of exactly 0.5 counts as picking
the home team. Probabilities are clipped to [1e-15, 1 - 1e-15] for log-loss
so a confident miss costs a lot but stays finite. Calibration uses ten
equal-width bins ([0, 0.1), ..., [0.9, 1.0]); empty bins are left out.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

EPSILON = 1e-15
N_BINS = 10


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    n_games: int
    mean_predicted: float
    observed: float  # share of these games the home team won


@dataclass(frozen=True)
class Metrics:
    n_games: int
    log_loss: float
    brier: float
    accuracy: float
    calibration: list[CalibrationBin]


def favourite(p_home: float) -> str:
    """The side a home-win probability picks: "home" from 0.5 up, else "away"."""
    return "home" if p_home >= 0.5 else "away"


def favourite_won(p_home: float, home_win: bool) -> bool:
    """Whether the side `p_home` picks won (what `score`'s accuracy counts)."""
    return (favourite(p_home) == "home") == home_win


def score(probabilities: Sequence[float], home_wins: Sequence[bool]) -> Metrics:
    if len(probabilities) != len(home_wins):
        raise ValueError("probabilities and results differ in length")
    if not probabilities:
        raise ValueError("no games to score")
    n = len(probabilities)
    log_loss = brier = correct = 0.0
    bins: dict[int, list[tuple[float, bool]]] = {}
    for p, won in zip(probabilities, home_wins, strict=True):
        clipped = min(max(p, EPSILON), 1 - EPSILON)
        log_loss -= math.log(clipped if won else 1 - clipped)
        brier += (p - won) ** 2
        correct += favourite_won(p, won)
        bins.setdefault(min(int(p * N_BINS), N_BINS - 1), []).append((p, won))
    return Metrics(
        n_games=n,
        log_loss=log_loss / n,
        brier=brier / n,
        accuracy=correct / n,
        calibration=[_bin(i, bins[i]) for i in sorted(bins)],
    )


def _bin(index: int, members: list[tuple[float, bool]]) -> CalibrationBin:
    return CalibrationBin(
        lower=index / N_BINS,
        upper=(index + 1) / N_BINS,
        n_games=len(members),
        mean_predicted=sum(p for p, _ in members) / len(members),
        observed=sum(won for _, won in members) / len(members),
    )
