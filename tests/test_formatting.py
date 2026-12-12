"""Numbers written the Portuguese way, as the app shows them."""

from mlb_predictor.formatting import decimal, integer, percent


def test_decimals_use_a_comma():
    assert decimal(0.693147, 4) == "0,6931"
    assert decimal(-0.0005, 5) == "-0,00050"


def test_thousands_are_separated_by_a_space():
    assert integer(25636) == "25 636"
    assert integer(950) == "950"


def test_percentages_use_a_comma_too():
    assert percent(0.5732) == "57,3%"
    assert percent(0.57, places=0) == "57%"
