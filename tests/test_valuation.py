
import numpy as np

from valuation import calculate_risk_neutral_value


def test_zero_rate_value_equals_undiscounted_cashflows():
    results = {
        "coupon_cashflows": np.array([
            [10, 10],
            [20, 20],
        ]),
        "principal_cashflows": np.array([
            [0, 100],
            [0, 100],
        ]),
    }

    valuation = calculate_risk_neutral_value(
        results,
        risk_free_rate=0.0,
    )

    assert np.isclose(valuation["estimated_value"], 130.0)


def test_discounting_reduces_present_value():
    results = {
        "coupon_cashflows": np.zeros((2, 2)),
        "principal_cashflows": np.array([
            [0, 100],
            [0, 100],
        ]),
    }

    valuation = calculate_risk_neutral_value(
        results,
        risk_free_rate=0.04,
    )

    expected = 100 * np.exp(-0.04 * 0.5)

    assert np.isclose(valuation["estimated_value"], expected)


def test_standard_error_is_zero_for_identical_paths():
    results = {
        "coupon_cashflows": np.array([
            [10, 10],
            [10, 10],
            [10, 10],
        ]),
        "principal_cashflows": np.array([
            [0, 100],
            [0, 100],
            [0, 100],
        ]),
    }

    valuation = calculate_risk_neutral_value(
        results,
        risk_free_rate=0.04,
    )

    assert np.isclose(valuation["standard_error"], 0.0)


def test_coupon_and_principal_values_are_separated():
    results = {
        "coupon_cashflows": np.array([
            [10, 10],
        ]),
        "principal_cashflows": np.array([
            [0, 100],
        ]),
    }

    valuation = calculate_risk_neutral_value(
        results,
        risk_free_rate=0.0,
    )

    assert np.isclose(valuation["mean_discounted_coupons"], 20.0)
    assert np.isclose(valuation["mean_discounted_principal"], 100.0)
    assert np.isclose(valuation["estimated_value"], 120.0)
