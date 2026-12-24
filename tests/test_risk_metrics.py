
import numpy as np

from risk_metrics import (
    calculate_var,
    calculate_expected_shortfall,
    calculate_risk_metrics,
)


def test_var_calculation():
    losses = np.array([0, 10, 20, 30])

    var = calculate_var(losses, 0.75)

    assert np.isclose(var, 22.5)


def test_expected_shortfall_calculation():
    losses = np.array([0, 10, 20, 30])

    es = calculate_expected_shortfall(losses, 0.50)

    assert np.isclose(es, 25.0)


def test_risk_metrics_without_coupons():
    results = {
        "coupon_cashflows": np.zeros((2, 2)),
        "principal_cashflows": np.array([
            [100, 0],
            [0, 50],
        ]),
        "principal_redemption": np.array([100, 50]),
    }

    metrics = calculate_risk_metrics(
        results,
        principal=100,
        discount_rate=0.0,
    )

    assert np.isclose(metrics["mean_principal_loss"], 25.0)
    assert np.isclose(metrics["principal_loss_probability"], 0.5)
    assert np.isclose(metrics["mean_present_value"], 75.0)
    assert np.isclose(metrics["mean_economic_loss"], 25.0)


def test_coupon_income_reduces_economic_loss():
    results = {
        "coupon_cashflows": np.array([
            [10, 10],
        ]),
        "principal_cashflows": np.array([
            [0, 100],
        ]),
        "principal_redemption": np.array([100]),
    }

    metrics = calculate_risk_metrics(
        results,
        principal=100,
        discount_rate=0.0,
    )

    assert np.isclose(metrics["mean_principal_loss"], 0.0)
    assert np.isclose(metrics["mean_economic_loss"], -20.0)
    assert np.isclose(metrics["mean_present_value"], 120.0)

