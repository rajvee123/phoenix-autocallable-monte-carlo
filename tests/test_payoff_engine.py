
import numpy as np

from payoff_engine import calculate_phoenix_payoff


def make_paths(worst_levels):
    """
    Create one deterministic path for three identical assets.

    worst_levels contains Q0 through Q8.
    All three assets have the same level at each observation.
    """

    paths = np.zeros((1, 9, 3))

    for q, level in enumerate(worst_levels):
        paths[0, q, :] = level

    return paths


def test_all_coupons_paid_when_barrier_is_met():
    """All quarterly coupons should be paid when worst-of stays above 70%."""

    paths = make_paths([1.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])

    results = calculate_phoenix_payoff(paths)

    expected_coupon = 25_000

    assert np.all(
        results["coupon_cashflows"][0] == expected_coupon
    )

    assert results["total_coupons"][0] == 8 * expected_coupon

    assert results["principal_redemption"][0] == 1_000_000


def test_coupon_memory_accumulates_and_resets():
    """
    Q1 misses a coupon.
    Q2 pays two coupons.
    Q3 misses a coupon.
    Q4 pays two coupons.
    """

    paths = make_paths([
        1.0,
        0.65,
        0.75,
        0.65,
        0.75,
        0.80,
        0.80,
        0.80,
        0.80,
    ])

    results = calculate_phoenix_payoff(paths)

    expected_cashflows = np.array([
        0,
        50_000,
        0,
        50_000,
        25_000,
        25_000,
        25_000,
        25_000,
    ])

    np.testing.assert_array_equal(
        results["coupon_cashflows"][0],
        expected_cashflows
    )


def test_autocall_occurs_at_q2():
    """A worst-of level of 100% at Q2 should trigger autocall."""

    paths = make_paths([
        1.0,
        0.80,
        1.00,
        0.50,
        0.50,
        0.50,
        0.50,
        0.50,
        0.50,
    ])

    results = calculate_phoenix_payoff(paths)

    assert results["autocall_flag"][0]

    assert results["redemption_quarter"][0] == 2

    assert results["principal_redemption"][0] == 1_000_000

    # Coupon is paid at Q1 and Q2 before termination.
    assert results["coupon_cashflows"][0, 0] == 25_000
    assert results["coupon_cashflows"][0, 1] == 25_000

    # No cashflows after autocall.
    assert np.all(results["coupon_cashflows"][0, 2:] == 0)
    assert np.all(results["principal_cashflows"][0, 2:] == 0)


def test_q1_does_not_trigger_autocall():
    """Even above 100%, Q1 must not trigger autocall."""

    paths = make_paths([
        1.0,
        1.05,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
    ])

    results = calculate_phoenix_payoff(paths)

    assert not results["autocall_flag"][0]

    assert results["redemption_quarter"][0] == 8

    assert results["principal_redemption"][0] == 1_000_000


def test_european_maturity_barrier_protects_principal_at_65_percent():
    """
    No autocall occurs.
    Final worst-of is 65%, above the 60% maturity barrier.
    Full principal should be returned.
    """

    paths = make_paths([
        1.0,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.65,
    ])

    results = calculate_phoenix_payoff(paths)

    assert not results["autocall_flag"][0]

    assert results["principal_redemption"][0] == 1_000_000

    assert results["principal_loss"][0] == 0


def test_principal_loss_below_maturity_barrier():
    """
    No autocall occurs.
    Final worst-of is 50%, below the 60% maturity barrier.
    Only 50% of principal should be returned.
    """

    paths = make_paths([
        1.0,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.50,
    ])

    results = calculate_phoenix_payoff(paths)

    assert not results["autocall_flag"][0]

    assert results["principal_redemption"][0] == 500_000

    assert results["principal_loss"][0] == 500_000


def test_q8_does_not_trigger_autocall():
    """Q8 is maturity, not an autocall observation."""

    paths = make_paths([
        1.0,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        0.80,
        1.05,
    ])

    results = calculate_phoenix_payoff(paths)

    assert not results["autocall_flag"][0]

    assert results["redemption_quarter"][0] == 8

    assert results["principal_redemption"][0] == 1_000_000


def test_coupon_paid_at_exact_coupon_barrier():
    paths = make_paths([1.0, 0.70, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80])
    results = calculate_phoenix_payoff(paths)

    assert results["coupon_cashflows"][0, 0] == 25_000


def test_autocall_triggered_at_exact_autocall_barrier():
    paths = make_paths([1.0, 0.90, 1.00, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80])
    results = calculate_phoenix_payoff(paths)

    assert results["autocall_flag"][0]
    assert results["redemption_quarter"][0] == 2


def test_full_principal_at_exact_maturity_barrier():
    paths = make_paths([1.0, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.60])
    results = calculate_phoenix_payoff(paths)

    assert results["principal_redemption"][0] == 1_000_000


def test_principal_loss_just_below_maturity_barrier():
    paths = make_paths([1.0, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.5999])
    results = calculate_phoenix_payoff(paths)

    assert np.isclose(
        results["principal_redemption"][0],
        599_900
    )


def test_autocall_at_q7():
    paths = make_paths([1.0, 0.90, 0.90, 0.80, 0.80, 0.80, 0.80, 1.00, 0.80])
    results = calculate_phoenix_payoff(paths)

    assert results["autocall_flag"][0]
    assert results["redemption_quarter"][0] == 7
    assert results["principal_redemption"][0] == 1_000_000

