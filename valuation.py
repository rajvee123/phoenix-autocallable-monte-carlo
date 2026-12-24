
import numpy as np


def calculate_risk_neutral_value(
    results,
    risk_free_rate=0.04,
    principal=1_000_000,
):
    """
    Estimate the model-implied risk-neutral value of a
    Phoenix note.

    Quarterly cashflows are discounted using continuous
    compounding at the INR risk-free rate.

    The function assumes cashflows were generated under
    the risk-neutral measure Q.
    """

    # --------------------------------------------------
    # 1. INPUT VALIDATION
    # --------------------------------------------------

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite.")

    if not np.isfinite(principal) or principal <= 0:
        raise ValueError("Principal must be positive and finite.")

    required_keys = {
        "coupon_cashflows",
        "principal_cashflows",
    }

    missing_keys = required_keys.difference(results)

    if missing_keys:
        raise KeyError(
            f"Missing payoff result fields: {missing_keys}"
        )

    coupons = np.asarray(
        results["coupon_cashflows"],
        dtype=float,
    )

    principal_flows = np.asarray(
        results["principal_cashflows"],
        dtype=float,
    )

    if coupons.ndim != 2:
        raise ValueError("Cashflow arrays must be 2D.")

    if coupons.shape != principal_flows.shape:
        raise ValueError(
            "Cashflow arrays must have matching shapes."
        )

    n_paths, n_observations = coupons.shape

    if n_paths == 0:
        raise ValueError("At least one path is required.")

    if n_observations == 0:
        raise ValueError(
            "At least one observation is required."
        )

    if not (
        np.all(np.isfinite(coupons))
        and np.all(np.isfinite(principal_flows))
    ):
        raise ValueError("Cashflows must be finite.")

    if np.any(coupons < 0) or np.any(principal_flows < 0):
        raise ValueError("Cashflows cannot be negative.")

    # Each path can receive principal redemption only once,
    # and cumulative redemption cannot exceed initial principal.
    total_principal_per_path = principal_flows.sum(axis=1)

    tolerance = max(1e-8, principal * 1e-10)

    if np.any(
        total_principal_per_path > principal + tolerance
    ):
        raise ValueError(
            "Cumulative principal redemption exceeds initial principal."
        )

    # --------------------------------------------------
    # 2. DISCOUNT FACTORS
    # --------------------------------------------------

    payment_times = (
        np.arange(1, n_observations + 1) / 4.0
    )

    discount_factors = np.exp(
        -risk_free_rate * payment_times
    )

    # --------------------------------------------------
    # 3. PATHWISE PRESENT VALUES
    # --------------------------------------------------

    discounted_coupon_cashflows = (
        coupons * discount_factors[np.newaxis, :]
    )

    discounted_principal_cashflows = (
        principal_flows * discount_factors[np.newaxis, :]
    )

    path_discounted_coupons = (
        discounted_coupon_cashflows.sum(axis=1)
    )

    path_discounted_principal = (
        discounted_principal_cashflows.sum(axis=1)
    )

    path_present_values = (
        path_discounted_coupons
        + path_discounted_principal
    )

    # --------------------------------------------------
    # 4. MONTE CARLO ESTIMATION
    # --------------------------------------------------

    estimated_value = float(
        np.mean(path_present_values)
    )

    if n_paths > 1:

        standard_error = float(
            np.std(path_present_values, ddof=1)
            / np.sqrt(n_paths)
        )

        confidence_interval_lower = (
            estimated_value - 1.96 * standard_error
        )

        confidence_interval_upper = (
            estimated_value + 1.96 * standard_error
        )

    else:

        standard_error = float("nan")
        confidence_interval_lower = float("nan")
        confidence_interval_upper = float("nan")

    # --------------------------------------------------
    # 5. CASHFLOW DECOMPOSITION
    # --------------------------------------------------

    mean_discounted_coupons = float(
        np.mean(path_discounted_coupons)
    )

    mean_discounted_principal = float(
        np.mean(path_discounted_principal)
    )

    reconciliation_error = (
        estimated_value
        - mean_discounted_coupons
        - mean_discounted_principal
    )

    # --------------------------------------------------
    # 6. RETURN RESULTS
    # --------------------------------------------------

    return {
        "estimated_value": estimated_value,
        "standard_error": standard_error,

        "confidence_interval_95": (
            float(confidence_interval_lower),
            float(confidence_interval_upper),
        ),

        "mean_discounted_coupons": mean_discounted_coupons,
        "mean_discounted_principal": mean_discounted_principal,

        "reconciliation_error": float(reconciliation_error),

        "path_present_values": path_present_values,
    }

