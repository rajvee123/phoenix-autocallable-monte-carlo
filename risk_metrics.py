
# risk_metrics.py

import numpy as np


def calculate_var(losses, confidence_level):
    """
    Calculate empirical Value at Risk.

    Positive VaR represents a loss threshold.
    Negative VaR represents a gain threshold.
    """

    losses = np.asarray(losses, dtype=float)

    if losses.ndim != 1 or len(losses) == 0:
        raise ValueError("Losses must be a non-empty 1D array.")

    if not np.all(np.isfinite(losses)):
        raise ValueError("Losses must contain only finite values.")

    if not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    return float(np.quantile(losses, confidence_level))


def calculate_expected_shortfall(losses, confidence_level):
    """
    Calculate empirical Expected Shortfall (upper-tail mean).

    Uses fractional weighting at the tail boundary.
    """

    losses = np.asarray(losses, dtype=float)

    if losses.ndim != 1 or len(losses) == 0:
        raise ValueError("Losses must be a non-empty 1D array.")

    if not np.all(np.isfinite(losses)):
        raise ValueError("Losses must contain only finite values.")

    if not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    sorted_losses = np.sort(losses)[::-1]

    tail_count = (1 - confidence_level) * len(sorted_losses)

    whole_count = int(np.floor(tail_count))
    fractional_count = tail_count - whole_count

    tail_sum = np.sum(sorted_losses[:whole_count])

    if fractional_count > 0:
        tail_sum += (
            fractional_count * sorted_losses[whole_count]
        )

    return float(tail_sum / tail_count)


def calculate_risk_metrics(
    results,
    principal=1_000_000,
    discount_rate=0.04,
    confidence_levels=(0.95, 0.99),
):
    """
    Calculate principal-loss and discounted economic-loss metrics.

    Discounting convention:
        DF(t) = exp(-r * t)

    The discount rate is an annual continuously compounded rate.

    Parameters
    ----------
    results : dict
        Output from calculate_phoenix_payoff().

    principal : float
        Initial investment.

    discount_rate : float
        Annual continuously compounded discount rate.

    confidence_levels : tuple
        Confidence levels for VaR and Expected Shortfall.

    Returns
    -------
    dict
        Risk metrics and underlying loss distributions.
    """

    # --------------------------------------------------
    # 1. INPUT VALIDATION
    # --------------------------------------------------

    if not np.isfinite(principal) or principal <= 0:
        raise ValueError(
            "Principal must be positive and finite."
        )

    if not np.isfinite(discount_rate):
        raise ValueError(
            "Discount rate must be finite."
        )

    try:
        confidence_levels = tuple(confidence_levels)
    except TypeError:
        raise ValueError(
            "Confidence levels must be an iterable of probabilities."
        )

    if len(confidence_levels) == 0:
        raise ValueError(
            "At least one confidence level is required."
        )

    for confidence in confidence_levels:

        if (
            not np.isfinite(confidence)
            or not 0 < confidence < 1
        ):
            raise ValueError(
                "All confidence levels must be between 0 and 1."
            )

    if len(set(confidence_levels)) != len(confidence_levels):
        raise ValueError(
            "Confidence levels must be unique."
        )

    required_keys = {
        "coupon_cashflows",
        "principal_cashflows",
        "principal_redemption",
    }

    missing_keys = required_keys.difference(results)

    if missing_keys:
        raise KeyError(
            f"Missing payoff result fields: {missing_keys}"
        )

    coupon_cashflows = np.asarray(
        results["coupon_cashflows"], dtype=float
    )

    principal_cashflows = np.asarray(
        results["principal_cashflows"], dtype=float
    )

    principal_redemption = np.asarray(
        results["principal_redemption"], dtype=float
    )

    if coupon_cashflows.ndim != 2:
        raise ValueError(
            "Coupon cashflows must be a 2D array."
        )

    if coupon_cashflows.shape[0] == 0:
        raise ValueError(
            "Cashflow arrays cannot be empty."
        )

    if coupon_cashflows.shape[1] == 0:
        raise ValueError(
            "Cashflow arrays cannot be empty."
        )

    if principal_cashflows.shape != coupon_cashflows.shape:
        raise ValueError(
            "Coupon and principal cashflow shapes must match."
        )

    if principal_redemption.shape != (
        coupon_cashflows.shape[0],
    ):
        raise ValueError(
            "Principal redemption must have one value per path."
        )

    if not (
        np.all(np.isfinite(coupon_cashflows))
        and np.all(np.isfinite(principal_cashflows))
        and np.all(np.isfinite(principal_redemption))
    ):
        raise ValueError(
            "Cashflows must contain only finite values."
        )

    if (
        np.any(coupon_cashflows < 0)
        or np.any(principal_cashflows < 0)
        or np.any(principal_redemption < 0)
    ):
        raise ValueError(
            "Cashflows and redemption cannot be negative."
        )

    # --------------------------------------------------
    # 2. PRINCIPAL LOSS DISTRIBUTION
    # --------------------------------------------------

    principal_losses = (
        principal - principal_redemption
    )

    # --------------------------------------------------
    # 3. DISCOUNTED ECONOMIC LOSS DISTRIBUTION
    # --------------------------------------------------

    n_paths, n_observations = coupon_cashflows.shape

    quarter_numbers = np.arange(
        1,
        n_observations + 1
    )

    payment_times = quarter_numbers / 4.0

    # Continuous discounting
    discount_factors = np.exp(
        -discount_rate * payment_times
    )

    total_cashflows = (
        coupon_cashflows + principal_cashflows
    )

    discounted_cashflows = (
        total_cashflows
        * discount_factors[np.newaxis, :]
    )

    present_values = np.sum(
        discounted_cashflows,
        axis=1,
    )

    economic_losses = (
        principal - present_values
    )

    # --------------------------------------------------
    # 4. SUMMARY METRICS
    # --------------------------------------------------

    discounted_coupon_values = np.sum(
        coupon_cashflows
        * discount_factors[np.newaxis, :],
        axis=1,
    )

    discounted_principal_values = np.sum(
        principal_cashflows
        * discount_factors[np.newaxis, :],
        axis=1,
    )

    metrics = {
        "mean_principal_loss": float(
            np.mean(principal_losses)
        ),

        "principal_loss_probability": float(
            np.mean(principal_losses > 0)
        ),

        "mean_present_value": float(
            np.mean(present_values)
        ),

        "mean_economic_loss": float(
            np.mean(economic_losses)
        ),

        "mean_discounted_coupon_value": float(
            np.mean(discounted_coupon_values)
        ),

        "mean_discounted_principal_value": float(
            np.mean(discounted_principal_values)
        ),
    }

    # --------------------------------------------------
    # 5. VaR AND EXPECTED SHORTFALL
    # --------------------------------------------------

    for confidence in confidence_levels:

        confidence_label = int(
            round(confidence * 100)
        )

        metrics[
            f"principal_var_{confidence_label}"
        ] = calculate_var(
            principal_losses,
            confidence,
        )

        metrics[
            f"principal_es_{confidence_label}"
        ] = calculate_expected_shortfall(
            principal_losses,
            confidence,
        )

        metrics[
            f"economic_var_{confidence_label}"
        ] = calculate_var(
            economic_losses,
            confidence,
        )

        metrics[
            f"economic_es_{confidence_label}"
        ] = calculate_expected_shortfall(
            economic_losses,
            confidence,
        )

    # --------------------------------------------------
    # 6. RETAIN PATH-LEVEL DISTRIBUTIONS
    # --------------------------------------------------

    metrics["principal_losses"] = principal_losses
    metrics["economic_losses"] = economic_losses
    metrics["present_values"] = present_values

    return metrics

