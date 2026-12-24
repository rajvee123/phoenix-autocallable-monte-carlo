
import numpy as np


def calculate_phoenix_payoff(
    paths,
    principal=1_000_000,
    coupon_rate=0.025,
    coupon_barrier=0.70,
    autocall_barrier=1.00,
    maturity_barrier=0.60,
    n_observations=8,
):
    """
    Calculate Phoenix note cashflows for simulated paths.

    Paths shape:
    (number of paths, 9 time points, 3 assets)

    Time points:
    Q0, Q1, ..., Q8
    """

    n_paths, n_times, n_assets = paths.shape

    if n_times != n_observations + 1:
        raise ValueError("Unexpected number of observation dates.")

    if n_assets != 3:
        raise ValueError("Expected exactly three underlying assets.")

    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError("Paths must contain finite positive levels.")

    # Normalize each underlying to its initial level.
    normalized_paths = paths / paths[:, 0:1, :]

    # Worst-performing underlying at each observation.
    worst_of = np.min(normalized_paths, axis=2)

    coupon_amount = principal * coupon_rate

    # Cashflow arrays: one column for each quarter Q1-Q8.
    coupon_cashflows = np.zeros(
        (n_paths, n_observations)
    )

    principal_cashflows = np.zeros(
        (n_paths, n_observations)
    )

    alive = np.ones(n_paths, dtype=bool)

    missed_coupons = np.zeros(n_paths, dtype=int)

    redemption_quarter = np.full(
        n_paths, n_observations
    )

    autocall_flag = np.zeros(n_paths, dtype=bool)

    coupon_eligible_count = np.zeros(n_observations)
    coupon_paid_count = np.zeros(n_observations)

    # Process each quarterly observation.
    for q in range(1, n_observations + 1):

        idx = q - 1

        # Only paths that have not already terminated.
        active_indices = np.where(alive)[0]

        if len(active_indices) == 0:
            break

        current_worst = worst_of[active_indices, q]

        # STEP 1: Coupon assessment.
        coupon_met = current_worst >= coupon_barrier

        coupon_eligible_count[idx] = len(active_indices)

        eligible_indices = active_indices[coupon_met]

        coupon_paid_count[idx] = len(eligible_indices)

        if len(eligible_indices) > 0:

            # Current coupon plus previously missed coupons.
            total_coupon = (
                coupon_amount
                * (1 + missed_coupons[eligible_indices])
            )

            coupon_cashflows[
                eligible_indices, idx
            ] = total_coupon

            # Reset coupon memory.
            missed_coupons[eligible_indices] = 0

        # Accumulate missed coupons for paths below barrier.
        missed_indices = active_indices[~coupon_met]

        missed_coupons[missed_indices] += 1

        # STEP 2: Autocall assessment (Q2-Q7).
        if 2 <= q <= 7:

            autocall_indices = active_indices[
                current_worst >= autocall_barrier
            ]

            if len(autocall_indices) > 0:

                principal_cashflows[
                    autocall_indices, idx
                ] = principal

                redemption_quarter[
                    autocall_indices
                ] = q

                autocall_flag[autocall_indices] = True

                alive[autocall_indices] = False

        # STEP 3: European maturity assessment (Q8).
        if q == 8:

            final_worst = current_worst

            # Full principal if final worst-of >= 60%.
            # Otherwise, principal redemption is reduced.
            redemption = np.where(
                final_worst >= maturity_barrier,
                principal,
                principal * final_worst
            )

            principal_cashflows[
                active_indices, idx
            ] = redemption

            redemption_quarter[
                active_indices
            ] = q

            alive[active_indices] = False

    # Principal repayment per path.
    principal_redemption = principal_cashflows.sum(axis=1)

    # Total coupon payments per path.
    total_coupons = coupon_cashflows.sum(axis=1)

    # Principal loss analysis.
    principal_loss = principal - principal_redemption

    loss_mask = principal_loss > 0

    # Conditional expected loss.
    expected_loss_given_loss = (
        principal_loss[loss_mask].mean()
        if np.any(loss_mask)
        else 0.0
    )

    # Coupon payment probabilities.
    conditional_coupon_probability = np.divide(
        coupon_paid_count,
        coupon_eligible_count,
        out=np.full(n_observations, np.nan),
        where=coupon_eligible_count > 0
    )

    unconditional_coupon_probability = (
        coupon_paid_count / n_paths
    )

    return {
        "worst_of": worst_of,
        "coupon_cashflows": coupon_cashflows,
        "principal_cashflows": principal_cashflows,
        "total_coupons": total_coupons,
        "principal_redemption": principal_redemption,
        "principal_loss": principal_loss,
        "autocall_flag": autocall_flag,
        "redemption_quarter": redemption_quarter,
        "coupon_eligible_count": coupon_eligible_count,
        "coupon_paid_count": coupon_paid_count,
        "conditional_coupon_probability": conditional_coupon_probability,
        "unconditional_coupon_probability": unconditional_coupon_probability,
        "autocall_probability": autocall_flag.mean(),
        "principal_loss_probability": loss_mask.mean(),
        "expected_principal_loss_given_loss": expected_loss_given_loss,
        "expected_total_coupons": total_coupons.mean(),
        "expected_redemption_time": (
            redemption_quarter.mean() * 0.25
        ),
    }

