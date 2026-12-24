
# convergence.py

import csv
import math
from pathlib import Path

import numpy as np

from config import (
    INITIAL_PRINCIPAL,
    N_STEPS,
    RISK_FREE_RATE,
    VOLATILITY_SCENARIOS,
    CORRELATION_SCENARIOS,
    COUPON_RATE,
    COUPON_BARRIER,
    AUTOCALL_BARRIER,
    MATURITY_BARRIER,
    N_ASSETS,
    RANDOM_SEED,
)

from market_simulation import (
    generate_standard_normals,
    simulate_market_paths,
)

from payoff_engine import calculate_phoenix_payoff
from valuation import calculate_risk_neutral_value


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

OUTPUT_DIR = Path(
    "results/monte_carlo_convergence"
)

PATH_COUNTS = [
    25_000,
    50_000,
    100_000,
    200_000,
]

CONFIDENCE_Z = 1.96


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def write_csv(filepath, rows):
    """Write experiment results to CSV."""

    if not rows:
        return

    with open(filepath, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def calculate_mean_and_ci(values):
    """
    Calculate the mean, standard error and
    approximate 95% confidence interval.
    """

    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Input contains non-finite values."
        )

    mean = np.mean(values)

    standard_error = (
        np.std(values, ddof=1)
        / np.sqrt(len(values))
    )

    lower = mean - CONFIDENCE_Z * standard_error
    upper = mean + CONFIDENCE_Z * standard_error

    return mean, standard_error, lower, upper


# --------------------------------------------------
# Simulate one risk-neutral scenario
# --------------------------------------------------

def simulate_scenario(
    volatility,
    rho,
    standard_normals,
):
    """Return path-level discounted Phoenix note values."""

    paths = simulate_market_paths(
        rho=rho,
        measure="risk_neutral",
        standard_normals=standard_normals,
        volatility=volatility,
    )

    payoff = calculate_phoenix_payoff(
        paths,
        principal=INITIAL_PRINCIPAL,
        coupon_rate=COUPON_RATE,
        coupon_barrier=COUPON_BARRIER,
        autocall_barrier=AUTOCALL_BARRIER,
        maturity_barrier=MATURITY_BARRIER,
        n_observations=N_STEPS,
    )

    valuation = calculate_risk_neutral_value(
        payoff,
        risk_free_rate=RISK_FREE_RATE,
        principal=INITIAL_PRINCIPAL,
    )

    return np.asarray(
        valuation["path_present_values"],
        dtype=float,
    )


# --------------------------------------------------
# Run convergence experiment
# --------------------------------------------------

def run_convergence_experiment():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Identify the extreme volatility and correlation
    # scenarios used in the primary interaction test.

    low_volatility = min(VOLATILITY_SCENARIOS)
    high_volatility = max(VOLATILITY_SCENARIOS)

    low_correlation = min(CORRELATION_SCENARIOS)
    high_correlation = max(CORRELATION_SCENARIOS)

    max_paths = max(PATH_COUNTS)

    print("\nMONTE CARLO CONVERGENCE ANALYSIS")
    print("=" * 65)

    print("Path counts:", PATH_COUNTS)
    print("Maximum paths:", max_paths)

    print("\nGenerating common standard-normal draws...")

    # Generate once. Every experiment uses a prefix
    # of these same draws.

    all_standard_normals = generate_standard_normals(
        n_paths=max_paths,
        n_steps=N_STEPS,
        n_assets=N_ASSETS,
        seed=RANDOM_SEED,
    )

    results = []

    # --------------------------------------------------
    # Four corner scenarios
    # --------------------------------------------------

    scenarios = {
        "low_vol_low_corr": (
            low_volatility,
            low_correlation,
        ),

        "low_vol_high_corr": (
            low_volatility,
            high_correlation,
        ),

        "high_vol_low_corr": (
            high_volatility,
            low_correlation,
        ),

        "high_vol_high_corr": (
            high_volatility,
            high_correlation,
        ),
    }

    # --------------------------------------------------
    # Evaluate each sample size
    # --------------------------------------------------

    for n_paths in PATH_COUNTS:

        print("\n" + "=" * 65)
        print(f"NUMBER OF PATHS: {n_paths:,}")
        print("=" * 65)

        # Use the first n_paths draws.
        standard_normals = all_standard_normals[
            :n_paths
        ]

        scenario_values = {}

        for scenario_name, (
            volatility,
            rho,
        ) in scenarios.items():

            print(
                f"\nRunning {scenario_name}: "
                f"vol={volatility:.0%}, "
                f"rho={rho:.2f}"
            )

            path_values = simulate_scenario(
                volatility=volatility,
                rho=rho,
                standard_normals=standard_normals,
            )

            if path_values.shape != (n_paths,):
                raise ValueError(
                    f"Unexpected valuation shape for "
                    f"{scenario_name}: {path_values.shape}"
                )

            scenario_values[scenario_name] = path_values

            mean_value, se, lower, upper = (
                calculate_mean_and_ci(path_values)
            )

            print(
                f"Estimated value: ₹{mean_value:,.2f}"
            )

            print(
                f"Standard error: ₹{se:,.2f}"
            )

            print(
                f"95% CI: "
                f"[₹{lower:,.2f}, ₹{upper:,.2f}]"
            )

        # --------------------------------------------------
        # Correlation effects
        # --------------------------------------------------

        low_vol_effect = (
            scenario_values["low_vol_high_corr"]
            - scenario_values["low_vol_low_corr"]
        )

        high_vol_effect = (
            scenario_values["high_vol_high_corr"]
            - scenario_values["high_vol_low_corr"]
        )

        low_effect_mean, low_effect_se, low_lower, low_upper = (
            calculate_mean_and_ci(low_vol_effect)
        )

        high_effect_mean, high_effect_se, high_lower, high_upper = (
            calculate_mean_and_ci(high_vol_effect)
        )

        # --------------------------------------------------
        # Primary interaction contrast
        # --------------------------------------------------

        interaction_values = (
            high_vol_effect - low_vol_effect
        )

        (
            interaction_mean,
            interaction_se,
            interaction_lower,
            interaction_upper,
        ) = calculate_mean_and_ci(interaction_values)

        z_statistic = (
            interaction_mean / interaction_se
            if interaction_se > 0
            else float("nan")
        )

        if np.isfinite(z_statistic):
            p_value = math.erfc(
                abs(z_statistic) / math.sqrt(2)
            )
        else:
            p_value = float("nan")

        result = {
            "number_of_paths": n_paths,

            "low_volatility_correlation_effect": float(
                low_effect_mean
            ),

            "low_volatility_effect_se": float(
                low_effect_se
            ),

            "low_volatility_effect_ci_lower": float(
                low_lower
            ),

            "low_volatility_effect_ci_upper": float(
                low_upper
            ),

            "high_volatility_correlation_effect": float(
                high_effect_mean
            ),

            "high_volatility_effect_se": float(
                high_effect_se
            ),

            "high_volatility_effect_ci_lower": float(
                high_lower
            ),

            "high_volatility_effect_ci_upper": float(
                high_upper
            ),

            "interaction_contrast": float(
                interaction_mean
            ),

            "interaction_standard_error": float(
                interaction_se
            ),

            "interaction_ci_lower": float(
                interaction_lower
            ),

            "interaction_ci_upper": float(
                interaction_upper
            ),

            "z_statistic": float(z_statistic),

            "two_sided_p_value": float(p_value),

            "number_of_paired_paths": n_paths,
        }

        results.append(result)

        print("\nCORRELATION EFFECTS")

        print(
            "Low volatility:",
            f"₹{low_effect_mean:,.2f}"
        )

        print(
            "High volatility:",
            f"₹{high_effect_mean:,.2f}"
        )

        print("\nINTERACTION RESULT")

        print(
            f"Interaction contrast: "
            f"₹{interaction_mean:,.2f}"
        )

        print(
            f"Standard error: "
            f"₹{interaction_se:,.2f}"
        )

        print(
            f"95% CI: "
            f"[₹{interaction_lower:,.2f}, "
            f"₹{interaction_upper:,.2f}]"
        )

        print(
            f"Z statistic: {z_statistic:.4f}"
        )

        if p_value == 0.0:
            print("Two-sided p-value: below floating-point precision")
        else:
            print(
                f"Two-sided p-value: {p_value:.6e}"
            )

    # --------------------------------------------------
    # Save convergence results
    # --------------------------------------------------

    output_file = (
        OUTPUT_DIR / "convergence_results.csv"
    )

    write_csv(
        output_file,
        results
    )

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CONVERGENCE EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nResults saved to:")
    print(output_file)

    print("\nINTERACTION CONVERGENCE SUMMARY")

    for result in results:

        print(
            f"\nPaths: "
            f"{result['number_of_paths']:,}"
        )

        print(
            f"Interaction: "
            f"₹{result['interaction_contrast']:,.2f}"
        )

        print(
            f"Standard error: "
            f"₹{result['interaction_standard_error']:,.2f}"
        )

        print(
            f"95% CI: "
            f"[₹{result['interaction_ci_lower']:,.2f}, "
            f"₹{result['interaction_ci_upper']:,.2f}]"
        )


if __name__ == "__main__":
    run_convergence_experiment()

