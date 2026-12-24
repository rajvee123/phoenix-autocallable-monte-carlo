
# quanto_experiment.py

"""
Quanto sensitivity analysis for a worst-of Phoenix autocallable note.

Purpose:
    Test whether the volatility-equity-correlation valuation interaction
    remains robust under alternative equity-FX correlation assumptions.

Design:
    - 3 volatility scenarios
    - 4 equity-equity correlation scenarios
    - 3 equity-FX correlation scenarios
    - 200,000 Monte Carlo paths
    - Common random numbers across all scenarios
    - Risk-neutral valuation in INR
    - Reduced-form quanto drift adjustment

The same equity-FX correlation is applied to both foreign assets
(S&P 500 and EURO STOXX 50) in this initial sensitivity experiment.

Outputs:
    results/quanto_sensitivity/scenario_results.csv
    results/quanto_sensitivity/correlation_effects.csv
    results/quanto_sensitivity/interaction_results.csv
"""

import csv
from pathlib import Path

import numpy as np

from config import (
    INITIAL_PRINCIPAL,
    N_ASSETS,
    N_STEPS,
    RANDOM_SEED,
    RISK_FREE_RATE,
    VOLATILITY_SCENARIOS,
    CORRELATION_SCENARIOS,
    QUANTO_CORRELATION_SCENARIOS,
)

from market_simulation import (
    generate_standard_normals,
    simulate_market_paths,
)

from payoff_engine import calculate_phoenix_payoff
from valuation import calculate_risk_neutral_value


# ---------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ---------------------------------------------------------

N_PATHS = 200_000

OUTPUT_DIR = Path("results") / "quanto_sensitivity"

# Equity correlation endpoints used for the interaction test.
LOW_EQUITY_CORRELATION = min(CORRELATION_SCENARIOS)
HIGH_EQUITY_CORRELATION = max(CORRELATION_SCENARIOS)

Z_95 = 1.96


# ---------------------------------------------------------
# STATISTICAL HELPERS
# ---------------------------------------------------------

def calculate_mean_se_ci(values):
    """
    Calculate mean, standard error and normal-approximation 95% CI.
    """

    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Expected a one-dimensional array with at least 2 values.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Input contains non-finite values.")

    mean = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))

    lower = mean - Z_95 * standard_error
    upper = mean + Z_95 * standard_error

    return mean, standard_error, lower, upper


def write_csv(file_path, rows):
    """
    Write a list of dictionaries to CSV.
    """

    if not rows:
        raise ValueError(f"No rows supplied for {file_path}")

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def run_quanto_experiment():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("QUANTO SENSITIVITY ANALYSIS")
    print("=" * 76)

    print(f"Monte Carlo paths: {N_PATHS:,}")
    print(f"Volatility scenarios: {VOLATILITY_SCENARIOS}")
    print(f"Equity correlations: {CORRELATION_SCENARIOS}")
    print(f"Equity-FX correlations: {QUANTO_CORRELATION_SCENARIOS}")
    print("Foreign assets: S&P 500 and EURO STOXX 50")
    print("Measure: Risk-neutral INR")
    print("Common random numbers: Enabled")

    # Generate one common set of independent standard-normal draws.
    # Every scenario uses these same draws.
    standard_normals = generate_standard_normals(
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        n_assets=N_ASSETS,
        seed=RANDOM_SEED,
    )

    scenario_rows = []

    # Store pathwise PVs for paired correlation and interaction analysis.
    pathwise_values = {}

    total_scenarios = (
        len(VOLATILITY_SCENARIOS)
        * len(CORRELATION_SCENARIOS)
        * len(QUANTO_CORRELATION_SCENARIOS)
    )

    scenario_number = 0

    for volatility in VOLATILITY_SCENARIOS:

        for equity_fx_corr in QUANTO_CORRELATION_SCENARIOS:

            for equity_corr in CORRELATION_SCENARIOS:

                scenario_number += 1

                print(
                    f"\nScenario {scenario_number}/{total_scenarios}: "
                    f"Vol={volatility:.0%}, "
                    f"Equity rho={equity_corr:.2f}, "
                    f"Equity-FX rho={equity_fx_corr:+.2f}"
                )

                # Simulate risk-neutral INR-measure equity paths
                # with the quanto-adjusted foreign equity drifts.
                paths = simulate_market_paths(
                    rho=equity_corr,
                    measure="risk_neutral",
                    standard_normals=standard_normals,
                    volatility=volatility,
                    use_quanto=True,
                    equity_fx_correlations=(
                        equity_fx_corr,
                        equity_fx_corr,
                    ),
                )

                # Apply the frozen Phoenix payoff specification.
                payoff_results = calculate_phoenix_payoff(paths)

                # Discount cashflows using the domestic INR risk-free rate.
                valuation = calculate_risk_neutral_value(
                    payoff_results,
                    risk_free_rate=RISK_FREE_RATE,
                    principal=INITIAL_PRINCIPAL,
                )

                path_pvs = np.asarray(
                    valuation["path_present_values"],
                    dtype=float,
                )

                if path_pvs.shape != (N_PATHS,):
                    raise ValueError(
                        "Unexpected path_present_values shape: "
                        f"{path_pvs.shape}"
                    )

                key = (
                    float(volatility),
                    float(equity_fx_corr),
                    float(equity_corr),
                )

                pathwise_values[key] = path_pvs

                ci_lower, ci_upper = valuation["confidence_interval_95"]

                row = {
                    "volatility": volatility,
                    "equity_correlation": equity_corr,
                    "equity_fx_correlation": equity_fx_corr,
                    "n_paths": N_PATHS,
                    "estimated_value": valuation["estimated_value"],
                    "standard_error": valuation["standard_error"],
                    "ci_95_lower": ci_lower,
                    "ci_95_upper": ci_upper,
                    "mean_discounted_coupons": (
                        valuation["mean_discounted_coupons"]
                    ),
                    "mean_discounted_principal": (
                        valuation["mean_discounted_principal"]
                    ),
                }

                scenario_rows.append(row)

                print(
                    f"  Estimated value: "
                    f"₹{valuation['estimated_value']:,.2f}"
                )
                print(
                    f"  Monte Carlo SE: "
                    f"₹{valuation['standard_error']:,.2f}"
                )
                print(
                    f"  Coupon PV: "
                    f"₹{valuation['mean_discounted_coupons']:,.2f}"
                )
                print(
                    f"  Principal PV: "
                    f"₹{valuation['mean_discounted_principal']:,.2f}"
                )

    # -----------------------------------------------------
    # CORRELATION EFFECTS
    # -----------------------------------------------------

    print("\n" + "=" * 76)
    print("CORRELATION EFFECTS")
    print("=" * 76)

    correlation_effect_rows = []

    for volatility in VOLATILITY_SCENARIOS:

        for equity_fx_corr in QUANTO_CORRELATION_SCENARIOS:

            low_key = (
                float(volatility),
                float(equity_fx_corr),
                float(LOW_EQUITY_CORRELATION),
            )

            high_key = (
                float(volatility),
                float(equity_fx_corr),
                float(HIGH_EQUITY_CORRELATION),
            )

            low_values = pathwise_values[low_key]
            high_values = pathwise_values[high_key]

            # Positive effect means valuation increases as equity
            # correlation rises from its low to high scenario.
            paired_effect = high_values - low_values

            mean, se, lower, upper = calculate_mean_se_ci(
                paired_effect
            )

            row = {
                "volatility": volatility,
                "equity_fx_correlation": equity_fx_corr,
                "equity_correlation_change": (
                    f"{LOW_EQUITY_CORRELATION:.2f}"
                    f" to {HIGH_EQUITY_CORRELATION:.2f}"
                ),
                "mean_valuation_effect": mean,
                "paired_standard_error": se,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
            }

            correlation_effect_rows.append(row)

            print(
                f"Vol={volatility:.0%}, "
                f"Equity-FX rho={equity_fx_corr:+.2f}: "
                f"₹{mean:,.2f} "
                f"(95% CI: ₹{lower:,.2f} to ₹{upper:,.2f})"
            )

    # -----------------------------------------------------
    # VOLATILITY-CORRELATION INTERACTION
    # -----------------------------------------------------

    print("\n" + "=" * 76)
    print("VOLATILITY-CORRELATION INTERACTION")
    print("=" * 76)

    interaction_rows = []

    low_volatility = min(VOLATILITY_SCENARIOS)
    high_volatility = max(VOLATILITY_SCENARIOS)

    for equity_fx_corr in QUANTO_CORRELATION_SCENARIOS:

        low_vol_low_corr = pathwise_values[
            (
                float(low_volatility),
                float(equity_fx_corr),
                float(LOW_EQUITY_CORRELATION),
            )
        ]

        low_vol_high_corr = pathwise_values[
            (
                float(low_volatility),
                float(equity_fx_corr),
                float(HIGH_EQUITY_CORRELATION),
            )
        ]

        high_vol_low_corr = pathwise_values[
            (
                float(high_volatility),
                float(equity_fx_corr),
                float(LOW_EQUITY_CORRELATION),
            )
        ]

        high_vol_high_corr = pathwise_values[
            (
                float(high_volatility),
                float(equity_fx_corr),
                float(HIGH_EQUITY_CORRELATION),
            )
        ]

        # Pathwise difference-in-differences:
        #
        # [V(high vol, high equity corr) - V(high vol, low equity corr)]
        # -
        # [V(low vol, high equity corr) - V(low vol, low equity corr)]
        #
        # This paired estimator preserves common random numbers.

        interaction_values = (
            high_vol_high_corr
            - high_vol_low_corr
            - low_vol_high_corr
            + low_vol_low_corr
        )

        mean, se, lower, upper = calculate_mean_se_ci(
            interaction_values
        )

        z_statistic = mean / se if se > 0 else np.nan

        row = {
            "equity_fx_correlation": equity_fx_corr,
            "low_volatility": low_volatility,
            "high_volatility": high_volatility,
            "low_equity_correlation": LOW_EQUITY_CORRELATION,
            "high_equity_correlation": HIGH_EQUITY_CORRELATION,
            "interaction_contrast": mean,
            "paired_standard_error": se,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "z_statistic": z_statistic,
        }

        interaction_rows.append(row)

        print(
            f"Equity-FX rho={equity_fx_corr:+.2f}: "
            f"Interaction = ₹{mean:,.2f}"
        )
        print(
            f"  Paired SE = ₹{se:,.2f}"
        )
        print(
            f"  95% CI = ₹{lower:,.2f} to ₹{upper:,.2f}"
        )
        print(
            f"  Z statistic = {z_statistic:.3f}"
        )

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    scenario_file = OUTPUT_DIR / "scenario_results.csv"
    correlation_file = OUTPUT_DIR / "correlation_effects.csv"
    interaction_file = OUTPUT_DIR / "interaction_results.csv"

    write_csv(scenario_file, scenario_rows)
    write_csv(correlation_file, correlation_effect_rows)
    write_csv(interaction_file, interaction_rows)

    print("\n" + "=" * 76)
    print("EXPERIMENT COMPLETE")
    print("=" * 76)

    print(f"Scenarios evaluated: {len(scenario_rows)}")
    print(f"Scenario results: {scenario_file}")
    print(f"Correlation effects: {correlation_file}")
    print(f"Interaction results: {interaction_file}")


if __name__ == "__main__":
    run_quanto_experiment()

