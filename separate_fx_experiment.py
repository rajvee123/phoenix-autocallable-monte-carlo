
# separate_fx_experiment.py

"""
Separate USD and EUR equity-FX correlation sensitivity analysis.

Research objective:
Test whether the volatility-equity-correlation interaction
remains robust when USD and EUR equity-FX correlations differ.

Scenario design:
    Volatility:             15%, 20%, 25%
    Equity-equity rho:      0.10, 0.40, 0.70, 0.90
    USD equity-FX rho:     -0.30, 0.00, +0.30
    EUR equity-FX rho:     -0.30, 0.00, +0.30
    Monte Carlo paths:      200,000

Total scenarios: 108

Uses common random numbers across all scenarios.

Outputs:
    results/separate_fx_sensitivity/scenario_results.csv
    results/separate_fx_sensitivity/correlation_effects.csv
    results/separate_fx_sensitivity/interaction_results.csv
"""

import csv
from pathlib import Path
from itertools import product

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
# CONFIGURATION
# ---------------------------------------------------------

N_PATHS = 200_000

OUTPUT_DIR = (
    Path("results") / "separate_fx_sensitivity"
)

Z_95 = 1.96

LOW_EQUITY_CORRELATION = min(CORRELATION_SCENARIOS)
HIGH_EQUITY_CORRELATION = max(CORRELATION_SCENARIOS)

LOW_VOLATILITY = min(VOLATILITY_SCENARIOS)
HIGH_VOLATILITY = max(VOLATILITY_SCENARIOS)


# ---------------------------------------------------------
# STATISTICAL HELPERS
# ---------------------------------------------------------

def calculate_mean_se_ci(values):
    """Calculate mean, standard error and normal 95% CI."""

    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Expected a 1D array with at least 2 observations.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite values detected.")

    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))

    lower = mean - Z_95 * se
    upper = mean + Z_95 * se

    return mean, se, lower, upper


def write_csv(file_path, rows):
    """Write dictionaries to CSV."""

    if not rows:
        raise ValueError(f"No data to write: {file_path}")

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def run_experiment():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("SEPARATE USD AND EUR QUANTO SENSITIVITY")
    print("=" * 76)

    print(f"Monte Carlo paths: {N_PATHS:,}")
    print(f"Volatility scenarios: {VOLATILITY_SCENARIOS}")
    print(f"Equity correlations: {CORRELATION_SCENARIOS}")
    print(f"USD equity-FX correlations: {QUANTO_CORRELATION_SCENARIOS}")
    print(f"EUR equity-FX correlations: {QUANTO_CORRELATION_SCENARIOS}")

    usd_eur_combinations = list(
        product(
            QUANTO_CORRELATION_SCENARIOS,
            QUANTO_CORRELATION_SCENARIOS,
        )
    )

    total_scenarios = (
        len(VOLATILITY_SCENARIOS)
        * len(CORRELATION_SCENARIOS)
        * len(usd_eur_combinations)
    )

    print(f"Total scenarios: {total_scenarios}")
    print("Common random numbers: Enabled")

    # One shared set of independent standard-normal draws.
    standard_normals = generate_standard_normals(
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        n_assets=N_ASSETS,
        seed=RANDOM_SEED,
    )

    scenario_rows = []
    pathwise_values = {}

    scenario_number = 0

    # -----------------------------------------------------
    # SCENARIO LOOP
    # -----------------------------------------------------

    for volatility in VOLATILITY_SCENARIOS:

        for usd_corr, eur_corr in usd_eur_combinations:

            for equity_corr in CORRELATION_SCENARIOS:

                scenario_number += 1

                print(
                    f"\nScenario {scenario_number}/{total_scenarios}: "
                    f"Vol={volatility:.0%}, "
                    f"Equity rho={equity_corr:.2f}, "
                    f"USD-FX rho={usd_corr:+.2f}, "
                    f"EUR-FX rho={eur_corr:+.2f}"
                )

                # S&P 500 receives USD equity-FX correlation.
                # EURO STOXX 50 receives EUR equity-FX correlation.
                paths = simulate_market_paths(
                    rho=equity_corr,
                    measure="risk_neutral",
                    standard_normals=standard_normals,
                    volatility=volatility,
                    use_quanto=True,
                    equity_fx_correlations=(
                        usd_corr,
                        eur_corr,
                    ),
                )

                payoff_results = calculate_phoenix_payoff(paths)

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
                        f"Unexpected PV array shape: {path_pvs.shape}"
                    )

                key = (
                    float(volatility),
                    float(usd_corr),
                    float(eur_corr),
                    float(equity_corr),
                )

                pathwise_values[key] = path_pvs

                ci_lower, ci_upper = (
                    valuation["confidence_interval_95"]
                )

                row = {
                    "volatility": volatility,
                    "equity_correlation": equity_corr,
                    "usd_equity_fx_correlation": usd_corr,
                    "eur_equity_fx_correlation": eur_corr,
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
                    f"  Value: ₹{valuation['estimated_value']:,.2f}"
                )
                print(
                    f"  SE: ₹{valuation['standard_error']:,.2f}"
                )

    # -----------------------------------------------------
    # CORRELATION EFFECTS
    # -----------------------------------------------------

    print("\n" + "=" * 76)
    print("EQUITY CORRELATION EFFECTS")
    print("=" * 76)

    correlation_effect_rows = []

    for volatility in VOLATILITY_SCENARIOS:

        for usd_corr, eur_corr in usd_eur_combinations:

            low_key = (
                float(volatility),
                float(usd_corr),
                float(eur_corr),
                float(LOW_EQUITY_CORRELATION),
            )

            high_key = (
                float(volatility),
                float(usd_corr),
                float(eur_corr),
                float(HIGH_EQUITY_CORRELATION),
            )

            # Pathwise paired valuation effect.
            paired_effect = (
                pathwise_values[high_key]
                - pathwise_values[low_key]
            )

            mean, se, lower, upper = calculate_mean_se_ci(
                paired_effect
            )

            row = {
                "volatility": volatility,
                "usd_equity_fx_correlation": usd_corr,
                "eur_equity_fx_correlation": eur_corr,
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
                f"USD rho={usd_corr:+.2f}, "
                f"EUR rho={eur_corr:+.2f}: "
                f"₹{mean:,.2f} "
                f"(CI: ₹{lower:,.2f} to ₹{upper:,.2f})"
            )

    # -----------------------------------------------------
    # VOLATILITY-CORRELATION INTERACTION
    # -----------------------------------------------------

    print("\n" + "=" * 76)
    print("VOLATILITY-CORRELATION INTERACTION")
    print("=" * 76)

    interaction_rows = []

    for usd_corr, eur_corr in usd_eur_combinations:

        ll = pathwise_values[
            (
                float(LOW_VOLATILITY),
                float(usd_corr),
                float(eur_corr),
                float(LOW_EQUITY_CORRELATION),
            )
        ]

        lh = pathwise_values[
            (
                float(LOW_VOLATILITY),
                float(usd_corr),
                float(eur_corr),
                float(HIGH_EQUITY_CORRELATION),
            )
        ]

        hl = pathwise_values[
            (
                float(HIGH_VOLATILITY),
                float(usd_corr),
                float(eur_corr),
                float(LOW_EQUITY_CORRELATION),
            )
        ]

        hh = pathwise_values[
            (
                float(HIGH_VOLATILITY),
                float(usd_corr),
                float(eur_corr),
                float(HIGH_EQUITY_CORRELATION),
            )
        ]

        # Difference-in-differences, calculated pathwise.
        interaction_values = hh - hl - lh + ll

        mean, se, lower, upper = calculate_mean_se_ci(
            interaction_values
        )

        z_statistic = mean / se if se > 0 else np.nan

        row = {
            "usd_equity_fx_correlation": usd_corr,
            "eur_equity_fx_correlation": eur_corr,
            "low_volatility": LOW_VOLATILITY,
            "high_volatility": HIGH_VOLATILITY,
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
            f"USD rho={usd_corr:+.2f}, "
            f"EUR rho={eur_corr:+.2f}"
        )
        print(f"  Interaction: ₹{mean:,.2f}")
        print(f"  Paired SE: ₹{se:,.2f}")
        print(f"  95% CI: ₹{lower:,.2f} to ₹{upper:,.2f}")
        print(f"  Z statistic: {z_statistic:.3f}")

    # -----------------------------------------------------
    # SAVE OUTPUTS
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
    print(f"Correlation effect rows: {len(correlation_effect_rows)}")
    print(f"Interaction rows: {len(interaction_rows)}")

    print(f"\nSaved: {scenario_file}")
    print(f"Saved: {correlation_file}")
    print(f"Saved: {interaction_file}")


if __name__ == "__main__":
    run_experiment()

