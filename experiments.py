
# experiments.py

import csv
import math
from pathlib import Path

import numpy as np

from config import (
    INITIAL_PRINCIPAL,
    N_STEPS,
    RISK_FREE_RATE,
    VOLATILITY,
    VOLATILITY_SCENARIOS,
    CORRELATION_SCENARIOS,
    COUPON_RATE,
    COUPON_BARRIER,
    AUTOCALL_BARRIER,
    MATURITY_BARRIER,
    N_PATHS,
    N_ASSETS,
    RANDOM_SEED,
)

from market_simulation import (
    generate_standard_normals,
    simulate_market_paths,
)

from payoff_engine import calculate_phoenix_payoff
from risk_metrics import calculate_risk_metrics
from valuation import calculate_risk_neutral_value


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

OUTPUT_DIR = Path(
    "results/volatility_correlation_experiment"
)

BASELINE_VOLATILITY = VOLATILITY
BASELINE_CORRELATION = 0.10

CONFIDENCE_LEVELS = (0.95, 0.99)
Z_95 = 1.96


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def to_float(value):
    """Convert NumPy scalar values into Python floats."""
    return float(value)


def write_csv(filepath, rows):
    """Write a list of dictionaries to a CSV file."""

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(filepath, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def calculate_paired_statistics(differences):
    """
    Calculate the mean, standard error and approximate
    95% confidence interval of paired observations.
    """

    differences = np.asarray(
        differences,
        dtype=float
    )

    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError(
            "At least two paired observations are required."
        )

    if not np.all(np.isfinite(differences)):
        raise ValueError(
            "Paired observations contain non-finite values."
        )

    mean_difference = np.mean(differences)

    standard_error = (
        np.std(differences, ddof=1)
        / np.sqrt(len(differences))
    )

    ci_lower = mean_difference - Z_95 * standard_error
    ci_upper = mean_difference + Z_95 * standard_error

    return {
        "mean": to_float(mean_difference),
        "standard_error": to_float(standard_error),
        "ci_lower": to_float(ci_lower),
        "ci_upper": to_float(ci_upper),
        "sample_size": len(differences),
    }


# --------------------------------------------------
# Run one volatility-correlation scenario
# --------------------------------------------------

def run_scenario(
    volatility,
    rho,
    standard_normals,
):
    """
    Run one scenario under physical and risk-neutral
    probability measures.
    """

    print("\n" + "=" * 65)
    print(
        f"VOLATILITY: {volatility:.0%} | "
        f"CORRELATION: {rho:.2f}"
    )
    print("=" * 65)

    # ----------------------------------------------
    # Physical measure
    # ----------------------------------------------

    physical_paths = simulate_market_paths(
        rho=rho,
        measure="physical",
        standard_normals=standard_normals,
        volatility=volatility,
    )

    physical_payoff = calculate_phoenix_payoff(
        physical_paths,
        principal=INITIAL_PRINCIPAL,
        coupon_rate=COUPON_RATE,
        coupon_barrier=COUPON_BARRIER,
        autocall_barrier=AUTOCALL_BARRIER,
        maturity_barrier=MATURITY_BARRIER,
        n_observations=N_STEPS,
    )

    physical_risk = calculate_risk_metrics(
        physical_payoff,
        principal=INITIAL_PRINCIPAL,
        discount_rate=RISK_FREE_RATE,
        confidence_levels=CONFIDENCE_LEVELS,
    )

    # ----------------------------------------------
    # Risk-neutral measure
    # ----------------------------------------------

    risk_neutral_paths = simulate_market_paths(
        rho=rho,
        measure="risk_neutral",
        standard_normals=standard_normals,
        volatility=volatility,
    )

    risk_neutral_payoff = calculate_phoenix_payoff(
        risk_neutral_paths,
        principal=INITIAL_PRINCIPAL,
        coupon_rate=COUPON_RATE,
        coupon_barrier=COUPON_BARRIER,
        autocall_barrier=AUTOCALL_BARRIER,
        maturity_barrier=MATURITY_BARRIER,
        n_observations=N_STEPS,
    )

    risk_neutral_valuation = calculate_risk_neutral_value(
        risk_neutral_payoff,
        risk_free_rate=RISK_FREE_RATE,
        principal=INITIAL_PRINCIPAL,
    )

    # ----------------------------------------------
    # Physical measure summary
    # ----------------------------------------------

    physical_summary = {
        "volatility": to_float(volatility),
        "correlation": to_float(rho),

        "autocall_probability": to_float(
            physical_payoff["autocall_probability"]
        ),

        "principal_loss_probability": to_float(
            physical_risk["principal_loss_probability"]
        ),

        "mean_principal_loss": to_float(
            physical_risk["mean_principal_loss"]
        ),

        "conditional_principal_loss": to_float(
            physical_payoff["expected_principal_loss_given_loss"]
        ),

        "expected_total_coupons": to_float(
            physical_payoff["expected_total_coupons"]
        ),

        "expected_redemption_time": to_float(
            physical_payoff["expected_redemption_time"]
        ),

        "mean_economic_loss": to_float(
            physical_risk["mean_economic_loss"]
        ),

        "mean_present_value": to_float(
            physical_risk["mean_present_value"]
        ),

        "mean_discounted_coupon_value": to_float(
            physical_risk["mean_discounted_coupon_value"]
        ),

        "principal_var_95": to_float(
            physical_risk["principal_var_95"]
        ),

        "principal_es_95": to_float(
            physical_risk["principal_es_95"]
        ),

        "economic_var_95": to_float(
            physical_risk["economic_var_95"]
        ),

        "economic_es_95": to_float(
            physical_risk["economic_es_95"]
        ),

        "principal_var_99": to_float(
            physical_risk["principal_var_99"]
        ),

        "principal_es_99": to_float(
            physical_risk["principal_es_99"]
        ),

        "economic_var_99": to_float(
            physical_risk["economic_var_99"]
        ),

        "economic_es_99": to_float(
            physical_risk["economic_es_99"]
        ),
    }

    # ----------------------------------------------
    # Risk-neutral valuation summary
    # ----------------------------------------------

    ci_lower, ci_upper = (
        risk_neutral_valuation["confidence_interval_95"]
    )

    valuation_summary = {
        "volatility": to_float(volatility),
        "correlation": to_float(rho),

        "estimated_value": to_float(
            risk_neutral_valuation["estimated_value"]
        ),

        "standard_error": to_float(
            risk_neutral_valuation["standard_error"]
        ),

        "confidence_interval_lower": to_float(ci_lower),
        "confidence_interval_upper": to_float(ci_upper),

        "mean_discounted_coupons": to_float(
            risk_neutral_valuation["mean_discounted_coupons"]
        ),

        "mean_discounted_principal": to_float(
            risk_neutral_valuation["mean_discounted_principal"]
        ),
    }

    print("\nPHYSICAL MEASURE")
    print(
        "Autocall probability:",
        f"{physical_summary['autocall_probability']:.2%}"
    )
    print(
        "Principal loss probability:",
        f"{physical_summary['principal_loss_probability']:.2%}"
    )
    print(
        "Expected coupons:",
        f"₹{physical_summary['expected_total_coupons']:,.2f}"
    )
    print(
        "Mean principal loss:",
        f"₹{physical_summary['mean_principal_loss']:,.2f}"
    )

    print("\nRISK-NEUTRAL VALUATION")
    print(
        "Estimated value:",
        f"₹{valuation_summary['estimated_value']:,.2f}"
    )
    print(
        "Standard error:",
        f"₹{valuation_summary['standard_error']:,.2f}"
    )
    print(
        "95% confidence interval:",
        f"₹{ci_lower:,.2f} - ₹{ci_upper:,.2f}"
    )

    return (
        physical_summary,
        valuation_summary,
        risk_neutral_valuation["path_present_values"],
    )


# --------------------------------------------------
# Paired valuation comparisons
# --------------------------------------------------

def calculate_paired_comparisons(
    valuation_by_scenario,
):
    """
    Compare every scenario against the baseline using
    common random numbers.

    Difference = baseline value - scenario value.
    """

    baseline_key = (
        BASELINE_VOLATILITY,
        BASELINE_CORRELATION,
    )

    if baseline_key not in valuation_by_scenario:
        raise ValueError(
            "Baseline scenario is missing."
        )

    baseline_values = np.asarray(
        valuation_by_scenario[baseline_key],
        dtype=float
    )

    comparisons = []

    for (volatility, rho), scenario_values in (
        valuation_by_scenario.items()
    ):

        scenario_values = np.asarray(
            scenario_values,
            dtype=float
        )

        if scenario_values.shape != baseline_values.shape:
            raise ValueError(
                "Scenario and baseline arrays must have "
                "identical shapes."
            )

        differences = baseline_values - scenario_values

        statistics = calculate_paired_statistics(
            differences
        )

        comparisons.append({
            "baseline_volatility": BASELINE_VOLATILITY,
            "baseline_correlation": BASELINE_CORRELATION,

            "scenario_volatility": to_float(volatility),
            "scenario_correlation": to_float(rho),

            "mean_paired_value_difference": statistics["mean"],

            "paired_standard_error": statistics["standard_error"],

            "confidence_interval_lower": statistics["ci_lower"],
            "confidence_interval_upper": statistics["ci_upper"],
        })

    return comparisons


# --------------------------------------------------
# Correlation effect and interaction analysis
# --------------------------------------------------

def calculate_correlation_interaction(
    valuation_by_scenario,
):
    """
    Estimate the effect of increasing correlation from
    the minimum to maximum tested level at each volatility.

    Test whether this correlation effect changes between
    the minimum and maximum volatility scenarios.

    All comparisons are pathwise and use common random numbers.
    """

    low_rho = min(CORRELATION_SCENARIOS)
    high_rho = max(CORRELATION_SCENARIOS)

    low_vol = min(VOLATILITY_SCENARIOS)
    high_vol = max(VOLATILITY_SCENARIOS)

    if low_rho == high_rho:
        raise ValueError(
            "At least two correlation scenarios are required."
        )

    if low_vol == high_vol:
        raise ValueError(
            "At least two volatility scenarios are required."
        )

    # --------------------------------------------------
    # Validate and calculate correlation effects
    # --------------------------------------------------

    correlation_effects = []
    effect_by_volatility = {}

    for volatility in VOLATILITY_SCENARIOS:

        low_key = (volatility, low_rho)
        high_key = (volatility, high_rho)

        if (
            low_key not in valuation_by_scenario
            or high_key not in valuation_by_scenario
        ):
            raise ValueError(
                f"Missing scenario for volatility {volatility}."
            )

        low_values = np.asarray(
            valuation_by_scenario[low_key],
            dtype=float
        )

        high_values = np.asarray(
            valuation_by_scenario[high_key],
            dtype=float
        )

        if (
            low_values.ndim != 1
            or high_values.ndim != 1
            or low_values.shape != high_values.shape
        ):
            raise ValueError(
                "Paired valuation arrays must be one-dimensional "
                "and have identical shapes."
            )

        if len(low_values) < 2:
            raise ValueError(
                "At least two paths are required."
            )

        if not (
            np.all(np.isfinite(low_values))
            and np.all(np.isfinite(high_values))
        ):
            raise ValueError(
                "Valuation arrays contain non-finite values."
            )

        # Positive effect means higher correlation
        # increases the risk-neutral value.
        pathwise_effect = high_values - low_values

        effect_by_volatility[volatility] = pathwise_effect

        statistics = calculate_paired_statistics(
            pathwise_effect
        )

        correlation_effects.append({
            "volatility": to_float(volatility),

            "low_correlation": to_float(low_rho),
            "high_correlation": to_float(high_rho),

            "mean_correlation_effect": statistics["mean"],

            "paired_standard_error": statistics["standard_error"],

            "confidence_interval_lower": statistics["ci_lower"],
            "confidence_interval_upper": statistics["ci_upper"],

            "number_of_paths": statistics["sample_size"],
        })

    # --------------------------------------------------
    # Primary difference-in-differences interaction test
    # --------------------------------------------------

    low_vol_effect = effect_by_volatility[low_vol]
    high_vol_effect = effect_by_volatility[high_vol]

    if low_vol_effect.shape != high_vol_effect.shape:
        raise ValueError(
            "Volatility-specific paired effects must have "
            "identical shapes."
        )

    # Pathwise interaction:
    #
    # [V(high_vol, high_rho) - V(high_vol, low_rho)]
    # -
    # [V(low_vol, high_rho) - V(low_vol, low_rho)]

    interaction_values = (
        high_vol_effect - low_vol_effect
    )

    statistics = calculate_paired_statistics(
        interaction_values
    )

    interaction_mean = statistics["mean"]
    interaction_se = statistics["standard_error"]

    if interaction_se > 0:
        z_statistic = interaction_mean / interaction_se

        # Two-sided asymptotic normal p-value.
        p_value = math.erfc(
            abs(z_statistic) / math.sqrt(2)
        )
    else:
        z_statistic = float("nan")
        p_value = float("nan")

    interaction_summary = [{
        "low_volatility": to_float(low_vol),
        "high_volatility": to_float(high_vol),

        "low_correlation": to_float(low_rho),
        "high_correlation": to_float(high_rho),

        "interaction_contrast": interaction_mean,

        "standard_error": interaction_se,

        "confidence_interval_lower": statistics["ci_lower"],
        "confidence_interval_upper": statistics["ci_upper"],

        "z_statistic": to_float(z_statistic),
        "two_sided_p_value": to_float(p_value),

        "number_of_paths": statistics["sample_size"],
    }]

    return correlation_effects, interaction_summary


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def run_experiment():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nPHOENIX NOTE")
    print("VOLATILITY-CORRELATION SENSITIVITY ANALYSIS")

    print("\nExperiment configuration:")
    print("Monte Carlo paths:", N_PATHS)
    print("Assets:", N_ASSETS)
    print("Observation periods:", N_STEPS)
    print("Volatility scenarios:", VOLATILITY_SCENARIOS)
    print("Correlation scenarios:", CORRELATION_SCENARIOS)

    # Generate independent standard normals once.
    # All 12 scenarios reuse the same draws.
    standard_normals = generate_standard_normals(
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        n_assets=N_ASSETS,
        seed=RANDOM_SEED,
    )

    physical_results = []
    valuation_results = []

    valuation_by_scenario = {}

    total_scenarios = (
        len(VOLATILITY_SCENARIOS)
        * len(CORRELATION_SCENARIOS)
    )

    scenario_number = 0

    for volatility in VOLATILITY_SCENARIOS:

        for rho in CORRELATION_SCENARIOS:

            scenario_number += 1

            print(
                f"\nScenario {scenario_number}/{total_scenarios}"
            )

            (
                physical_summary,
                valuation_summary,
                path_present_values,
            ) = run_scenario(
                volatility=volatility,
                rho=rho,
                standard_normals=standard_normals,
            )

            physical_results.append(
                physical_summary
            )

            valuation_results.append(
                valuation_summary
            )

            valuation_by_scenario[
                (volatility, rho)
            ] = np.asarray(
                path_present_values,
                dtype=float
            )

    # ----------------------------------------------
    # Save scenario summaries
    # ----------------------------------------------

    physical_file = (
        OUTPUT_DIR / "physical_results.csv"
    )

    valuation_file = (
        OUTPUT_DIR / "risk_neutral_valuation.csv"
    )

    write_csv(
        physical_file,
        physical_results
    )

    write_csv(
        valuation_file,
        valuation_results
    )

    # ----------------------------------------------
    # Paired comparisons
    # ----------------------------------------------

    paired_comparisons = calculate_paired_comparisons(
        valuation_by_scenario
    )

    paired_file = (
        OUTPUT_DIR / "paired_valuation_comparisons.csv"
    )

    write_csv(
        paired_file,
        paired_comparisons
    )

    # ----------------------------------------------
    # Correlation effects and interaction test
    # ----------------------------------------------

    (
        correlation_effects,
        interaction_summary,
    ) = calculate_correlation_interaction(
        valuation_by_scenario
    )

    correlation_effect_file = (
        OUTPUT_DIR / "correlation_effects.csv"
    )

    interaction_file = (
        OUTPUT_DIR / "volatility_correlation_interaction.csv"
    )

    write_csv(
        correlation_effect_file,
        correlation_effects
    )

    write_csv(
        interaction_file,
        interaction_summary
    )

    # ----------------------------------------------
    # Final report
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nFILES GENERATED")

    print(physical_file)
    print(valuation_file)
    print(paired_file)
    print(correlation_effect_file)
    print(interaction_file)

    # ----------------------------------------------
    # Paired valuation comparisons
    # ----------------------------------------------

    print("\nPAIRED VALUATION COMPARISONS")

    for result in paired_comparisons:

        print(
            f"\nVolatility: "
            f"{result['scenario_volatility']:.0%}, "
            f"Correlation: "
            f"{result['scenario_correlation']:.2f}"
        )

        print(
            "Mean paired difference:",
            f"₹{result['mean_paired_value_difference']:,.2f}"
        )

        print(
            "95% CI:",
            f"[₹{result['confidence_interval_lower']:,.2f}, "
            f"₹{result['confidence_interval_upper']:,.2f}]"
        )

    # ----------------------------------------------
    # Correlation effects by volatility
    # ----------------------------------------------

    print("\nCORRELATION EFFECT BY VOLATILITY")

    for result in correlation_effects:

        print(
            f"\nVolatility: {result['volatility']:.0%}"
        )

        print(
            "Mean effect of increasing correlation:",
            f"₹{result['mean_correlation_effect']:,.2f}"
        )

        print(
            "Paired standard error:",
            f"₹{result['paired_standard_error']:,.2f}"
        )

        print(
            "95% CI:",
            f"[₹{result['confidence_interval_lower']:,.2f}, "
            f"₹{result['confidence_interval_upper']:,.2f}]"
        )

    # ----------------------------------------------
    # Primary interaction test
    # ----------------------------------------------

    print("\nVOLATILITY-CORRELATION INTERACTION TEST")

    result = interaction_summary[0]

    print(
        "Interaction contrast:",
        f"₹{result['interaction_contrast']:,.2f}"
    )

    print(
        "Standard error:",
        f"₹{result['standard_error']:,.2f}"
    )

    print(
        "95% CI:",
        f"[₹{result['confidence_interval_lower']:,.2f}, "
        f"₹{result['confidence_interval_upper']:,.2f}]"
    )

    print(
        "Z statistic:",
        f"{result['z_statistic']:.4f}"
    )

    print(
        "Two-sided p-value:",
        f"{result['two_sided_p_value']:.8g}"
    )

    print(
        "Number of paired paths:",
        result["number_of_paths"]
    )

    if (
        result["confidence_interval_lower"] > 0
        or result["confidence_interval_upper"] < 0
    ):
        print(
            "\nInterpretation: The 95% confidence interval "
            "excludes zero."
        )
    else:
        print(
            "\nInterpretation: The 95% confidence interval "
            "includes zero."
        )


if __name__ == "__main__":
    run_experiment()

