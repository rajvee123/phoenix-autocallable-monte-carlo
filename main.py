
import numpy as np

from payoff_engine import calculate_phoenix_payoff
from risk_metrics import calculate_risk_metrics
from valuation import calculate_risk_neutral_value

from market_simulation import (
    generate_standard_normals,
    simulate_market_paths,
    validate_simulation,
)

from validation import validate_return_distribution


def main():

    # --------------------------------------------------
    # EXPERIMENT CONFIGURATION
    # --------------------------------------------------

    correlations = [0.10, 0.40, 0.70, 0.90]

    principal = 1_000_000

    risk_free_rate = 0.04
    dividend_yield = 0.01

    physical_drift = 0.08
    volatility = 0.20

    dt = 0.25

    # Store risk-neutral path-level present values.
    valuation_by_rho = {}

    # Generate independent standard normals once.
    # Reuse them across correlation scenarios.
    base_normals = generate_standard_normals()

    # --------------------------------------------------
    # CORRELATION SCENARIO LOOP
    # --------------------------------------------------

    for rho in correlations:

        print("\n" + "=" * 60)
        print(f"CORRELATION SCENARIO: {rho}")
        print("=" * 60)

        # ==============================================
        # 1. PHYSICAL-MEASURE SIMULATION
        # ==============================================

        paths = simulate_market_paths(
            rho=rho,
            measure="physical",
            standard_normals=base_normals,
        )

        print("\nPath array shape:", paths.shape)

        validate_simulation(paths, rho)

        print("\nPhysical-measure return validation:")

        validate_return_distribution(
            paths,
            mu=physical_drift,
            sigma=volatility,
            dt=dt,
        )

        # ==============================================
        # 2. PHOENIX PAYOFF CALCULATION
        # ==============================================

        results = calculate_phoenix_payoff(paths)

        print("\nPHOENIX PAYOFF RESULTS")
        print("-" * 32)

        print(
            "Autocall probability:",
            round(
                results["autocall_probability"] * 100,
                2,
            ),
            "%",
        )

        print(
            "Principal loss probability:",
            round(
                results["principal_loss_probability"] * 100,
                2,
            ),
            "%",
        )

        print(
            "Expected principal loss (conditional):",
            round(
                results["expected_principal_loss_given_loss"],
                2,
            ),
        )

        print(
            "Expected total coupons:",
            round(
                results["expected_total_coupons"],
                2,
            ),
        )

        print(
            "Expected redemption time:",
            round(
                results["expected_redemption_time"],
                3,
            ),
            "years",
        )

        print(
            "\nConditional coupon payment probabilities:"
        )

        for quarter, probability in enumerate(
            results["conditional_coupon_probability"],
            start=1,
        ):

            print(
                f"Q{quarter}: {probability:.4f}"
            )

        # ==============================================
        # 3. PHYSICAL-MEASURE RISK METRICS
        # ==============================================

        risk = calculate_risk_metrics(
            results,
            principal=principal,
            discount_rate=risk_free_rate,
        )

        print("\nRISK METRICS")
        print("-" * 32)

        print(
            "Mean principal loss:",
            round(risk["mean_principal_loss"], 2),
        )

        print(
            "Mean economic loss:",
            round(risk["mean_economic_loss"], 2),
        )

        print(
            "Mean present value:",
            round(risk["mean_present_value"], 2),
        )

        print(
            "Mean discounted coupon value:",
            round(
                risk["mean_discounted_coupon_value"],
                2,
            ),
        )

        for confidence_level in (95, 99):

            print(
                f"\n{confidence_level}% Confidence Level"
            )

            print(
                "Principal VaR:",
                round(
                    risk[f"principal_var_{confidence_level}"],
                    2,
                ),
            )

            print(
                "Principal Expected Shortfall:",
                round(
                    risk[f"principal_es_{confidence_level}"],
                    2,
                ),
            )

            print(
                "Economic VaR:",
                round(
                    risk[f"economic_var_{confidence_level}"],
                    2,
                ),
            )

            print(
                "Economic Expected Shortfall:",
                round(
                    risk[f"economic_es_{confidence_level}"],
                    2,
                ),
            )

        # ==============================================
        # 4. RISK-NEUTRAL SIMULATION
        # ==============================================

        risk_neutral_drift = (
            risk_free_rate - dividend_yield
        )

        risk_neutral_paths = simulate_market_paths(
            rho=rho,
            measure="risk_neutral",
            standard_normals=base_normals,
        )

        print(
            "\nRisk-neutral return distribution validation:"
        )

        validate_return_distribution(
            risk_neutral_paths,
            mu=risk_neutral_drift,
            sigma=volatility,
            dt=dt,
        )

        risk_neutral_results = calculate_phoenix_payoff(
            risk_neutral_paths
        )

        # ==============================================
        # 5. RISK-NEUTRAL VALUATION
        # ==============================================

        valuation = calculate_risk_neutral_value(
            risk_neutral_results,
            risk_free_rate=risk_free_rate,
            principal=principal,
        )

        print("\nRISK-NEUTRAL VALUATION")
        print("-" * 32)

        print(
            "Estimated model value:",
            round(valuation["estimated_value"], 2),
        )

        print(
            "Monte Carlo standard error:",
            round(valuation["standard_error"], 2),
        )

        print(
            "95% confidence interval:",
            tuple(
                round(value, 2)
                for value in valuation["confidence_interval_95"]
            ),
        )

        print(
            "Present value of expected coupons:",
            round(
                valuation["mean_discounted_coupons"],
                2,
            ),
        )

        print(
            "Present value of expected principal:",
            round(
                valuation["mean_discounted_principal"],
                2,
            ),
        )

        # Retain path-level values for paired comparisons.
        valuation_by_rho[rho] = (
            valuation["path_present_values"]
        )

    # ==================================================
    # 6. PAIRED MONTE CARLO VALUATION COMPARISON
    # ==================================================

    print("\n" + "=" * 60)
    print("PAIRED MONTE CARLO VALUATION COMPARISON")
    print("=" * 60)

    baseline_rho = 0.10

    baseline_values = valuation_by_rho[baseline_rho]

    for rho in correlations[1:]:

        scenario_values = valuation_by_rho[rho]

        # Both scenarios use the same underlying
        # independent standard normal random numbers.

        differences = (
            baseline_values - scenario_values
        )

        mean_difference = float(
            np.mean(differences)
        )

        standard_error = float(
            np.std(differences, ddof=1)
            / np.sqrt(len(differences))
        )

        lower = (
            mean_difference - 1.96 * standard_error
        )

        upper = (
            mean_difference + 1.96 * standard_error
        )

        print(
            f"\nCorrelation comparison: "
            f"{baseline_rho:.2f} vs {rho:.2f}"
        )

        print(
            "Mean paired valuation difference:",
            round(mean_difference, 2),
        )

        print(
            "Standard error:",
            round(standard_error, 2),
        )

        print(
            "95% confidence interval:",
            (
                round(lower, 2),
                round(upper, 2),
            ),
        )


if __name__ == "__main__":
    main()

