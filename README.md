# Volatility-Driven Sign Reversal in Worst-of Phoenix Autocallable Notes

A Monte Carlo simulation framework for investigating the relationship between volatility, cross-asset correlation, coupon cash flows, and risk-neutral valuation in worst-of Phoenix autocallable structured products.

## Research Overview

This project studies a hypothetical INR-settled, three-asset worst-of Phoenix autocallable note linked to:

- NIFTY 50
- S&P 500
- EURO STOXX 50

The central research question is:

**Can the impact of cross-asset correlation on the valuation of a worst-of Phoenix autocallable note reverse across different volatility regimes?**

The framework investigates this question using correlated geometric Brownian motion, Monte Carlo simulation, cash-flow decomposition, paired scenario comparisons, and a reduced-form quanto adjustment.

## Product Specification

The simulated Phoenix note has the following contractual characteristics:

| Parameter | Specification |
|---|---|
| Initial principal | INR 1,000,000 |
| Underlyings | NIFTY 50, S&P 500, EURO STOXX 50 |
| Maturity | 2 years |
| Observation frequency | Quarterly |
| Total observations | 8 |
| Quarterly coupon | 2.5% |
| Coupon barrier | 70% |
| Coupon memory | Enabled |
| Autocall barrier | 100% |
| Autocall eligibility | Q2–Q7 |
| Maturity barrier | 60% |
| Maturity barrier type | European |

### Payoff Mechanics

**1. Worst-of performance**

The payoff depends on the weakest-performing underlying:

\[
W_t=\min_i\left(\frac{S_{i,t}}{S_{i,0}}\right)
\]

**2. Coupon payments**

A quarterly coupon is earned when the worst-performing underlying is at or above the 70% coupon barrier.

Coupon memory accumulates missed coupons and pays them when the coupon condition is subsequently satisfied.

**3. Autocall mechanism**

From the second through the seventh quarterly observation, the note is automatically redeemed when the worst-of performance reaches or exceeds 100%.

The coupon due at the autocall observation is assessed before principal redemption.

**4. Maturity redemption**

If the note has not been autocalled, the final European maturity barrier is evaluated at Q8.

- If the final worst-of performance is at least 60%, the investor receives full principal.
- If it is below 60%, principal redemption is proportional to the final worst-of performance.

The final coupon assessment takes place before maturity redemption.

## Mathematical Framework

### Correlated Geometric Brownian Motion

Underlying asset prices are simulated using correlated geometric Brownian motion:

\[
S_{i,t+\Delta t}
=
S_{i,t}
\exp\left[
\left(\mu_i-\frac{\sigma_i^2}{2}\right)\Delta t
+\sigma_i\sqrt{\Delta t}\epsilon_{i,t}
\right]
\]

Correlated standard normal shocks are generated using Cholesky decomposition:

\[
R=LL^T
\]

\[
\epsilon_t=LZ_t
\]

where \(R\) is the asset correlation matrix and \(Z_t\) is a vector of independent standard normal random variables.

### Experimental Parameters

The primary sensitivity analysis examines:

**Volatility regimes**

- 15%
- 20%
- 25%

**Cross-asset correlation scenarios**

- 0.10
- 0.40
- 0.70
- 0.90

Individual asset volatility is held constant within each scenario to isolate the effect of cross-asset correlation.

### Physical and Risk-Neutral Measures

The framework separates two analytical objectives:

- **Physical measure (P):** Analyses autocall probability, principal-loss probability, expected coupons, and loss distributions.
- **Risk-neutral measure (Q):** Estimates model-implied present value using discounted contractual cash flows.

Risk-neutral valuation is calculated as:

\[
V_0=
\mathbb{E}^{Q}
\left[
\sum_{j=1}^{8}
e^{-rt_j}(C_j+P_j)
\right]
\]

where \(C_j\) and \(P_j\) denote coupon and principal cash flows at observation \(j\).

### Risk Metrics

The implementation includes:

- Value at Risk (VaR)
- Expected Shortfall (ES)
- Principal-loss probability
- Mean principal loss
- Mean economic loss
- Discounted coupon value
- Discounted principal redemption value
- Monte Carlo standard error
- 95% confidence intervals

### Monte Carlo Variance Reduction

Common random numbers are used across comparable scenarios.

Paired pathwise valuation differences are calculated before estimating standard errors, improving the precision of scenario comparisons.

A volatility–correlation interaction analysis evaluates whether the correlation effect changes across volatility regimes.

## Quanto Extension

The framework includes a reduced-form quanto adjustment for the foreign equity underlyings.

The S&P 500 and EURO STOXX 50 are treated as quanto-fixed in INR. Their percentage returns determine the structured-product payoff, without explicitly converting each payoff using simulated FX spot rates.

The foreign equity risk-neutral drift incorporates an equity–FX covariance adjustment:

\[
\mu_i^{Q,\mathrm{INR}}
=
r_{f,i}-q_i-\rho_{S_i,FX_i}\sigma_i\sigma_{FX_i}
\]

Illustrative model assumptions:

| Parameter | S&P 500 | EURO STOXX 50 |
|---|---:|---:|
| Foreign risk-free rate | 4.00% | 2.50% |
| Dividend yield | 1.00% | 2.75% |
| FX volatility | 8.00% | 8.00% |

Equity–FX correlation scenarios:

\[
\rho_{S_i,FX_i}\in\{-0.30,0.00,+0.30\}
\]

The independent FX sensitivity experiment varies USD/INR and EUR/INR equity–FX correlations separately.

**Model limitation:** This is a reduced-form quanto adjustment, not a fully calibrated multi-factor model. The FX parameters are illustrative assumptions rather than empirically calibrated market estimates.

## Repository Structure

```text
phoenix-autocallable-monte-carlo/
│
├── config.py
├── market_simulation.py
├── payoff_engine.py
├── risk_metrics.py
├── valuation.py
├── validation.py
│
├── experiments.py
├── main.py
├── convergence.py
├── quanto_experiment.py
├── separate_fx_experiment.py
│
├── tests/
│   ├── test_payoff_engine.py
│   ├── test_risk_metrics.py
│   └── test_valuation.py
│
├── results/
│   ├── monte_carlo_convergence/
│   ├── quanto_sensitivity/
│   ├── separate_fx_sensitivity/
│   └── volatility_correlation_experiment/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/rajvee123/phoenix-autocallable-monte-carlo.git
cd phoenix-autocallable-monte-carlo
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### Run the primary experiment

```bash
python main.py
```

### Run Monte Carlo convergence analysis

```bash
python convergence.py
```

### Run the equal-correlation quanto experiment

```bash
python quanto_experiment.py
```

### Run independent USD/INR and EUR/INR sensitivity analysis

```bash
python separate_fx_experiment.py
```

The experiments generate CSV outputs under the `results/` directory.

### Run unit tests

```bash
python -m pytest -v
```

## Research Outputs

The repository includes CSV outputs from the following experiments:

| Experiment | Output |
|---|---|
| Primary volatility–correlation analysis | Scenario valuations and risk metrics |
| Paired valuation comparisons | Pathwise scenario differences |
| Correlation effects | Valuation sensitivity across correlation levels |
| Interaction analysis | Volatility–correlation interaction estimates |
| Monte Carlo convergence | Estimates at different path counts |
| Quanto sensitivity | Valuation under alternative equity–FX correlations |
| Separate FX sensitivity | Independent USD and EUR correlation combinations |

The results support analysis of the competing contributions of coupon present value and principal redemption present value to overall structured-product valuation.

## Limitations

The model is a controlled computational research framework and has several limitations:

1. The underlying asset dynamics are represented using geometric Brownian motion.
2. Market parameters are hypothetical modelling assumptions and are not a complete calibration to traded market data.
3. The baseline model assumes simplified risk-neutral drift and dependence specifications.
4. The quanto extension uses deterministic drift adjustments rather than explicit FX path simulation.
5. Issuer credit risk, counterparty risk, liquidity risk, transaction costs, and market disruption events are excluded.
6. Monte Carlo confidence intervals quantify simulation sampling uncertainty conditional on the model assumptions; they do not represent empirical market uncertainty.

## Reproducibility

The experiments use shared random-number draws across comparable scenarios to facilitate paired comparisons and reduce Monte Carlo sampling noise.

The repository includes experiment output CSVs so that the reported numerical results can be inspected independently of rerunning the simulations.

## Disclaimer

This repository is intended for academic research and educational purposes. The simulated structured product is hypothetical. Model outputs are not market quotations, investment recommendations, or representations of actual FinIQ product pricing.

## Author

**Rajvee Shah**  
Department of Computer Engineering  
COEP Technological University, Pune, India

**Shloka Shinde**  
Department of Computer Engineering  
COEP Technological University, Pune, India

---

*Research focus: Quantitative Finance | Monte Carlo Methods | Structured Products | Derivative Valuation | Quanto Modelling | Financial Risk Analysis*
