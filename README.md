# Volatility-Driven Sign Reversal in Worst-of Phoenix Autocallable Notes

**A Monte Carlo simulation framework for investigating the relationship between volatility, cross-asset correlation, coupon cash flows, and risk-neutral valuation in worst-of Phoenix autocallable structured products.**

---

## 1. Research Overview

This project investigates how cross-asset correlation affects the valuation of a hypothetical INR-settled, three-asset worst-of Phoenix autocallable note linked to:

- NIFTY 50
- S&P 500
- EURO STOXX 50

The central research question is:

> **Can the impact of cross-asset correlation on the valuation of a worst-of Phoenix autocallable note reverse across different volatility regimes?**

The study uses correlated Geometric Brownian Motion (GBM), Monte Carlo simulation, cash-flow decomposition, paired scenario comparisons, and a reduced-form quanto adjustment.

The primary objective is to understand how changes in volatility and cross-asset correlation influence the competing contributions of coupon payments and principal redemption to the overall value of the structured product.

## 2. Product Specification

The simulated Phoenix note has the following contractual characteristics:

| Parameter | Specification |
|---|---|
| Initial principal | INR 1,000,000 |
| Underlyings | NIFTY 50, S&P 500, EURO STOXX 50 |
| Maturity | 2 years |
| Observation frequency | Quarterly |
| Total observations | 8 |
| Quarterly coupon | 2.5% of principal |
| Coupon barrier | 70% |
| Coupon memory | Enabled |
| Autocall barrier | 100% |
| Autocall eligibility | Q2–Q7 |
| Maturity barrier | 60% |
| Maturity barrier type | European |

### 2.1 Payoff Mechanics

**Worst-of performance**

The note's performance is determined by its weakest-performing underlying.

For observation date `t`, the worst-of performance is:

```text
W(t) = min(S1(t)/S1(0), S2(t)/S2(0), S3(t)/S3(0))
```

Here, `Si(t)` represents the value of underlying asset `i` at time `t`, and `Si(0)` is its initial value.

**Coupon payments**

- A quarterly coupon is earned when the worst-of performance is at least 70%.
- Each eligible observation generates a coupon equal to 2.5% of the initial principal.
- Coupon memory accumulates unpaid coupons from previous observations.
- When the coupon condition is satisfied, the current coupon and all accumulated memory coupons are paid.
- If the coupon condition is not satisfied, the current coupon is added to the memory balance.

**Autocall mechanism**

- Autocall eligibility begins at the second quarterly observation (Q2).
- The note is automatically redeemed if the worst-of performance is at least 100% at an eligible observation.
- The coupon assessment takes place before autocall redemption.
- Upon autocall, the investor receives the initial principal, and the note terminates.

**Maturity redemption**

If the note has not been autocalled, the maturity barrier is evaluated at Q8.

- If the final worst-of performance is at least 60%, the investor receives the full principal.
- If it is below 60%, principal redemption is proportional to the final worst-of performance.

The final coupon assessment takes place before maturity redemption.

The maturity barrier is European: it is evaluated only at the final observation date.

## 3. Mathematical Framework

### 3.1 Correlated Geometric Brownian Motion

Underlying asset prices are simulated using correlated Geometric Brownian Motion.

For asset `i`, the discretized price process is:

```text
S_i(t + dt) = S_i(t) * exp(
    (mu_i - 0.5 * sigma_i^2) * dt
    + sigma_i * sqrt(dt) * epsilon_i(t)
)
```

Where:

- `S_i(t)` is the asset price at time `t`.
- `mu_i` is the assumed drift.
- `sigma_i` is the annualized volatility.
- `dt` is the simulation time step.
- `epsilon_i(t)` is a correlated standard normal shock.

Correlated shocks are generated using Cholesky decomposition:

```text
R = L * L^T

epsilon(t) = L * Z(t)
```

Here:

- `R` is the asset correlation matrix.
- `L` is its lower-triangular Cholesky factor.
- `Z(t)` is a vector of independent standard normal random variables.

### 3.2 Experimental Parameters

The primary sensitivity analysis considers three volatility regimes and four cross-asset correlation scenarios.

**Volatility scenarios**

| Scenario | Annualized volatility |
|---|---:|
| Low | 15% |
| Baseline | 20% |
| High | 25% |

**Cross-asset correlation scenarios**

| Scenario | Pairwise correlation |
|---|---:|
| Low correlation | 0.10 |
| Moderate correlation | 0.40 |
| High correlation | 0.70 |
| Very high correlation | 0.90 |

The same volatility is applied to all three underlying assets within each scenario. This controlled setup isolates the effect of cross-asset correlation across different volatility regimes.

The resulting primary experiment consists of 12 volatility-correlation combinations.

## 4. Physical and Risk-Neutral Measures

The framework separates physical-measure risk analysis from risk-neutral valuation.

### 4.1 Physical Measure (P)

The physical measure is used to investigate the simulated distribution of investor outcomes.

The analysis includes:

- Autocall probability.
- Principal-loss probability.
- Mean principal loss.
- Expected coupon payments.
- Expected redemption time.
- Value at Risk (VaR).
- Expected Shortfall (ES).
- Mean economic loss.

These metrics characterize the simulated risk and cash-flow behaviour under the assumed physical drift parameters.

### 4.2 Risk-Neutral Measure (Q)

The risk-neutral measure is used to estimate the model-implied present value of contractual cash flows.

The estimated value is:

```text
V0 = (1/M) * sum[m=1 to M] {
         sum[j=1 to 8] exp(-r * t_j) * (C[m,j] + P[m,j])
     }
```

Where:

- `V0` is the estimated present value.
- `M` is the number of Monte Carlo paths.
- `r` is the continuously compounded risk-free discount rate.
- `t_j` is the time of observation `j`.
- `C[m,j]` is the coupon cash flow on path `m` at observation `j`.
- `P[m,j]` is the principal redemption cash flow on path `m` at observation `j`.

The valuation framework also decomposes the total present value into:

- Discounted coupon value.
- Discounted principal redemption value.

This decomposition helps identify the mechanisms behind changes in overall valuation.

## 5. Risk Analysis and Statistical Reliability

### 5.1 Risk Metrics

The implementation includes the following measures:

| Metric | Purpose |
|---|---|
| Value at Risk (VaR) | Quantifies a specified quantile of the loss distribution |
| Expected Shortfall (ES) | Measures average loss in the tail beyond the VaR threshold |
| Principal-loss probability | Probability of receiving less than the initial principal |
| Mean principal loss | Average loss in principal redemption |
| Mean economic loss | Average loss based on discounted total cash flows |
| Discounted coupon value | Present value of coupon cash flows |
| Discounted principal value | Present value of principal redemption |
| Monte Carlo standard error | Measures simulation sampling uncertainty |
| 95% confidence interval | Quantifies uncertainty around the Monte Carlo estimate |

### 5.2 Monte Carlo Variance Reduction

Common random numbers are used across comparable simulation scenarios.

Instead of comparing independently simulated valuation estimates, the framework calculates pathwise differences using shared random-number draws.

For two scenarios, the paired valuation difference is:

```text
D_m = PV_A(m) - PV_B(m)
```

The estimated difference is:

```text
Mean difference = (1/M) * sum[m=1 to M] D_m
```

The standard error is estimated from the sample standard deviation of the paired differences:

```text
SE = SD(D_m) / sqrt(M)
```

This paired comparison reduces simulation noise when evaluating differences between scenarios.

### 5.3 Volatility-Correlation Interaction Analysis

The central experiment investigates whether the effect of correlation changes across volatility regimes.

The correlation effect within a volatility regime is measured as:

```text
Delta(rho) = V(rho = 0.90) - V(rho = 0.10)
```

The volatility-correlation interaction is defined as:

```text
Interaction = Delta(rho) at 25% volatility
              - Delta(rho) at 15% volatility
```

A positive interaction indicates that the valuation response to increasing correlation becomes more positive as volatility increases.

The analysis also examines the separate contributions of coupon present value and principal redemption present value.

## 6. Quanto Extension

The framework includes a reduced-form quanto adjustment for the foreign equity underlyings.

The S&P 500 and EURO STOXX 50 are treated as quanto-fixed in INR. Their equity returns determine the structured-product payoff without explicitly converting each payoff using simulated foreign-exchange spot rates.

### 6.1 Quanto-Adjusted Risk-Neutral Drift

The foreign equity risk-neutral drift incorporates an equity-FX covariance adjustment:

```text
mu_i(Q, INR) = r_f,i - q_i
               - rho_(S_i,FX_i) * sigma_i * sigma_FX,i
```

Where:

- `r_f,i` is the foreign risk-free rate.
- `q_i` is the dividend yield.
- `rho_(S_i,FX_i)` is the correlation between the foreign equity and its corresponding FX rate.
- `sigma_i` is the equity volatility.
- `sigma_FX,i` is the FX volatility.

The FX quote is expressed as INR per unit of foreign currency.

### 6.2 Illustrative Market Assumptions

| Parameter | S&P 500 | EURO STOXX 50 |
|---|---:|---:|
| Foreign risk-free rate | 4.00% | 2.50% |
| Dividend yield | 1.00% | 2.75% |
| FX volatility | 8.00% | 8.00% |

The domestic NIFTY 50 risk-neutral drift uses an assumed INR risk-free rate of 4.00% and dividend yield of 1.00%.

### 6.3 Equity-FX Correlation Scenarios

The equity-FX correlation assumptions are:

```text
rho_(S_i,FX_i) = -0.30, 0.00, +0.30
```

The sensitivity analysis varies USD/INR and EUR/INR equity-FX correlations independently.

This produces nine possible combinations of FX correlation assumptions for each volatility and cross-asset correlation scenario.

### 6.4 Model Scope

The quanto extension uses deterministic drift adjustments rather than explicitly simulating FX paths.

It is therefore a reduced-form quanto framework, not a fully calibrated multi-factor equity-FX model.

The FX parameters are illustrative assumptions and are not empirically calibrated market estimates.

## 7. Repository Structure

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

## 8. Installation

Clone the repository:

```bash
git clone https://github.com/rajvee123/phoenix-autocallable-monte-carlo.git
cd phoenix-autocallable-monte-carlo
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 9. Running the Experiments

**Primary volatility-correlation experiment**

```bash
python main.py
```

**Monte Carlo convergence analysis**

```bash
python convergence.py
```

**Equal-correlation quanto sensitivity experiment**

```bash
python quanto_experiment.py
```

**Independent USD/INR and EUR/INR sensitivity analysis**

```bash
python separate_fx_experiment.py
```

The experiments generate CSV outputs in the corresponding subdirectories under `results/`.

### Running Unit Tests

Execute the test suite using:

```bash
python -m pytest -v
```

## 10. Research Outputs

The repository includes CSV outputs from the following experiments:

| Experiment | Outputs |
|---|---|
| Primary volatility-correlation analysis | Scenario valuations and risk metrics |
| Paired valuation comparisons | Pathwise scenario differences |
| Correlation effects | Valuation sensitivity across correlation levels |
| Interaction analysis | Volatility-correlation interaction estimates |
| Monte Carlo convergence | Estimates across different path counts |
| Quanto sensitivity | Valuations under alternative equity-FX correlations |
| Separate FX sensitivity | Independent USD/INR and EUR/INR correlation combinations |

These outputs support the analysis of the competing contributions of coupon present value and principal redemption present value to the overall valuation of the structured product.

## 11. Limitations

This project is a controlled computational research framework. Its results should be interpreted in light of the following limitations:

1. **Asset dynamics:** Underlying asset prices are modelled using Geometric Brownian Motion, which assumes constant drift and volatility and does not capture jumps or stochastic volatility.

2. **Market calibration:** The market parameters are hypothetical modelling assumptions rather than a complete calibration to traded market data.

3. **Dependence structure:** The baseline model uses simplified correlation assumptions and does not capture time-varying or tail-dependent cross-asset dependence.

4. **Quanto modelling:** The quanto extension uses deterministic drift adjustments instead of explicitly simulating FX paths.

5. **Credit and liquidity:** Issuer default risk, counterparty risk, liquidity risk, transaction costs, and market disruption events are excluded.

6. **Statistical uncertainty:** Monte Carlo confidence intervals quantify simulation sampling uncertainty conditional on the specified model assumptions. They do not represent empirical market uncertainty or model risk.

## 12. Reproducibility

The experiments use shared random-number draws across comparable scenarios to facilitate paired comparisons and reduce Monte Carlo sampling noise.

The repository includes CSV experiment outputs so that reported numerical results can be inspected independently of rerunning the simulations.

The main experiment, convergence analysis, quanto sensitivity experiments, and unit tests can be executed using the commands described above.

## 13. Disclaimer

This repository is intended for academic research and educational purposes.

The simulated structured product is hypothetical. The model outputs are not market quotations, investment recommendations, or representations of actual FinIQ product pricing.

## 14. Authors

**Rajvee Shah**  
Department of Computer Engineering  
COEP Technological University, Pune, India

**Shloka Shinde**  
Department of Computer Engineering  
COEP Technological University, Pune, India

**Research Areas:** Quantitative Finance | Monte Carlo Methods | Structured Products | Derivative Valuation | Quanto Modelling | Financial Risk Analysis
