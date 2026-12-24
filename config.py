
# config.py

# --------------------------------------------------
# Product configuration
# --------------------------------------------------

INITIAL_PRINCIPAL = 1_000_000
INITIAL_LEVEL = 100.0

TENURE_YEARS = 2
OBSERVATIONS_PER_YEAR = 4

N_STEPS = TENURE_YEARS * OBSERVATIONS_PER_YEAR
DT = 1 / OBSERVATIONS_PER_YEAR


# --------------------------------------------------
# Underlying assets
# --------------------------------------------------

ASSETS = [
    "NIFTY 50",
    "S&P 500",
    "EURO STOXX 50",
]

N_ASSETS = len(ASSETS)


# --------------------------------------------------
# Baseline physical-measure assumptions
# --------------------------------------------------

PHYSICAL_DRIFT = 0.08
VOLATILITY = 0.20


# --------------------------------------------------
# Domestic INR market assumptions
# --------------------------------------------------

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.01


# --------------------------------------------------
# Foreign market assumptions
# --------------------------------------------------

# S&P 500 (USD)
SP500_FOREIGN_RISK_FREE_RATE = 0.04
SP500_DIVIDEND_YIELD = 0.01
USD_INR_FX_VOLATILITY = 0.08


# EURO STOXX 50 (EUR)
EURO_FOREIGN_RISK_FREE_RATE = 0.025
EURO_DIVIDEND_YIELD = 0.0275
EUR_INR_FX_VOLATILITY = 0.08


# --------------------------------------------------
# Quanto configuration
# --------------------------------------------------

# Foreign asset ordering:
# 0 = NIFTY 50 (no quanto adjustment)
# 1 = S&P 500
# 2 = EURO STOXX 50

QUANTO_FOREIGN_ASSET_INDICES = (1, 2)

# Default zero equity-FX correlation benchmark.
# Order: [S&P 500 vs USD/INR, EURO STOXX 50 vs EUR/INR]

DEFAULT_EQUITY_FX_CORRELATIONS = (0.0, 0.0)

QUANTO_CORRELATION_SCENARIOS = [-0.30, 0.0, 0.30]


# --------------------------------------------------
# Correlation scenarios between equity indices
# --------------------------------------------------

CORRELATION_SCENARIOS = [
    0.10,
    0.40,
    0.70,
    0.90,
]


# --------------------------------------------------
# Volatility scenarios
# --------------------------------------------------

VOLATILITY_SCENARIOS = [
    0.15,
    0.20,
    0.25,
]


# --------------------------------------------------
# Monte Carlo configuration
# --------------------------------------------------

N_PATHS = 100_000
RANDOM_SEED = 42


# --------------------------------------------------
# Phoenix contract parameters
# --------------------------------------------------

COUPON_RATE = 0.025

COUPON_BARRIER = 0.70
AUTOCALL_BARRIER = 1.00
MATURITY_BARRIER = 0.60

FIRST_AUTOCALL_QUARTER = 2
LAST_AUTOCALL_QUARTER = 7

