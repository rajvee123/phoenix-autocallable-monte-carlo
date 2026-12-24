
# market_simulation.py

import numpy as np

from config import (
    INITIAL_LEVEL,
    N_ASSETS,
    N_STEPS,
    DT,
    PHYSICAL_DRIFT,
    VOLATILITY,
    RISK_FREE_RATE,
    DIVIDEND_YIELD,
    SP500_FOREIGN_RISK_FREE_RATE,
    SP500_DIVIDEND_YIELD,
    USD_INR_FX_VOLATILITY,
    EURO_FOREIGN_RISK_FREE_RATE,
    EURO_DIVIDEND_YIELD,
    EUR_INR_FX_VOLATILITY,
    DEFAULT_EQUITY_FX_CORRELATIONS,
    N_PATHS,
    RANDOM_SEED,
)


# --------------------------------------------------
# Equity correlation matrix
# --------------------------------------------------

def create_correlation_matrix(rho):
    """
    Create an equal-pairwise-correlation matrix
    for the underlying equity assets.
    """

    if not np.isfinite(rho):
        raise ValueError(
            "Correlation must be finite."
        )

    if not -1 / (N_ASSETS - 1) < rho < 1.0:
        raise ValueError(
            "Invalid equal pairwise correlation for "
            "the specified number of assets."
        )

    correlation_matrix = np.full(
        (N_ASSETS, N_ASSETS),
        rho,
        dtype=float,
    )

    np.fill_diagonal(
        correlation_matrix,
        1.0,
    )

    return correlation_matrix


# --------------------------------------------------
# Standard normal generation
# --------------------------------------------------

def generate_standard_normals(
    n_paths=N_PATHS,
    n_steps=N_STEPS,
    n_assets=N_ASSETS,
    seed=RANDOM_SEED,
):
    """
    Generate independent standard normal random variables.

    Shape:
    (number of paths, number of time steps, number of assets)
    """

    if n_paths <= 0 or n_steps <= 0 or n_assets <= 0:
        raise ValueError(
            "Simulation dimensions must be positive."
        )

    rng = np.random.default_rng(seed)

    return rng.standard_normal(
        size=(n_paths, n_steps, n_assets)
    )


# --------------------------------------------------
# Risk-neutral drift construction
# --------------------------------------------------

def build_risk_neutral_drift(
    volatility=VOLATILITY,
    use_quanto=False,
    equity_fx_correlations=None,
):
    """
    Construct the risk-neutral drift vector.

    When use_quanto=False:
        All assets retain the original common drift:

        mu = domestic risk-free rate - common dividend yield

    When use_quanto=True:

        NIFTY:
            mu = r_INR - q_NIFTY

        S&P 500:
            mu = r_USD - q_SP500
                 - rho_SP500_USDINR * sigma_SP500 * sigma_USDINR

        EURO STOXX 50:
            mu = r_EUR - q_EURO
                 - rho_EURO_EURINR * sigma_EURO * sigma_EURINR

    Parameters
    ----------
    volatility : float
        Annualized equity volatility applied to all assets.

    use_quanto : bool
        Whether to apply foreign equity quanto adjustments.

    equity_fx_correlations : tuple or list, optional
        Two correlations in this order:

        1. S&P 500 vs USD/INR
        2. EURO STOXX 50 vs EUR/INR

        Each value must lie between -1 and +1.

    Returns
    -------
    drift : ndarray
        Risk-neutral drift vector of shape (N_ASSETS,).
    """

    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError(
            "Volatility must be positive and finite."
        )

    if not isinstance(use_quanto, (bool, np.bool_)):
        raise ValueError(
            "use_quanto must be a boolean."
        )

    # Preserve original risk-neutral model exactly.
    if not use_quanto:

        return np.full(
            N_ASSETS,
            RISK_FREE_RATE - DIVIDEND_YIELD,
            dtype=float,
        )

    # Use zero equity-FX correlation by default.
    if equity_fx_correlations is None:

        equity_fx_correlations = (
            DEFAULT_EQUITY_FX_CORRELATIONS
        )

    correlations = np.asarray(
        equity_fx_correlations,
        dtype=float,
    )

    if correlations.shape != (2,):
        raise ValueError(
            "equity_fx_correlations must contain exactly "
            "two values: S&P 500-USD/INR and "
            "EURO STOXX 50-EUR/INR."
        )

    if not np.all(np.isfinite(correlations)):
        raise ValueError(
            "Equity-FX correlations must be finite."
        )

    if np.any(np.abs(correlations) > 1.0):
        raise ValueError(
            "Equity-FX correlations must lie between -1 and 1."
        )

    # NIFTY uses domestic INR risk-neutral drift.
    nifty_drift = (
        RISK_FREE_RATE - DIVIDEND_YIELD
    )

    # S&P 500 quanto-adjusted drift.
    sp500_drift = (
        SP500_FOREIGN_RISK_FREE_RATE
        - SP500_DIVIDEND_YIELD
        - correlations[0]
        * volatility
        * USD_INR_FX_VOLATILITY
    )

    # EURO STOXX 50 quanto-adjusted drift.
    euro_drift = (
        EURO_FOREIGN_RISK_FREE_RATE
        - EURO_DIVIDEND_YIELD
        - correlations[1]
        * volatility
        * EUR_INR_FX_VOLATILITY
    )

    drift = np.array(
        [
            nifty_drift,
            sp500_drift,
            euro_drift,
        ],
        dtype=float,
    )

    return drift


# --------------------------------------------------
# Market path simulation
# --------------------------------------------------

def simulate_market_paths(
    rho,
    measure="physical",
    standard_normals=None,
    volatility=VOLATILITY,
    use_quanto=False,
    equity_fx_correlations=None,
):
    """
    Simulate correlated GBM paths for the underlying assets.

    Parameters
    ----------
    rho : float
        Equal pairwise correlation between equity assets.

    measure : str
        'physical' or 'risk_neutral'.

    standard_normals : ndarray, optional
        Pre-generated independent standard normal draws.

    volatility : float
        Annualized volatility applied to each underlying.

    use_quanto : bool
        Apply quanto adjustment under the risk-neutral measure.

        This parameter has no effect under the physical measure.

    equity_fx_correlations : tuple or list, optional
        Correlations for:

        1. S&P 500 vs USD/INR
        2. EURO STOXX 50 vs EUR/INR

    Returns
    -------
    paths : ndarray
        Shape (n_paths, n_steps + 1, n_assets).
    """

    # 1. Validate volatility
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError(
            "Volatility must be a positive finite number."
        )

    # 2. Validate probability measure
    if measure not in ("physical", "risk_neutral"):
        raise ValueError(
            "Measure must be 'physical' or 'risk_neutral'."
        )

    # 3. Construct equity correlation matrix
    correlation_matrix = create_correlation_matrix(rho)

    # 4. Cholesky decomposition
    cholesky_matrix = np.linalg.cholesky(
        correlation_matrix
    )

    # 5. Generate independent random shocks if not supplied
    if standard_normals is None:

        standard_normals = generate_standard_normals()

    standard_normals = np.asarray(
        standard_normals,
        dtype=float,
    )

    if standard_normals.ndim != 3:
        raise ValueError(
            "standard_normals must be a 3-dimensional array."
        )

    if not np.all(np.isfinite(standard_normals)):
        raise ValueError(
            "standard_normals contains non-finite values."
        )

    n_paths, n_steps, n_assets = standard_normals.shape

    if n_paths == 0:
        raise ValueError(
            "At least one simulation path is required."
        )

    if n_assets != N_ASSETS:
        raise ValueError(
            "Unexpected number of assets."
        )

    if n_steps != N_STEPS:
        raise ValueError(
            "Unexpected number of time steps."
        )

    # 6. Correlate independent random shocks
    correlated_shocks = (
        standard_normals @ cholesky_matrix.T
    )

    # 7. Select drift according to probability measure
    if measure == "physical":

        # Physical drift remains unchanged.
        # Quanto adjustments are not applied under P.
        drift = np.full(
            N_ASSETS,
            PHYSICAL_DRIFT,
            dtype=float,
        )

    else:

        drift = build_risk_neutral_drift(
            volatility=volatility,
            use_quanto=use_quanto,
            equity_fx_correlations=equity_fx_correlations,
        )

    # 8. Apply common volatility to all underlying assets
    volatility_vector = np.full(
        N_ASSETS,
        volatility,
        dtype=float,
    )

    # 9. Exact GBM log-return increments
    log_returns = (
        (drift - 0.5 * volatility_vector**2) * DT
        + volatility_vector
        * np.sqrt(DT)
        * correlated_shocks
    )

    # 10. Construct price paths
    paths = np.empty(
        (n_paths, n_steps + 1, N_ASSETS),
        dtype=float,
    )

    paths[:, 0, :] = INITIAL_LEVEL

    paths[:, 1:, :] = (
        INITIAL_LEVEL
        * np.exp(
            np.cumsum(
                log_returns,
                axis=1,
            )
        )
    )

    return paths


# --------------------------------------------------
# Simulation validation
# --------------------------------------------------

def validate_simulation(
    paths,
    target_rho,
    target_volatility=VOLATILITY,
):
    """
    Check simulated marginal volatilities
    and pairwise correlations.
    """

    paths = np.asarray(
        paths,
        dtype=float,
    )

    if paths.ndim != 3:
        raise ValueError(
            "Paths must be a three-dimensional array."
        )

    if paths.shape[1] != N_STEPS + 1:
        raise ValueError(
            "Unexpected number of time observations."
        )

    if paths.shape[2] != N_ASSETS:
        raise ValueError(
            "Unexpected number of assets."
        )

    if not np.all(np.isfinite(paths)) or np.any(paths <= 0):
        raise ValueError(
            "Paths must contain positive finite prices."
        )

    # Calculate quarterly log returns
    log_returns = np.diff(
        np.log(paths),
        axis=1,
    )

    # Pool observations across paths and time steps
    returns_2d = log_returns.reshape(
        -1,
        N_ASSETS,
    )

    simulated_correlation = np.corrcoef(
        returns_2d,
        rowvar=False,
    )

    # Annualized volatility estimate
    simulated_volatility = (
        np.std(
            returns_2d,
            axis=0,
            ddof=1,
        )
        / np.sqrt(DT)
    )

    print("\nTarget correlation:", target_rho)

    print(
        "Target annualized volatility:",
        target_volatility,
    )

    print("\nSimulated correlation matrix:")

    print(
        np.round(
            simulated_correlation,
            4,
        )
    )

    print("\nAnnualized simulated volatility:")

    print(
        np.round(
            simulated_volatility,
            4,
        )
    )

    return {
        "simulated_correlation": simulated_correlation,
        "simulated_volatility": simulated_volatility,
    }


# --------------------------------------------------
# Standalone validation
# --------------------------------------------------

if __name__ == "__main__":

    # Generate independent random numbers once.
    # Reuse them across scenarios for common random numbers.

    base_normals = generate_standard_normals()

    for volatility in [0.15, 0.20, 0.25]:

        for rho in [0.10, 0.40, 0.70, 0.90]:

            paths = simulate_market_paths(
                rho=rho,
                measure="physical",
                standard_normals=base_normals,
                volatility=volatility,
            )

            print("\n" + "=" * 60)

            print(
                f"Volatility: {volatility:.0%} | "
                f"Correlation: {rho}"
            )

            print(
                "Path array shape:",
                paths.shape,
            )

            validate_simulation(
                paths,
                rho,
                target_volatility=volatility,
            )

