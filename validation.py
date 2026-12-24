import numpy as np


def validate_return_distribution(paths, mu=0.08, sigma=0.20, dt=0.25):
    """
    Validate the simulated quarterly log-return distribution
    against theoretical GBM parameters.
    """

    # Extract quarterly log returns for the first underlying
    asset_returns = np.log(
        paths[:, 1:, 0] / paths[:, :-1, 0]
    )

    returns = asset_returns.flatten()

    # Theoretical GBM parameters
    expected_mean = (mu - 0.5 * sigma**2) * dt
    expected_std = sigma * np.sqrt(dt)

    simulated_mean = returns.mean()
    simulated_std = returns.std()

    print("\nReturn Distribution Validation")
    print("--------------------------------")
    print(f"Expected mean:  {expected_mean:.5f}")
    print(f"Simulated mean: {simulated_mean:.5f}")
    print(f"Expected std:   {expected_std:.5f}")
    print(f"Simulated std:  {simulated_std:.5f}")

    return {
        "expected_mean": expected_mean,
        "simulated_mean": simulated_mean,
        "expected_std": expected_std,
        "simulated_std": simulated_std,
    }
