import numpy as np


def generate_dataset(n_samples, fraud_ratio, class_separation, random_seed):
    """Return features X and original binary labels y (0 = legitimate, 1 = fraud)."""
    rng = np.random.default_rng(random_seed)

    # Calculate class sizes, round to whole numbers
    n_fraud = round(n_samples * fraud_ratio)
    n_legitimate = n_samples - n_fraud

    # Euclidean distance: sqrt(shift^2 + shift^2) = class_separation
    shift = class_separation / np.sqrt(2)

    # Gaussian distributions with different means and std = 1
    # rng.normal(loc, scale, size), two features per sample
    X_legitimate = rng.normal([0, 0], 1, (n_legitimate, 2))
    X_fraud = rng.normal([shift, shift], 1, (n_fraud, 2))

    # Combine feature arrays
    X = np.vstack((X_legitimate, X_fraud))

    # Create 0 labels for legitimate and 1 labels for fraud
    y = np.concatenate((np.zeros(n_legitimate, dtype=int),
                        np.ones(n_fraud, dtype=int)))

    # Same permutation for X and y to avoid incorrect label assignments
    indices = rng.permutation(n_samples)
    return X[indices], y[indices]