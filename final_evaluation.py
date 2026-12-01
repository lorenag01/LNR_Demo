"""Select thresholds using validation F1; compare four variants on test data."""

import numpy as np
from sklearn.metrics import f1_score

from dataset import generate_dataset
from main import (DEFAULT_FRAUD_RATIO, CLASS_SEPARATION, train_model,
                  train_lnr_model, evaluate_model, print_results)


def main():
    # Same training and validation data as the default demo
    X_train, y_train = generate_dataset(1000, DEFAULT_FRAUD_RATIO, CLASS_SEPARATION, 42)
    X_val, y_val = generate_dataset(1000, DEFAULT_FRAUD_RATIO, CLASS_SEPARATION, 43)

    baseline = train_model(X_train, y_train)
    weighted = train_model(X_train, y_train, class_weight="balanced")

    # LNR: test 41 flip thresholds from 0 to 4 (step size 0.1)
    # Start below the possible F1 range [0, 1]
    best_f1 = -1

    for t_flip in np.linspace(0, 4, 41):
        # Retrain for each threshold since the training labels may change
        model, _, flipped = train_lnr_model(baseline, X_train, y_train, t_flip)

        # Select by validation F1, classification threshold stays at 0.5
        score = f1_score(y_val, model.predict_proba(X_val)[:, 1] >= 0.5, zero_division=0)

        # Keep the best model, its threshold and the number of flips
        if score > best_f1:
            best_f1 = score
            best_flip_threshold, best_lnr, best_flip_count = t_flip, model, len(flipped)

    # Adjusted baseline: change the classification threshold without retraining
    # Probability scores stay the same for all 99 thresholds
    val_scores = baseline.predict_proba(X_val)[:, 1]
    best_f1 = -1

    for threshold in np.linspace(0.01, 0.99, 99):
        score = f1_score(y_val, val_scores >= threshold, zero_division=0)

        # In case of equal F1 scores, keep the lower threshold
        if score > best_f1:
            best_f1, best_threshold = score, threshold

    print("THRESHOLD SELECTION (VALIDATION F1 SCORE)")
    print(f"Selected LNR flip threshold: {best_flip_threshold:.2f}")
    print(f"Selected adjusted baseline threshold: {best_threshold:.2f}")
    print(f"LNR label flips: {best_flip_count}")

    # Separate test data, generated after threshold selection
    X_test, y_test = generate_dataset(2000, DEFAULT_FRAUD_RATIO, CLASS_SEPARATION, 44)

    # Evaluate all four variants on unchanged validation and test labels
    for name, X, y in [("Validation", X_val, y_val), ("Test", X_test, y_test)]:
        results = {
            "Baseline": evaluate_model(baseline, X, y),
            "LNR": evaluate_model(best_lnr, X, y),
            "Adjusted baseline": evaluate_model(baseline, X, y, best_threshold),
            "Class weighting": evaluate_model(weighted, X, y),
        }
        print_results(results, name)


if __name__ == "__main__":
    main()