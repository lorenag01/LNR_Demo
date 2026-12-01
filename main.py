"""Binary LNR (Hu et al., ICML 2025): training, evaluation and visualization."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

from dataset import generate_dataset

# default settings / values
DEFAULT_FRAUD_RATIO = 0.10
CLASS_SEPARATION = 2.0
DEFAULT_FLIP_THRESHOLD = 0.5
METRICS = ["Recall", "Precision", "F1 Score", "G-mean", "ROC-AUC"]


def train_model(X, y, class_weight=None):
    """Fit ordinary or class-weighted logistic regression."""
    return LogisticRegression(class_weight=class_weight).fit(X, y)


def flip_probability(z, t_flip):
    """Convert standardized majority scores into LNR flip probabilities."""
    return np.maximum(np.tanh(z - t_flip), 0)


def apply_lnr(baseline, X_train, y_train, t_flip):
    """Algorithm 1: change selected majority-class training labels only."""

    # 1. Get majority indices and their fraud probabilities
    majority = np.flatnonzero(y_train == 0) # array with indices of majority class samples
    scores = baseline.predict_proba(X_train[majority])[:, 1]  # class 1

    # 2. Standardize scores relative to the majority class
    # Avoid division by zero if the scores are nearly constant
    sigma = scores.std()
    z = (scores - scores.mean()) / sigma if sigma > 1e-12 else np.zeros_like(scores)

    # 3. Calculate individual flip probabilities: max(tanh(z - t_flip), 0)
    probabilities = flip_probability(z, t_flip)

    # 4. Bernoulli sampling with a fixed seed for reproducibility
    rng = np.random.default_rng(45)
    # Get the original indices of majority samples selected for flipping
    flipped = majority[rng.binomial(n=1, p=probabilities) == 1] # array with indices of majority samples which are selected to flip

    # 5. Change selected labels, keep the original labels unchanged
    modified_labels = y_train.copy()
    modified_labels[flipped] = 1 
    return modified_labels, flipped


def train_lnr_model(baseline, X_train, y_train, t_flip):
    """Relabel the training data, then fit a new classifier."""

    # Apply LNR to the original training labels
    modified_labels, flipped = apply_lnr(baseline, X_train, y_train, t_flip)

    # Train a new model: same features, modified labels
    lnr_model = train_model(X_train, modified_labels)

    return lnr_model, modified_labels, flipped


def evaluate_model(model, X, y, threshold=0.5):
    """Evaluate predictions against original, unchanged labels."""

    # Fraud probabilities (class 1)
    scores = model.predict_proba(X)[:, 1]

    # Convert probabilities into binary predictions using the classification threshold
    predictions = (scores >= threshold).astype(int)

    # Rows = actual labels, columns = predicted labels
    cm = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    recall = recall_score(y, predictions, zero_division=0)

    # Specificity: correctly classified legitimate transactions
    specificity = tn / (tn + fp)

    return {
        "Recall": recall,
        "Precision": precision_score(y, predictions, zero_division=0),
        "F1 Score": f1_score(y, predictions, zero_division=0),
        "G-mean": np.sqrt(recall * specificity),
        # ROC-AUC uses scores instead of binary predictions
        "ROC-AUC": roc_auc_score(y, scores),
        "confusion_matrix": cm,
    }


def metric_table(results):
    """Use the same table in the terminal and Streamlit."""

    # Collect metric values for each model
    table_data = {
        model_name: [model_results[m] for m in METRICS]
        for model_name, model_results in results.items()
    }

    # Models = columns, metrics = rows
    return pd.DataFrame(table_data, index=METRICS)


def print_results(results, dataset_name="Validation"):
    """Print evaluation metrics and confusion matrices."""
    print(f"\n{dataset_name.upper()} RESULTS")

    # Format metric values to four decimal places
    table = metric_table(results)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    # Confusion matrix for each model
    print("\nConfusion matrices [TN FP / FN TP]:")
    for name, result in results.items():
        print(f"{name}:\n{result['confusion_matrix']}")


def run_experiment(fraud_ratio=DEFAULT_FRAUD_RATIO, t_flip=DEFAULT_FLIP_THRESHOLD):
    """Live experiment: three classifiers, fixed class separation, validation only."""

    # Same distributions, different seeds for training and validation
    X_train, y_train = generate_dataset(1000, fraud_ratio, CLASS_SEPARATION, 42)
    X_val, y_val = generate_dataset(1000, fraud_ratio, CLASS_SEPARATION, 43)

    # Train baseline on original labels (also used as flip-rate estimator)
    baseline = train_model(X_train, y_train)

    # LNR: same features, modified training labels
    lnr, modified_labels, flipped = train_lnr_model(baseline, X_train, y_train, t_flip)

    # Class weighting: original labels, different weights in the loss function
    weighted = train_model(X_train, y_train, class_weight="balanced")

    models = {"Baseline": baseline, "LNR": lnr, "Class weighting": weighted}

    # Evaluate all models on the same unchanged validation data
    results = {name: evaluate_model(model, X_val, y_val)
               for name, model in models.items()}

    return X_train, y_train, modified_labels, flipped, models, results


def plot_decision_boundaries(X, y, flipped, models):
    """Plot original classes, actual label flips and the three learned boundaries."""
    fig, ax = plt.subplots(figsize=(7.4, 5.2))

    # Plot original classes; .T and * separate the two feature columns
    ax.scatter(*X[y == 0].T, c="#3978b5", s=14, alpha=0.50, label="Legitimate (original)")
    ax.scatter(*X[y == 1].T, c="#c7384e", s=20, alpha=0.85, label="Fraud (original)")

    # Mark flipped samples with purple rings, keeping their original color
    ax.scatter(*X[flipped].T, facecolors="none", edgecolors="#8624b5",
               s=65, linewidths=1.3, label="Flipped by LNR", zorder=5)

    # At classification threshold 0.5, the logistic regression boundary is
    # w1*x1 + w2*x2 + b = 0. The fraud side has w1*x1 + w2*x2 + b >= 0.
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x = np.array(xlim)

    # Styles in the same order as the models dictionary
    styles = [("black", "--"), ("#128454", "-"), ("#087f9d", ":")]

    for (name, model), (color, style) in zip(models.items(), styles):
        # Learned coefficients and intercept
        w1, w2 = model.coef_[0]
        b = model.intercept_[0]

        # Rearrange the boundary equation for x2
        if abs(w2) > 1e-12:
            ax.plot(x, -(w1 * x + b) / w2, color=color, linestyle=style,
                    linewidth=2.2, label=name)

        # Vertical boundary if w2 is zero or nearly zero
        elif abs(w1) > 1e-12:
            ax.axvline(-b / w1, color=color, linestyle=style, linewidth=2.2, label=name)

    # Keep the original axis limits after plotting the boundaries
    ax.set(xlim=xlim, ylim=ylim, xlabel="Transaction Amount Score",
           ylabel="Behavioral Deviation Score")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.12)
    fig.tight_layout()
    return fig


def main():
    """Run the default experiment and display the results."""

    # Run experiment with default parameters
    X, y, modified_labels, flipped, models, results = run_experiment()

    print("LNR LABEL FLIPPING")
    print(f"Flip threshold: {DEFAULT_FLIP_THRESHOLD}")

    # Compare class counts before and after label flipping
    print("Original class counts [0, 1]:", np.bincount(y))
    print("Actual flips:", len(flipped))
    print("Modified class counts [0, 1]:", np.bincount(modified_labels))

    print_results(results)
    plot_decision_boundaries(X, y, flipped, models)
    plt.show()


# Only run the default experiment when executing this file directly
if __name__ == "__main__":
    main()
