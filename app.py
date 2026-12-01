"""Compact live demonstration of binary LNR.

This Streamlit interface was generated using ChatGPT.
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Import experiment settings and functions from main.py
from main import (DEFAULT_FRAUD_RATIO, DEFAULT_FLIP_THRESHOLD, CLASS_SEPARATION,
                  run_experiment, plot_decision_boundaries, metric_table,
                  flip_probability)

# Configure the Streamlit page and display the title
st.set_page_config(page_title="LNR | Fraud Detection", layout="wide")
st.title("Beneficial Label Noise in Fraud Detection")
st.caption("Hu et al., ICML 2025 · Binary LNR · Synthetic data")


def reset_parameters():
    """Restore the default slider values."""

    # Session state preserves parameter values between script reruns
    # Convert the fraud ratio from a decimal to an integer percentage
    st.session_state.fraud_percent = int(DEFAULT_FRAUD_RATIO * 100)
    st.session_state.t_flip = DEFAULT_FLIP_THRESHOLD


# Initialize the parameters when the app is opened for the first time
if "fraud_percent" not in st.session_state:
    reset_parameters()


# Sidebar with interactive experiment parameters
st.sidebar.header("Experiment settings")

# Execute reset_parameters() when the button is clicked
st.sidebar.button("Reset parameters", on_click=reset_parameters)

# Fraud ratio from 1% to 30%, stored in session state
fraud_percent = st.sidebar.slider("Fraud ratio (%)", 1, 30,
                                  key="fraud_percent")

# LNR flip threshold from 0 to 4 in steps of 0.1
t_flip = st.sidebar.slider("LNR flip threshold", 0.0, 4.0,
                           step=0.1, key="t_flip",
                           help="Higher threshold: fewer expected label flips.")

# Display the fixed experiment settings
st.sidebar.caption(f"Fixed class separation: {CLASS_SEPARATION:.1f}.\n\n"
                   "1,000 training and 1,000 validation samples. Fixed seeds. "
                   "All three classification thresholds are 0.50.")


# Run the experiment with the current slider values
# Streamlit reruns the script whenever a slider value changes
X, y, modified_labels, flipped, models, results = run_experiment(fraud_percent / 100, t_flip)


# 1. Display the effect of LNR on the training labels
st.subheader("1. Training-label changes")

# Create three equally sized columns for the metrics
a, b, c = st.columns(3)

# Since labels are binary (0 and 1), their sum equals the number of fraud labels
a.metric("Original fraud labels", int(y.sum()))
b.metric("Flipped majority labels", len(flipped))
c.metric("Modified fraud labels", int(modified_labels.sum()))

st.caption("Only selected training labels change from legitimate to fraud. Features and true labels stay unchanged.")


# Create two columns, with the left column slightly wider
left, right = st.columns([1.2, 1])

with left:
    # 2. Visualize original samples, label flips and decision boundaries
    st.subheader("2. Decision boundaries")

    # Reuse the plotting function from main.py
    fig = plot_decision_boundaries(X, y, flipped, models)
    st.pyplot(fig)

    # Close the figure to avoid accumulating figures during reruns
    plt.close(fig)

    st.caption("Purple rings: original legitimate samples whose training label was changed. "
               "Blue points without rings retain their label; red points are original fraud samples.")

with right:
    # 3. Display validation metrics with four decimal places
    st.subheader("3. Validation performance")
    st.table(metric_table(results).style.format("{:.4f}"))

    st.caption("Class weighting changes the training loss, not the labels. "
               "All metrics use unchanged validation labels.")

    # 4. Visualize the theoretical LNR flip probability function
    st.subheader("4. LNR flip probability")

    # Generate 400 equally spaced z-values for a smooth curve
    z = np.linspace(-1, 8, 400)

    fig, ax = plt.subplots(figsize=(6, 2.8))

    # Highlight the region where the flip probability is zero
    ax.axvspan(-1, t_flip, color="#3978b5", alpha=0.09)

    # Calculate and plot the flip probability for each z-value
    ax.plot(z, flip_probability(z, t_flip), color="#128454", linewidth=2.3)

    # Mark the current flip threshold with a vertical dashed line
    ax.axvline(t_flip, color="darkorange", linestyle="--",
               label=f"Flip threshold = {t_flip:.1f}")

    # Set axis limits, labels and tick positions
    ax.set(xlim=(-1, 8), ylim=(-0.03, 1.03),
           xlabel="Standardized minority-class score (z)", ylabel="Flip probability")

    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

    # Format and display the figure
    ax.grid(alpha=0.15)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Theoretical flip probability: zero at or below the threshold; "
               "increasing above it. A higher threshold shifts the curve to the right.")


# Refer to the separate final evaluation script
st.caption("Separate final test evaluation: python final_evaluation.py. "
           "The live demonstration never uses the test data.")