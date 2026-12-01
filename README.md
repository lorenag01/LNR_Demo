# Beneficial Label Noise in Fraud Detection

Mini experiment for the Applied Deep Learning seminar demonstrating binary Label-Noise-based Re-balancing (LNR, Algorithm 1). The interactive tool shows how deliberately flipping selected training labels changes decision boundaries and minority-class recognition.

**Reference:** Hu, G., Liu, F., Gong, M., Wang, G., & Peng, L. (2025). *Learning Imbalanced Data with Beneficial Label Noise*. ICML 2025, PMLR 267. [Paper](https://proceedings.mlr.press/v267/hu25p.html) · [Authors' code](https://github.com/guangzhengh/LNR).

This is a simplified demonstration, not a reproduction of the full benchmark or a real fraud detection system.

## Run the project

Tested locally on Windows with Python 3.12.10. Dependencies and their versions are listed in `requirements.txt`. Run the following commands from the project directory.

Install dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

Start the interactive demonstration:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501/. Stop the server with Ctrl+C.

Run the default experiment in the terminal (validation metrics and decision boundaries):

```powershell
python main.py
```

Close the Matplotlib window to return to the terminal. Run the separate final evaluation:

```powershell
python final_evaluation.py
```

### Expected runtime

Local measurements on Windows:

| Operation | Runtime |
| --- | ---: |
| Single experiment (first call) | 0.244 s |
| Single experiment (mean of 4 subsequent calls) | 0.0215 s |
| Streamlit update after parameter changes (manual stopwatch) | approx. 2 s |
| Final evaluation, including threshold selection (one run) | 2.21 s |

The single experiment was timed with `timeit` (excluding imports, plotting and UI rendering), and the final evaluation with PowerShell's `Measure-Command`. Runtime depends on hardware and library versions.

**Nothing is precomputed.** Data, models and metrics are computed at runtime; the app reruns the experiment when parameters change.

## Project structure

| File | Purpose |
| --- | --- |
| `dataset.py` | Generate synthetic data. |
| `main.py` | Implement LNR, train and evaluate models, plot decision boundaries. |
| `app.py` | Interactive Streamlit demonstration. |
| `final_evaluation.py` | Select thresholds and compare four variants. |
| `requirements.txt` | Pinned dependencies. |

## Experimental setup

Following Appendix C.5 of the paper, the data consists of two Gaussian classes with identity covariance, a default minority-class ratio of 10% and a mean distance of 2.0. Two dimensions instead of the paper's 5 and 25 allow direct visualization. The features are illustrative synthetic transaction and behavioral scores. Class separation remains fixed to isolate the effects of imbalance and label flipping.

| Dataset | Samples | Seed |
| --- | ---: | ---: |
| Training | 1,000 | 42 |
| Validation | 1,000 | 43 |
| Test | 2,000 | 44 |

The test set contains 2,000 samples, matching the paper's synthetic experiments and providing a more stable estimate of classification performance, particularly for the minority class.

Datasets are generated separately from the same distributions. Fixed seeds, including seed 45 for Bernoulli sampling, make runs reproducible under the same software environment.

### Methods

Logistic regression replaces the paper's KNN, CART and MLP classifiers because it is fast and has interpretable linear decision boundaries.

- **Baseline:** ordinary logistic regression on the original labels, also used to estimate minority probabilities for LNR.
- **LNR:** follows Algorithm 1. Standardize the baseline's minority-class probability scores for original majority samples, calculate `max(tanh(z - t_flip), 0)` and sample Bernoulli outcomes. Flip selected training labels from 0 to 1 and train a new logistic regression. Features and original labels are preserved.
- **Class weighting:** use `class_weight="balanced"` on the original labels as a comparison with an algorithm-level method from the lecture.
- **Adjusted baseline (final evaluation only):** change the fitted baseline's classification threshold without retraining. This tests whether a simpler decision-rule adjustment can achieve a similar effect to LNR.

### Interactive demonstration

| Parameter | Range | Default |
| --- | --- | --- |
| Fraud ratio | 1–30% | 10% |
| LNR flip threshold | 0–4, step 0.1 | 0.5 |

Higher flip thresholds reduce expected label flips at fixed data and estimator. All three live classifiers use a classification threshold of 0.50, which is distinct from the LNR flip threshold.

The app displays label counts, training points and decision boundaries, validation metrics and the theoretical flip-probability curve. Purple rings mark flipped majority samples. The reset button restores defaults. The app does not use test data.

### Final evaluation

Following Appendix C.2, both threshold searches maximize validation F1. A fixed validation set replaces the paper's repeated four-fold cross-validation to keep the experiment simple.

- LNR: train a model for each of 41 flip thresholds (0–4, step 0.1), keeping the classification threshold at 0.50.
- Adjusted baseline: test 99 classification thresholds (0.01–0.99, step 0.01) without retraining.

Exact ties retain the lowest candidate. The selected configurations are evaluated on the separate test set without further tuning in the script. F1, G-mean and ROC-AUC follow the paper's binary evaluation metrics; recall, precision and confusion matrices explain the trade-off. G-mean is reported only as an evaluation metric, not used for threshold selection.

## Reference results

With the default live settings, 78 training labels are flipped, changing the training label counts from 900/100 to 822/178 (legitimate/fraud). At a flip threshold of 4.0, 11 labels are flipped.

The final evaluation selects an LNR flip threshold of **0.70** (72 flips) and an adjusted baseline classification threshold of **0.21**.

### Test results (2,000 samples)

| Metric | Baseline | LNR | Adjusted baseline | Class weighting |
| --- | ---: | ---: | ---: | ---: |
| Recall | 0.4700 | 0.7350 | 0.7150 | 0.8450 |
| Precision | 0.6963 | 0.4414 | 0.4689 | 0.3165 |
| F1 Score | 0.5612 | 0.5516 | 0.5663 | 0.4605 |
| G-mean | 0.6777 | 0.8118 | 0.8066 | 0.8208 |
| ROC-AUC | 0.9126 | 0.9118 | 0.9126 | 0.9112 |

LNR detects 53 additional fraud cases but produces 145 additional false positives compared with the baseline. Recall and G-mean improve, while precision and test F1 decrease. The validation F1 improvement (0.5904 to 0.6240) is not observed on this test sample. Simpler alternatives remain competitive. The experiment demonstrates the LNR mechanism, not its general superiority.

## Limitations

- One synthetic data configuration, one model family and one set of seeds; no uncertainty estimates. The fixed test sample was also examined during development, so the results are exploratory rather than confirmatory.
- Class weighting uses fixed balanced weights while LNR and the adjusted baseline are tuned.
- Real fraud data, fraud-specific costs, probability calibration and the paper's multiclass extension are outside the scope of the demonstration.

## AI assistance

ChatGPT (OpenAI) was used to understand the paper, design the experiment, generate and review code, check results, and prepare the presentation and documentation. The Streamlit interface (`app.py`) was fully AI-generated and the other files also received AI assistance. All AI-generated content, code and experimental results were reviewed, checked for correctness and revised where necessary.