"""
Cross-primitive decoding analysis: content vs. state classifiers

Goal
----
To test whether classifiers trained on one social gaze primitive
(content or state) can generalize to decode the other primitive
using the same neural population activity.

Key design choices and notes
----------------------------
1. Trial balance
   - For each decoding analysis, trials are balanced across conditions.
   - Specifically, n_per_condition = 10 trials are randomly sampled
     for each condition:
       • face-high
       • face-low
       • object-high
       • object-low
   - This ensures that decoding performance is not driven by class
     imbalance or unequal trial counts.

2. Feature matrix
   - X has shape (n_trials, n_neurons).
   - Each row corresponds to one trial; each column corresponds
     to the activity of one neuron (averaged within a predefined time window).

3. Labels
   - y_content: binary labels (e.g., face vs. object)
   - y_state: binary labels (e.g., high vs. low social state)
   - The same trials and neural features are used for both label sets.

4. Cross-primitive decoding
   - Within-primitive decoding:
       train on content → test on content
       train on state   → test on state
   - Cross-primitive decoding:
       train on content → test on state
       train on state   → test on content

5. Cross-validation
   - Stratified K-fold cross-validation is performed based on
     the training labels.
   - This preserves class balance in each fold.

   
6. Shuffling (null model)
   - For shuffle controls, labels are randomly permuted across trials
     while neural data are kept fixed.
   - This preserves trial count, firing-rate distributions,
     and neuron–neuron correlations.

7. Interpretation
   - Successful cross-primitive decoding indicates shared or
     abstract neural representations across primitives.
   - Failure to generalize indicates representational unshared.
"""

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils import resample


# ============================================================
# Trial balancing
# ============================================================

def balance_trials(X, y_content, y_state, n_per_condition=10, random_state=0):
    """
    Balance trials so that each condition contributes exactly
    n_per_condition trials.

    Conditions:
        face-high, face-low, object-high, object-low
    """
    rng = np.random.RandomState(random_state)

    X_bal, yc_bal, ys_bal = [], [], []

    for content in [0, 1]:   # 0 = object, 1 = face
        for state in [0, 1]: # 0 = low, 1 = high
            idx = np.where(
                (y_content == content) &
                (y_state == state)
            )[0]

            idx_sel = resample(
                idx,
                n_samples=n_per_condition,
                replace=False,
                random_state=rng
            )

            X_bal.append(X[idx_sel])
            yc_bal.append(y_content[idx_sel])
            ys_bal.append(y_state[idx_sel])

    return (
        np.vstack(X_bal),
        np.concatenate(yc_bal),
        np.concatenate(ys_bal),
    )


# ============================================================
# Core decoding function
# ============================================================

def cross_primitive_decoding(X, y_train, y_test, n_splits=5, random_state=0):
    """
    Train a classifier on y_train and evaluate on y_test
    using the same neural feature matrix X.

    Trial splits are determined by y_train (StratifiedKFold).
    """

    clf = make_pipeline(
        LinearSVC(dual=False, max_iter=10000)
    )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    acc = []
    for train_idx, test_idx in cv.split(X, y_train):
        clf.fit(X[train_idx], y_train[train_idx])
        acc.append(
            clf.score(X[test_idx], y_test[test_idx])
        )

    return np.mean(acc)


# ============================================================
# Example analysis
# ============================================================

# X: (n_trials, n_neurons)
# y_content: 0 = object, 1 = face
# y_state:   0 = low, 1 = high

# --- balance trials ---
Xb, y_content_b, y_state_b = balance_trials(
    X, y_content, y_state,
    n_per_condition=10
)

# --- within-primitive decoding ---
acc_state_state  = cross_primitive_decoding(Xb, y_state_b,   y_state_b)
acc_content_cont = cross_primitive_decoding(Xb, y_content_b, y_content_b)

# --- cross-primitive decoding (classifier interchangeability) ---
acc_state_to_content = cross_primitive_decoding(Xb, y_state_b,   y_content_b)
acc_content_to_state = cross_primitive_decoding(Xb, y_content_b, y_state_b)

results = {
    "state → state": acc_state_state,
    "content → content": acc_content_cont,
    "state → content": acc_state_to_content,
    "content → state": acc_content_to_state,
}

print(results)
