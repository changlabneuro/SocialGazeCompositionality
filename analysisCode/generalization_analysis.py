#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalization decoding analysis

Goal
----
To test whether a classifier trained on one set of conditions
generalizes to novel conditions that differ along an orthogonal dimension
(e.g., content generalization across state, or state generalization across content).

Design notes
-----------------------------------
1. Trial balance
   - For each condition used in decoding, exactly n_per_condition = 10 trials
     are randomly sampled without replacement.
   - This ensures balanced classes and equal statistical weight.

2. Neural features
   - X has shape (n_trials, n_neurons)
   - Each row = one trial, each column = one neuron
   - Neural activity is assumed to be pre-averaged within a time window.

3. Labels and conditions
   - We assume 4 experimental conditions formed by crossing two primitives:
       content ∈ {face, object}
       state   ∈ {high, low}
   - Conditions are ordered as:
       0: face / high
       1: object / high
       2: face / low
       3: object / low

4. Generalization
   - Train on two conditions, test on the complementary two:
       Example (content generalization):
           train: face/high + face/low
           test:  object/high + object/low
   - Labels are always binary and defined consistently across train/test.

5. Cross-validation
   - No k-fold CV across trials.
   - Generalization itself defines the train/test split.

6. Normalization
   - Z-scoring is applied using training data only.

7. Shuffle control
   - Labels are permuted across trials while neural data remain fixed.
"""

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def sample_trials(X_cond, n_per_condition, rng):
    """Randomly sample n_per_condition trials from each condition."""
    idx = rng.choice(X_cond.shape[0], n_per_condition, replace=False)
    return X_cond[idx]


def run_generalization(
    X_conditions,
    y_train_labels,
    y_test_labels,
    train_conds,
    test_conds,
    n_per_condition=10,
    random_state=0,
    shuffle=False,
):
    """
    Parameters
    ----------
    X_conditions : list of arrays
        Each element has shape (n_trials_cond, n_neurons)
        One array per condition.
    y_train_labels : list
        Binary labels for training conditions (length = len(train_conds)).
    y_test_labels : list
        Binary labels for test conditions (length = len(test_conds)).
    train_conds : list of int
        Indices of conditions used for training.
    test_conds : list of int
        Indices of conditions used for testing.
    """

    rng = np.random.RandomState(random_state)

    # --- assemble training data ---
    X_train = []
    y_train = []
    for cond, label in zip(train_conds, y_train_labels):
        Xc = sample_trials(X_conditions[cond], n_per_condition, rng)
        X_train.append(Xc)
        y_train.extend([label] * n_per_condition)

    # --- assemble test data ---
    X_test = []
    y_test = []
    for cond, label in zip(test_conds, y_test_labels):
        Xc = sample_trials(X_conditions[cond], n_per_condition, rng)
        X_test.append(Xc)
        y_test.extend([label] * n_per_condition)

    X_train = np.vstack(X_train)
    X_test  = np.vstack(X_test)
    y_train = np.array(y_train)
    y_test  = np.array(y_test)

    if shuffle:
        rng.shuffle(y_train)

    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(dual=False, max_iter=10000)
    )

    clf.fit(X_train, y_train)
    return clf.score(X_test, y_test)


# -------------------------------
# Example usage
# -------------------------------

# X_conditions: list of 4 arrays
# Each array: (n_trials, n_neurons)
# Order: [face/high, object/high, face/low, object/low]

# Content generalization (train on face, test on object)
acc_content_gen = run_generalization(
    X_conditions=X_conditions,
    train_conds=[0, 2],          # face/high, face/low
    test_conds=[1, 3],           # object/high, object/low
    y_train_labels=[1, 1],       # face = 1
    y_test_labels=[0, 0],        # object = 0
    n_per_condition=10,
)

# State generalization (train on high, test on low)
acc_state_gen = run_generalization(
    X_conditions=X_conditions,
    train_conds=[0, 1],          # high state
    test_conds=[2, 3],           # low state
    y_train_labels=[1, 1],       # high = 1
    y_test_labels=[0, 0],        # low = 0
    n_per_condition=10,
)

# Shuffle controls
acc_content_gen_shuf = run_generalization(
    X_conditions,
    [0, 2], [1, 3],
    [1, 1], [0, 0],
    n_per_condition=10,
    shuffle=True,
)

acc_state_gen_shuf = run_generalization(
    X_conditions,
    [0, 1], [2, 3],
    [1, 1], [0, 0],
    n_per_condition=10,
    shuffle=True,
)

print({
    "content_generalization": acc_content_gen,
    "content_generalization_shuffle": acc_content_gen_shuf,
    "state_generalization": acc_state_gen,
    "state_generalization_shuffle": acc_state_gen_shuf,
})
