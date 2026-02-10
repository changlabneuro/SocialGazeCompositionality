#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orthogonality_analysis_between_state_content

Goal
----
Quantify orthogonality between the population coding axes for:
  - State (high vs low)
  - Content (face vs object)

Data format
-----------
Input firing-rate tensor fr_data with shape:
  (n_neurons, 4, n_trials)

Condition order (must match your preprocessing):
  0: face_high
  1: object_high
  2: face_low
  3: object_low

Key design choices and notes
----------------------------
1) Trial balance (n_per_condition = 10)
   - For each neuron and each condition, we randomly sample exactly
     n_per_condition trials (without replacement) from non-NaN entries
     to compute the neuron’s condition mean.
   - This enforces equal trial contribution per condition and prevents
     axis estimates from being dominated by conditions with more trials.

   Important detail:
   - Sampling is done per neuron, because NaN patterns can differ across neurons.
   - Therefore, the exact set of trials used can differ across neurons
     (this is unavoidable unless you enforce a global intersection of valid trials).

2) Coding axes (TDR-style)
   - Let μ(face_high), μ(object_high), μ(face_low), μ(object_low) be the
     population mean vectors (length = n_neurons) for each condition.
   - State axis:
       ((face_high - face_low) + (object_high - object_low)) / 2
   - Content axis:
       ((face_high - object_high) + (face_low - object_low)) / 2
   - Both axes are normalized to unit length.

3) Orthogonality metric
   - Principal angle between the two 1D subspaces spanned by the axes:
       angle = arccos( |u·v| )  in degrees

Outputs
-------
- observed_angle_deg
- angles_perm (permutation distribution)
"""

import numpy as np
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


COND_NAMES = ["face_high", "object_high", "face_low", "object_low"]
COND_IDX = {name: i for i, name in enumerate(COND_NAMES)}


def _sample_condition_mean_per_neuron(fr_data, n_per_condition=10, random_state=0):
    """
    Compute condition mean vectors with trial balance per neuron.

    Parameters
    ----------
    fr_data : array, shape (n_neurons, 4, n_trials)
    n_per_condition : int
        Number of trials sampled per condition per neuron.
    random_state : int

    Returns
    -------
    X : array, shape (4, n_neurons)
        Condition mean population vectors in the order of COND_NAMES.
    """
    rng = np.random.RandomState(random_state)
    n_neurons, n_cond, n_trials = fr_data.shape
    if n_cond != 4:
        raise ValueError(f"Expected 4 conditions, got {n_cond}")

    X = np.full((4, n_neurons), np.nan)

    for neuron in range(n_neurons):
        for cond in range(4):
            y = fr_data[neuron, cond, :]
            valid = np.where(~np.isnan(y))[0]

            if valid.size < n_per_condition:
                raise ValueError(
                    f"Neuron {neuron}, condition {cond} has only {valid.size} valid trials; "
                    f"need at least n_per_condition={n_per_condition}."
                )

            idx = rng.choice(valid, size=n_per_condition, replace=False)
            X[cond, neuron] = np.mean(y[idx])

    return X


def _define_state_content_axes(X_cond_by_neuron):
    """
    X_cond_by_neuron: shape (4, n_neurons), rows are condition mean vectors.

    Returns
    -------
    state_axis, content_axis : arrays, shape (n_neurons,)
    """
    face_high = X_cond_by_neuron[COND_IDX["face_high"]]
    object_high = X_cond_by_neuron[COND_IDX["object_high"]]
    face_low = X_cond_by_neuron[COND_IDX["face_low"]]
    object_low = X_cond_by_neuron[COND_IDX["object_low"]]

    state_axis = ((face_high - face_low) + (object_high - object_low)) / 2.0
    content_axis = ((face_high - object_high) + (face_low - object_low)) / 2.0

    # normalize
    state_norm = np.linalg.norm(state_axis)
    content_norm = np.linalg.norm(content_axis)
    if state_norm == 0 or content_norm == 0:
        raise ValueError("One of the axes has zero norm (cannot normalize).")

    state_axis = state_axis / state_norm
    content_axis = content_axis / content_norm
    return state_axis, content_axis


def _angle_deg(u, v):
    """Principal angle between 1D subspaces spanned by u and v, in degrees."""
    ang = subspace_angles(u.reshape(-1, 1), v.reshape(-1, 1))[0]
    return float(np.degrees(ang))


def orthogonality_analysis_between_state_content(
    fr_data,
    n_per_condition=10,
    n_perms=1000,
    random_state=0,
    do_pca_plot=True,
    pca_dims=2,
):
    """
    Main API.
    """
    # Step 1: balanced condition means
    X = _sample_condition_mean_per_neuron(
        fr_data, n_per_condition=n_per_condition, random_state=random_state
    )  # shape (4, n_neurons)

    # Step 2: axes + observed angle
    state_axis, content_axis = _define_state_content_axes(X)
    observed_angle = _angle_deg(state_axis, content_axis)

    # Step 3: permutation (shuffle condition identity per neuron)
    rng = np.random.RandomState(random_state + 1)
    angles_perm = []

    for _ in range(n_perms):
        Xp = X.copy()  # (4, n_neurons)
        for neuron in range(Xp.shape[1]):
            perm = rng.permutation(4)
            Xp[:, neuron] = Xp[perm, neuron]
        try:
            s_axis, c_axis = _define_state_content_axes(Xp)
            angles_perm.append(_angle_deg(s_axis, c_axis))
        except Exception:
            # skip degenerate draws
            continue

    angles_perm = np.array(angles_perm, dtype=float)

    out = {
        "observed_angle_deg": observed_angle,
        "angles_perm": angles_perm,
        "X_condition_means": X,  # (4, n_neurons)
        "state_axis": state_axis,
        "content_axis": content_axis,
    }

    return out



# =========================
# Example usage (your data)
# =========================
# fr_data should be one region’s tensor after your preprocessing, e.g.:
# fr_data = sortArraPostDmpfc   # shape (n_neurons, 4, n_trials)

# result = orthogonality_analysis_between_state_content(
#     fr_data,
#     n_per_condition=10,
#     n_perms=1000,
#     random_state=0,
#     do_pca_plot=True
# )
# print("Observed angle:", result["observed_angle_deg"])
# print("p_left:", result["p_left"], "p_right:", result["p_right"])
# plot_orthogonality_results(result, title="dmPFC")
