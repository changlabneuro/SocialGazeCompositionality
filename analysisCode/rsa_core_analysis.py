#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RSA / GLM ANALYSIS NOTE
======================

This script implements a representational similarity analysis (RSA) followed by
a multiple linear regression (GLM-RSA) and partial-correlation analysis to
quantify how neural representational structure relates to hypothesized social
primitives (state, content, duration).

Key analysis details and assumptions
------------------------------------

1) Neural representation
   - Neural activity is first averaged across gaze events within each behavioral
     condition (8 total conditions, reflecting combinations of state, content,
     and duration).
   - For each brain region and time window, a neural representational
     dissimilarity matrix (RDM) is computed using Euclidean distance between
     condition-averaged population activity vectors.

2) Scaling of neural RDMs
   - The neural RDM is min–max normalized to the range [0, 1] using `scale_01`
     *before* any downstream analyses.
   - This normalization is applied uniformly and affects:
       (a) visualization-oriented analyses (e.g., MDS, if used elsewhere), and
       (b) inferential analyses, including GLM-based RSA and partial correlations.
   - As a result, all regression coefficients reflect relationships between
     *relative representational geometry* rather than absolute distance scale.

3) Vectorization of RDMs (upper-triangle extraction)
   - All RDMs (neural and hypothesis RDMs) are symmetric matrices with zeros on
     the diagonal (this is diffent from the visualization of RDMs in Fig. 2).
   - Only the upper triangle of each RDM (excluding the diagonal) is used for
     subsequent analyses.
   - This step removes redundant information from the lower triangle and
     excludes non-informative self-comparisons.
   - The function `upper_triangle(mat)` extracts all unique condition-pair
     dissimilarities (i < j) and returns them as a 1D vector.

   - Importantly, the analytical RDMs used here are independent of the RDM
     visualization shown in Fig. 2.
   - In Fig. 2A and C, RDMs are displayed with the row order inverted (top–bottom
     flipped) for visualization purposes only.
   - This vertical inversion does not change any pairwise dissimilarity values
     and does not affect the construction, vectorization, or statistical
     analysis of the RDMs.

   - Neural and hypothesis RDMs are vectorized using the *same indexing scheme*,
     ensuring element-wise correspondence between condition pairs.
   - This vectorization is a data-formatting step required for RSA-based
     regression and correlation analyses; it does not involve dimensionality
     reduction (e.g., MDS) or model fitting by itself.

4) Hypothesis RDMs
   - State, content, and duration hypothesis RDMs are loaded directly and are
     not rescaled within this script.
   - Their upper-triangle vectors serve as predictors in the GLM and partial
     correlation analyses.

5) GLM-based RSA
   - A multiple linear regression model is fit:
         neural ~ state + content + duration
   - The dependent variable (`neural`) corresponds to the vectorized, scaled
     neural RDM.
   - Regression coefficients quantify the unique contribution of each social
     primitive to neural representational structure while controlling for the
     others.

6) Partial correlation analysis
   - Partial correlations are computed between the neural RDM and each hypothesis
     RDM while regressing out the remaining primitives.
   - These analyses provide a complementary, model-agnostic assessment of unique
     associations between neural geometry and each social variable.

"""

import numpy as np
import pandas as pd
import pickle as pkl
import copy
from scipy.spatial.distance import euclidean
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import pearsonr
import pingouin as pg
import random
import statsmodels.formula.api as smf

# --------------------------
# Utility functions
# --------------------------
def scale_01(mat):
    scaler = MinMaxScaler()
    return scaler.fit_transform(mat)
# --------------------------
# Load hypothesis RDMs
# --------------------------
hypo = pkl.load(open("hypoRDM.pickle", "rb"))
stateRDM = hypo["stateRDM"]
contentRDM = hypo["contentRDM"]
durationRDM = hypo["durationRDM"]

# --------------------------
# Load neural activity
# --------------------------
data = pkl.load(open("duraStateBehaNeurSingleMonkey_mini_block_labeled_data.pickle", "rb"))
averActi = data["averAvtiSociPost"]
regions = data["regions"]
conditions = data["sponBehaStatSoci"][:, [3, 4]]  # state, duration

# --------------------------
# Construct condition-averaged activity
# --------------------------
def build_condition_matrix(activity, labels):
    cond_mat = np.full((activity.shape[1], 8), np.nan)
    for i in range(8):
        idx = np.where(labels[:, 0] == (i // 4))[0]
        cond_mat[:, i] = np.nanmean(activity[idx, :], axis=0)
    return cond_mat.T

X = build_condition_matrix(averActi, conditions)

# --------------------------
# Neural RDM
# --------------------------
neuralRDM = np.zeros((8, 8))
for i in range(8):
    for j in range(8):
        neuralRDM[i, j] = euclidean(X[i], X[j])

neuralRDM = scale_01(neuralRDM)

# --------------------------
# Vectorize RDMs
# --------------------------
def upper_triangle(mat):
    return np.array([mat[i, j] for i in range(8) for j in range(8) if i + j < 7])

Y = upper_triangle(neuralRDM)
design = pd.DataFrame({
    "state": upper_triangle(stateRDM),
    "content": upper_triangle(contentRDM),
    "duration": upper_triangle(durationRDM),
    "neural": Y
})

# --------------------------
# GLM RSA
# --------------------------
model = smf.ols("neural ~ state + content + duration", data=design).fit()

# --------------------------
# Partial correlations
# --------------------------
partial = {
    k: pg.partial_corr(
        data=design,
        x=k,
        y="neural",
        covar=[c for c in ["state", "content", "duration"] if c != k]
    )
    for k in ["state", "content", "duration"]
}
