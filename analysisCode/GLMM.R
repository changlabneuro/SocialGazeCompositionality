# ======================================================================
# GLMM ANALYSIS NOTE
# ======================================================================
# This script implements a logistic generalized linear mixed-effects model
# (GLMM) to quantify how M1 social gaze primitives predict M2 social gaze
# behavior on a trial-by-trial basis.
#
# Key analysis details
# --------------------
# 1) Response variable
#    - M2_social_gaze is a binary outcome indicating whether M2 produced
#      a social gaze response following M1’s gaze event.
#    - A binomial family with a logit link is used.
#
# 2) Fixed effects
#    - M1_state, M1_content, and M1_duration are modeled as categorical
#      predictors with a full three-way interaction:
#        M1_state × M1_content × M1_duration
#
# 3) Random effects
#    - Random intercepts are included for:
#        (1 | Days), (1 | M1_name), (1 | M2_name)
#    - This accounts for repeated measures and individual variability.
#
# 4) Inference
#    - Fixed effects are evaluated using Type III Wald χ² tests.
#    - Effect sizes are reported as log-odds and marginal predicted
#      probabilities (via emmeans).
#
# 5) Scope
#    - This GLMM models behavioral coupling only.
#    - It does not involve neural decoding, RSA, or dimensionality
#      reduction analyses.
# ======================================================================

library(lme4)
library(car)
library(emmeans)
library(R.matlab)
library(broom.mixed)



# ==========================
# Core GLMM analysis
# ==========================

library(lme4)
library(car)
library(emmeans)
library(R.matlab)
library(broom.mixed)

# --------------------------
# Load data
# --------------------------
mat_data <- readMat("reOrgaMatrM1M2.mat")
df <- as.data.frame(mat_data$reOrgaMatrM1M2)

colnames(df) <- c(
  "M2_social_gaze",
  "M1_state",
  "M1_content",
  "M1_duration",
  "Days",
  "M1_name",
  "M2_name"
)

df$M2_social_gaze <- as.numeric(df$M2_social_gaze)
df$M1_state <- factor(df$M1_state)
df$M1_content <- factor(df$M1_content)
df$M1_duration <- factor(df$M1_duration)
df$Days <- factor(df$Days)
df$M1_name <- factor(df$M1_name)
df$M2_name <- factor(df$M2_name)

# --------------------------
# Fit logistic GLMM
# --------------------------
model <- glmer(
  M2_social_gaze ~ M1_state * M1_content * M1_duration +
    (1 | Days) + (1 | M1_name) + (1 | M2_name),
  data = df,
  family = binomial(link = "logit")
)

# --------------------------
# Fixed effects inference
# --------------------------
summary(model)
Anova(model, type = "III")

# --------------------------
# Estimated marginal means
# --------------------------
emm_state <- emmeans(model, ~ M1_state, type = "response")
emm_content <- emmeans(model, ~ M1_content, type = "response")
emm_duration <- emmeans(model, ~ M1_duration, type = "response")

emm_state_content <- emmeans(model, ~ M1_state * M1_content, type = "response")
emm_content_duration <- emmeans(model, ~ M1_content * M1_duration, type = "response")

# --------------------------
# Extract numerical outputs
# --------------------------
fixed_effects <- tidy(model, effects = "fixed", conf.int = TRUE)

list(
  fixed_effects = fixed_effects,
  emm_state = summary(emm_state),
  emm_content = summary(emm_content),
  emm_duration = summary(emm_duration),
  emm_state_content = summary(emm_state_content),
  emm_content_duration = summary(emm_content_duration)
)
