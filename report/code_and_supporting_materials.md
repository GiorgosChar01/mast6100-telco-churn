---
title: "Code and Supporting Materials"
subtitle: "MAST6100 Individual Project — Telco Customer Churn"
author: "Giorgos Charalampous"
date: "14 December 2026"
---

> **Note for the marker.** The Moodle submission box for this assessment accepts only document formats (PDF, DOCX, PPTX and similar), so the `.zip` archive was rejected. This PDF is an audit copy of the same code and supporting materials that are in the public GitHub repository:
>
> **https://github.com/GiorgosChar01/mast6100-telco-churn**
>
> The repository contains the complete runnable pipeline, the raw data, the report source and the slide source. This document contains the README, the data documentation, all analysis scripts, the key result tables and the recorded R/package versions.


# 1. Project README

# MAST6100 Individual Mini Project — Telco Customer Churn

**Author:** Giorgos Charalampous  
**Module:** MAST6100 Machine Learning and Deep Learning with R  
**GitHub:** https://github.com/GiorgosChar01/mast6100-telco-churn

## Research question

Can customer account and service characteristics predict churn, and how do a
logistic GLM, LDA, random forest, gradient boosting, a support vector machine and
a deep neural network compare in discrimination, calibration and
interpretability on customers not used for fitting?

## Key findings

- 7,043 customers, 19 predictors, 26.5% churn.
- Gradient boosting: test AUC **0.853** (95% CI 0.836–0.870), PR-AUC **0.674**,
  Brier **0.132**.
- Spline GLM: AUC **0.852**; statistically indistinguishable from boosting
  (DeLong p = 0.43).
- Linear GLM: AUC **0.847**.
- Deep neural network: AUC **0.842**, below the linear GLM (p = 0.010).
- LDA 0.837; SVM 0.835.
- Drivers: tenure, contract type, fibre-optic internet, electronic-check
  payment, monthly charges, online security and tech support.
- Recommendation: deploy a calibrated GLM or gradient-boosting score, choose the
  threshold from the retention budget, and monitor calibration/drift. Deep
  learning is not justified at this sample size.

## Repository contents

| Path | Contents |
|---|---|
| `data/Telco-Customer-Churn.csv` | Raw public dataset (IBM/Kaggle). |
| `data/README.md` | Source, shape, target, missingness and citation. |
| `code/01_data_prep.R` | Cleaning, stratified split, imputation, design matrices. |
| `code/02_eda.R` | EDA tables and figures. |
| `code/03_models.R` | GLM, LDA, random forest, GBM, SVM and deep neural network. |
| `code/03b_spline_glm.R` | Spline GLM (relaxes the linearity assumption). |
| `code/04_diagnostics.R` | Linearity test, VIF, Hosmer–Lemeshow, DeLong. |
| `code/05_interpretation.R` | Partial dependence and GLM odds-ratio plot. |
| `code/run_all.R` | Runs the complete pipeline. |
| `figures/` | Figures used in the report and slides. |
| `tables/` | Model results, tuning, importance and diagnostics. |
| `report/report.pdf` | Final 9-page report. |
| `report/report.md`, `report.css` | Report source and print styles. |
| `slides/slides.pdf` | Five-slide deck. |
| `slides/slides.html` | Slide source. |
| `output/` | Intermediate fits and generated outputs (large `.rds` files ignored by Git). |

## Requirements

R 4.5.2 was used. Required packages:

```r
install.packages(c(
  "caret", "dplyr", "tidyr", "ggplot2", "scales", "pROC", "PRROC",
  "ranger", "gbm", "e1071", "deepnet", "MASS", "broom", "car", "gridExtra"
))
```

`deepnet` provides the two-hidden-layer neural network; `ranger` the random
forest; `gbm` gradient boosting; `e1071` the SVM; `pROC`/`PRROC` the ROC and
precision–recall metrics.

## Reproduce

From the project root:

```r
source("code/run_all.R")
```

or run the scripts in order:

```text
Rscript code/01_data_prep.R
Rscript code/02_eda.R
Rscript code/03_models.R
Rscript code/03b_spline_glm.R
Rscript code/04_diagnostics.R
Rscript code/05_interpretation.R
```

The full model run can take 20–40 minutes because the SVM grid and GBM
cross-validation are fitted inside the script. All random operations use seed
`6100`.

## Report and slides

- `report/report.pdf` — 9-page individual report.
- `slides/slides.pdf` — 5-slide summary deck.
- The report includes the GitHub URL, dataset exposition, mathematical
  foundations, assumptions, model comparison, calibration, limitations and
  reproducibility details.

## Data citation

IBM (2019). *Telco Customer Churn* [Data set]. IBM GitHub repository.
https://github.com/IBM/telco-customer-churn-on-icp4d

The dataset is public and commonly used for churn modelling; it contains no
personal names or contact details, only an arbitrary customer ID (removed before
modelling).


# 2. Data documentation

# Data

## Source

- **Dataset:** IBM Telco Customer Churn
- **Public copies:** IBM GitHub repository and Kaggle
- **URL used:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Accessed:** 9 December 2026
- **Citation:** IBM (2019). Telco Customer Churn [Data set]. IBM GitHub repository.

## Shape and variables

- 7,043 rows, one per customer.
- 21 columns: `customerID`, 19 predictors, and the binary target `Churn` (Yes/No).
- Numeric predictors: `tenure`, `MonthlyCharges`, `TotalCharges`.
- Categorical predictors: gender, SeniorCitizen, Partner, Dependents, PhoneService,
  MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
  TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling,
  PaymentMethod.
- `customerID` is an arbitrary key and is removed before modelling.

## Quality

- Target balance: 1,869 churn (26.5%) and 5,174 non-churn (73.5%).
- 22 duplicate rows after removing `customerID`; they are retained because there is no stable customer key to distinguish repeated customers from different customers with identical values.
- 11 blank `TotalCharges` cells (0.16%). They are converted to `NA` and imputed
  with the **training-set median** after the split; the same value is used in the
  test set.
- Service levels "No internet service" and "No phone service" are recoded to
  "No" to remove structural dummy-variable dependencies.

## Ethics and limitations

The data are observational and supplied for analytics education. They contain no
names, addresses or payment details. The sample is from one telecommunications
provider and is not a probability sample of all customers; results should not be
generalised without external validation. No causal claims are made.


# 3. Analysis code


## `code/01_data_prep.R`

*Data preparation, cleaning, split and design matrices.*

~~~r
################################################################################
# 01_data_prep.R
# MAST6100 Individual Mini Project: Telco Customer Churn
#
# Purpose:
#   Read the raw IBM/Kaggle Telco Customer Churn data, check data quality,
#   define the binary target, create a stratified training/test split, impute
#   the small number of missing TotalCharges values using the TRAINING median,
#   and build the numeric design matrices used by the models.
#
# Input:
#   data/Telco-Customer-Churn.csv
#
# Output:
#   output/train.rds, output/test.rds
#   output/data_quality.csv, output/data_dictionary.csv
#   output/model_matrix_train.rds, output/model_matrix_test.rds
#   output/preprocess_range.rds
#
# Run from the project root:
#   Rscript code/01_data_prep.R
################################################################################

suppressPackageStartupMessages({
  library(caret)
  library(dplyr)
  library(readr)
})

set.seed(6100)

dir.create("output", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("tables", showWarnings = FALSE)

# ---------------------------------------------------------------------------
# 1. Read the data
# ---------------------------------------------------------------------------
# The file is the public IBM Telco Customer Churn dataset. It has 7,043 rows
# and 21 columns: one customer ID, 19 predictors, and the target Churn.
raw <- read_csv(
  "data/Telco-Customer-Churn.csv",
  na = c("", "NA"),
  show_col_types = FALSE
)

# ---------------------------------------------------------------------------
# 2. Data quality checks
# ---------------------------------------------------------------------------
quality <- data.frame(
  check = c("Rows", "Columns", "Duplicate rows (excluding ID)",
            "Rows with any missing value", "Missing values in TotalCharges",
            "Missing values in other columns"),
  value = c(
    nrow(raw),
    ncol(raw),
    sum(duplicated(raw[, setdiff(names(raw), "customerID")])),
    sum(!complete.cases(raw)),
    sum(is.na(raw$TotalCharges)),
    sum(is.na(raw[, setdiff(names(raw), c("customerID", "TotalCharges"))]))
  )
)
write.csv(quality, "output/data_quality.csv", row.names = FALSE)

# A compact data dictionary for the report and repository.
data_dictionary <- data.frame(
  variable = names(raw),
  type = c("ID", rep("predictor", ncol(raw) - 2), "target"),
  description = c(
    "Unique customer identifier (not used as a predictor)",
    "Female / Male",
    "Senior citizen: 0 = no, 1 = yes",
    "Has a partner: Yes / No",
    "Has dependents: Yes / No",
    "Months with the company (0-72)",
    "Has phone service: Yes / No",
    "Multiple lines: Yes / No / No phone service",
    "Internet service: DSL / Fiber optic / No",
    "Online security: Yes / No / No internet service",
    "Online backup: Yes / No / No internet service",
    "Device protection: Yes / No / No internet service",
    "Tech support: Yes / No / No internet service",
    "Streaming TV: Yes / No / No internet service",
    "Streaming movies: Yes / No / No internet service",
    "Contract: Month-to-month / One year / Two year",
    "Paperless billing: Yes / No",
    "Payment method: Electronic check / Mailed check / Bank transfer / Credit card",
    "Monthly charges in dollars",
    "Total charges in dollars (11 blank values in the raw file)",
    "Churn: Yes / No (the classification target)"
  ),
  stringsAsFactors = FALSE
)
write.csv(data_dictionary, "output/data_dictionary.csv", row.names = FALSE)

# ---------------------------------------------------------------------------
# 3. Cleaning and variable types
# ---------------------------------------------------------------------------
# TotalCharges is read as character in the raw CSV because 11 cells are blank.
# Convert it to numeric; those 11 values become NA and are imputed after the
# split, using the training median only (no information leakage from test).
dat <- raw %>%
  mutate(
    TotalCharges = suppressWarnings(as.numeric(TotalCharges)),
    SeniorCitizen = factor(SeniorCitizen, levels = c(0, 1), labels = c("No", "Yes")),
    Churn = factor(Churn, levels = c("No", "Yes")),
    customerID = NULL
  ) %>%
  # Recode the structural "No internet service" / "No phone service" levels to
  # "No". They mean the customer does not have the service, and keeping them as
  # separate levels creates exact linear dependencies among the dummy variables
  # (and therefore unstable regression coefficients / VIFs). This recoding
  # makes the service variables binary and easier to interpret.
  mutate(
    MultipleLines = factor(ifelse(MultipleLines == "No phone service", "No", MultipleLines),
                           levels = c("No", "Yes")),
    across(
      c(OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
        StreamingTV, StreamingMovies),
      ~ factor(ifelse(.x == "No internet service", "No", .x),
               levels = c("No", "Yes"))
    )
  )

# Check that the target and the categorical values are valid.
stopifnot(all(dat$Churn %in% c("No", "Yes")))
stopifnot(all(dat$SeniorCitizen %in% c("No", "Yes")))

# ---------------------------------------------------------------------------
# 4. Stratified training/test split
# ---------------------------------------------------------------------------
# createDataPartition samples within each Churn class, so the churn rate is
# almost identical in the two sets. A 70/30 split leaves 2,113 customers for
# honest out-of-sample evaluation.
set.seed(6100)
train_index <- createDataPartition(dat$Churn, p = 0.70, list = FALSE)
train <- dat[train_index, ]
test  <- dat[-train_index, ]

# Impute the 11 missing TotalCharges values with the TRAINING median. The same
# value is used in the test set. This is a complete-case/median strategy; it is
# appropriate because the missing fraction is only 0.16%.
total_median <- median(train$TotalCharges, na.rm = TRUE)
train$TotalCharges[is.na(train$TotalCharges)] <- total_median
test$TotalCharges[is.na(test$TotalCharges)]   <- total_median

# Save the split and a short summary.
saveRDS(train, "output/train.rds")
saveRDS(test,  "output/test.rds")

split_summary <- data.frame(
  set = c("Training", "Test"),
  n = c(nrow(train), nrow(test)),
  churn = c(sum(train$Churn == "Yes"), sum(test$Churn == "Yes")),
  churn_rate = c(mean(train$Churn == "Yes"), mean(test$Churn == "Yes"))
)
write.csv(split_summary, "output/split_summary.csv", row.names = FALSE)
cat("\nSplit summary:\n"); print(split_summary)

# ---------------------------------------------------------------------------
# 5. Numeric design matrix for models that need numbers
# ---------------------------------------------------------------------------
# The formula models (GLM, LDA, random forest) can use the factor data frame
# directly. GBM, SVM and the neural network need a numeric matrix, so we create
# dummy variables with caret::dummyVars(). fullRank = TRUE drops one reference
# level per factor, avoiding exact collinearity with an intercept.
predictors <- setdiff(names(train), "Churn")

dummy <- dummyVars(~ ., data = train[, predictors], fullRank = TRUE)
X_train <- predict(dummy, newdata = train[, predictors])
X_test  <- predict(dummy, newdata = test[, predictors])

# Ensure the test matrix has exactly the training columns and order.
X_test <- X_test[, colnames(X_train), drop = FALSE]
stopifnot(identical(colnames(X_train), colnames(X_test)))

# Range-scale the matrix to [0, 1] for the neural network. The SVM gets its own
# centre/scale transformation below; tree models use the unscaled matrix.
range_prep <- preProcess(X_train, method = "range")
X_train_range <- predict(range_prep, X_train)
X_test_range  <- predict(range_prep, X_test)

saveRDS(X_train, "output/model_matrix_train.rds")
saveRDS(X_test,  "output/model_matrix_test.rds")
saveRDS(range_prep, "output/preprocess_range.rds")
saveRDS(X_train_range, "output/model_matrix_train_range.rds")
saveRDS(X_test_range,  "output/model_matrix_test_range.rds")

cat("Design matrix dimensions:", nrow(X_train), "x", ncol(X_train), "\n")
cat("Data preparation complete.\n")

~~~


## `code/02_eda.R`

*Exploratory data analysis and figures.*

~~~r
################################################################################
# 02_eda.R
# Exploratory data analysis for the Telco churn project.
# Run after 01_data_prep.R, from the project root:
#   Rscript code/02_eda.R
################################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(scales)
  library(gridExtra)
})

train <- readRDS("output/train.rds")
test  <- readRDS("output/test.rds")
dat   <- bind_rows(train %>% mutate(set = "Training"),
                   test  %>% mutate(set = "Test"))

dir.create("figures", showWarnings = FALSE)
dir.create("tables",  showWarnings = FALSE)

theme_set(theme_minimal(base_size = 11))

# ---------------------------------------------------------------------------
# 1. Class balance
# ---------------------------------------------------------------------------
class_balance <- dat %>%
  count(Churn) %>%
  mutate(proportion = n / sum(n))

p_class <- ggplot(class_balance, aes(x = Churn, y = n, fill = Churn)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label = sprintf("%d (%.1f%%)", n, 100 * proportion)),
            vjust = -0.4, size = 4) +
  scale_fill_manual(values = c("No" = "grey70", "Yes" = "darkorange")) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Class balance: churn is the minority outcome",
       x = "Churn", y = "Customers") +
  theme(panel.grid.major.x = element_blank())
ggsave("figures/class_balance.png", p_class, width = 7, height = 4.2, dpi = 300)

# ---------------------------------------------------------------------------
# 2. Churn rate by categorical variables
# ---------------------------------------------------------------------------
cat_vars <- c("gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
              "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaperlessBilling", "PaymentMethod")

cat_rates <- bind_rows(lapply(cat_vars, function(v) {
  dat %>%
    group_by(level = .data[[v]]) %>%
    summarise(n = n(), churn_rate = mean(Churn == "Yes"), .groups = "drop") %>%
    mutate(variable = v)
})) %>%
  select(variable, level, n, churn_rate)

write.csv(cat_rates, "tables/churn_rates_by_category.csv", row.names = FALSE)

plot_cat <- function(v, title) {
  d <- dat %>% group_by(level = .data[[v]]) %>%
    summarise(n = n(), churn_rate = mean(Churn == "Yes"), .groups = "drop")
  ggplot(d, aes(x = level, y = churn_rate)) +
    geom_col(fill = "steelblue", width = 0.65) +
    geom_text(aes(label = percent(churn_rate, accuracy = 0.1)),
              vjust = -0.4, size = 3.5) +
    scale_y_continuous(labels = percent_format(accuracy = 1),
                       expand = expansion(mult = c(0, 0.12))) +
    labs(title = title, x = NULL, y = "Churn rate") +
    theme(panel.grid.major.x = element_blank(),
          axis.text.x = element_text(angle = 20, hjust = 1))
}

p_contract <- plot_cat("Contract", "Churn rate by contract type")
p_internet <- plot_cat("InternetService", "Churn rate by internet service")
p_payment  <- plot_cat("PaymentMethod", "Churn rate by payment method")
p_tenure_service <- plot_cat("TechSupport", "Churn rate by tech support")

ggsave("figures/churn_by_contract.png", p_contract, width = 7, height = 4.2, dpi = 300)
ggsave("figures/churn_by_internet.png", p_internet, width = 7, height = 4.2, dpi = 300)
ggsave("figures/churn_by_payment.png", p_payment, width = 7, height = 4.2, dpi = 300)
ggsave("figures/churn_by_techsupport.png", p_tenure_service, width = 7, height = 4.2, dpi = 300)

# ---------------------------------------------------------------------------
# 3. Churn rate by tenure band
# ---------------------------------------------------------------------------
tenure_rates <- dat %>%
  mutate(tenure_band = cut(tenure, breaks = c(-Inf, 6, 12, 24, 36, 48, 60, Inf),
                           labels = c("0-6", "7-12", "13-24", "25-36",
                                      "37-48", "49-60", "61+"))) %>%
  group_by(tenure_band) %>%
  summarise(n = n(), churn_rate = mean(Churn == "Yes"), .groups = "drop")

p_tenure <- ggplot(tenure_rates, aes(x = tenure_band, y = churn_rate)) +
  geom_col(fill = "steelblue", width = 0.65) +
  geom_text(aes(label = percent(churn_rate, accuracy = 0.1)),
            vjust = -0.4, size = 3.5) +
  scale_y_continuous(labels = percent_format(accuracy = 1),
                     expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Churn rate by tenure band", x = "Tenure (months)",
       y = "Churn rate") +
  theme(panel.grid.major.x = element_blank())
ggsave("figures/churn_by_tenure.png", p_tenure, width = 7, height = 4.2, dpi = 300)
write.csv(tenure_rates, "tables/churn_rates_by_tenure.csv", row.names = FALSE)

# ---------------------------------------------------------------------------
# 4. Numeric variables by churn
# ---------------------------------------------------------------------------
num_summary <- bind_rows(lapply(c("tenure", "MonthlyCharges", "TotalCharges"), function(v) {
  dat %>%
    group_by(Churn) %>%
    summarise(variable = v, n = n(), mean = mean(.data[[v]], na.rm = TRUE),
              sd = sd(.data[[v]], na.rm = TRUE),
              median = median(.data[[v]], na.rm = TRUE),
              .groups = "drop")
}))
write.csv(num_summary, "tables/numeric_summary_by_churn.csv", row.names = FALSE)

p1 <- ggplot(dat, aes(x = Churn, y = tenure, fill = Churn)) +
  geom_boxplot(width = 0.5, outlier.alpha = 0.2, show.legend = FALSE) +
  scale_fill_manual(values = c("No" = "grey70", "Yes" = "darkorange")) +
  labs(title = "Tenure", x = "Churn", y = "Months") +
  theme(panel.grid.major.x = element_blank())

p2 <- ggplot(dat, aes(x = Churn, y = MonthlyCharges, fill = Churn)) +
  geom_boxplot(width = 0.5, outlier.alpha = 0.2, show.legend = FALSE) +
  scale_fill_manual(values = c("No" = "grey70", "Yes" = "darkorange")) +
  labs(title = "Monthly charges", x = "Churn", y = "Dollars") +
  theme(panel.grid.major.x = element_blank())

p3 <- ggplot(dat, aes(x = Churn, y = TotalCharges, fill = Churn)) +
  geom_boxplot(width = 0.5, outlier.alpha = 0.2, show.legend = FALSE) +
  scale_fill_manual(values = c("No" = "grey70", "Yes" = "darkorange")) +
  labs(title = "Total charges", x = "Churn", y = "Dollars") +
  theme(panel.grid.major.x = element_blank())

p_num <- arrangeGrob(p1, p2, p3, nrow = 1)
ggsave("figures/numeric_by_churn.png", p_num, width = 10, height = 3.8, dpi = 300)

# ---------------------------------------------------------------------------
# 5. Correlation among numeric predictors
# ---------------------------------------------------------------------------
cor_mat <- cor(dat[, c("tenure", "MonthlyCharges", "TotalCharges")],
               use = "complete.obs")
write.csv(round(cor_mat, 3), "tables/numeric_correlations.csv")

cor_long <- as.data.frame(as.table(cor_mat))
p_cor <- ggplot(cor_long, aes(x = Var1, y = Var2, fill = Freq)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = sprintf("%.2f", Freq)), size = 4) +
  scale_fill_gradient2(low = "steelblue", mid = "white", high = "darkorange",
                       midpoint = 0, limits = c(-1, 1)) +
  labs(title = "Correlation among numeric predictors", x = NULL, y = NULL,
       fill = "r") +
  theme(panel.grid = element_blank())
ggsave("figures/numeric_correlations.png", p_cor, width = 6, height = 4.5, dpi = 300)

# ---------------------------------------------------------------------------
# 6. Missingness summary
# ---------------------------------------------------------------------------
missing <- data.frame(variable = names(dat), n_missing = colSums(is.na(dat)))
write.csv(missing, "tables/missing_values.csv", row.names = FALSE)

cat("EDA complete. Figures saved in figures/, tables in tables/.\n")

~~~


## `code/03_models.R`

*GLM, LDA, random forest, GBM, SVM and deep neural network.*

~~~r
################################################################################
# 03_models.R
# Fit the six classification models, tune where needed, evaluate on the held-out
# test set, and save tables/figures used in the report and slides.
#
# Models:
#   1. Logistic regression (GLM) - interpretable linear baseline.
#   2. Linear discriminant analysis (LDA) - generative linear classifier.
#   3. Random forest - bagged nonlinear trees.
#   4. Gradient boosting - boosted nonlinear trees.
#   5. Support vector machine (RBF) - maximum-margin kernel classifier.
#   6. Deep neural network - two hidden layers, trained by mini-batch backprop.
#
# Run after 01_data_prep.R, from the project root:
#   Rscript code/03_models.R
################################################################################

suppressPackageStartupMessages({
  library(caret)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(scales)
  library(pROC)
  library(PRROC)
  library(ranger)
  library(gbm)
  library(e1071)
  library(deepnet)
  library(MASS)
  library(broom)
})

set.seed(6100)
dir.create("output", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("tables",  showWarnings = FALSE)

train <- readRDS("output/train.rds")
test  <- readRDS("output/test.rds")
X_train <- readRDS("output/model_matrix_train.rds")
X_test  <- readRDS("output/model_matrix_test.rds")
X_train_range <- readRDS("output/model_matrix_train_range.rds")
X_test_range  <- readRDS("output/model_matrix_test_range.rds")

y_train <- factor(train$Churn, levels = c("No", "Yes"))
y_test  <- factor(test$Churn,  levels = c("No", "Yes"))

# Standardised matrix for the SVM.
pre_z <- preProcess(X_train, method = c("center", "scale"))
X_train_z <- predict(pre_z, X_train)
X_test_z  <- predict(pre_z, X_test)

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
pr_auc <- function(y, p) {
  y <- as.numeric(y == "Yes")
  PRROC::pr.curve(scores.class0 = p[y == 1],
                  scores.class1 = p[y == 0])$auc.integral
}

youden_cut <- function(y, p) {
  thresholds <- sort(unique(p))
  j <- vapply(thresholds, function(cut) {
    mean((p >= cut)[y == "Yes"]) + mean(!(p >= cut)[y == "No"]) - 1
  }, numeric(1))
  thresholds[which.max(j)]
}

binary_metrics <- function(y, p, cutoff) {
  pred <- factor(ifelse(p >= cutoff, "Yes", "No"), levels = c("No", "Yes"))
  cm <- table(Predicted = pred, Actual = y)
  tn <- cm["No", "No"]; fp <- cm["Yes", "No"]
  fn <- cm["No", "Yes"]; tp <- cm["Yes", "Yes"]
  data.frame(
    accuracy = (tp + tn) / sum(cm),
    sensitivity = tp / (tp + fn),
    specificity = tn / (tn + fp),
    precision = if ((tp + fp) > 0) tp / (tp + fp) else NA_real_,
    npv = if ((tn + fn) > 0) tn / (tn + fn) else NA_real_,
    f1 = if ((2 * tp + fp + fn) > 0) 2 * tp / (2 * tp + fp + fn) else NA_real_,
    stringsAsFactors = FALSE
  )
}

calibration <- function(y, p) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  fit <- glm(as.numeric(y == "Yes") ~ qlogis(p), family = binomial)
  c(slope = unname(coef(fit)[2]), intercept = unname(coef(fit)[1]))
}

# ---------------------------------------------------------------------------
# 1. Logistic regression (GLM)
# ---------------------------------------------------------------------------
cat("Fitting GLM...\n")
glm_fit <- glm(Churn ~ ., data = train, family = binomial)
p_glm    <- predict(glm_fit, test,  type = "response")
p_glm_tr <- predict(glm_fit, train, type = "response")

# ---------------------------------------------------------------------------
# 2. Linear discriminant analysis (LDA)
# ---------------------------------------------------------------------------
cat("Fitting LDA...\n")
# Remove exact linear combinations from the dummy matrix; otherwise lda() warns
# that variables are collinear. We keep the same retained columns in test.
lc <- findLinearCombos(X_train)
drop_cols <- if (length(lc$remove) == 0) integer(0) else lc$remove
X_train_lda <- if (length(drop_cols)) X_train[, -drop_cols, drop = FALSE] else X_train
X_test_lda  <- if (length(drop_cols)) X_test[,  -drop_cols, drop = FALSE] else X_test
lda_fit <- lda(X_train_lda, grouping = train$Churn)
p_lda    <- predict(lda_fit, X_test_lda)$posterior[, "Yes"]
p_lda_tr <- predict(lda_fit, X_train_lda)$posterior[, "Yes"]

# ---------------------------------------------------------------------------
# 3. Random forest (tune mtry by OOB AUC)
# ---------------------------------------------------------------------------
cat("Fitting random forest...\n")
rf_grid <- c(2, 4, 6, 8, 10)
rf_list <- lapply(rf_grid, function(m) {
  ranger(Churn ~ ., data = train, probability = TRUE, num.trees = 500,
         mtry = m, min.node.size = 10, importance = "permutation",
         seed = 6100, num.threads = 4)
})
rf_oob <- vapply(rf_list, function(f) {
  as.numeric(pROC::auc(pROC::roc(train$Churn, f$predictions[, "Yes"],
                                 levels = c("No", "Yes"), direction = "<",
                                 quiet = TRUE)))
}, numeric(1))
rf_tune <- data.frame(mtry = rf_grid, oob_auc = rf_oob)
rf_best <- rf_list[[which.max(rf_oob)]]
p_rf    <- predict(rf_best, test)$predictions[, "Yes"]
# Use OOB probabilities on the training set for the Youden threshold. In-sample
# fitted probabilities are over-optimistic for a flexible model such as a forest.
p_rf_tr <- rf_best$predictions[, "Yes"]

# ---------------------------------------------------------------------------
# 4. Gradient boosting (5-fold CV for number of trees)
# ---------------------------------------------------------------------------
cat("Fitting gradient boosting...\n")
gbm_data <- data.frame(ChurnYes = as.numeric(train$Churn == "Yes"), X_train,
                       check.names = TRUE)
gbm_test <- data.frame(X_test, check.names = TRUE)
gbm_fit <- gbm(
  ChurnYes ~ ., data = gbm_data,
  distribution = "bernoulli", n.trees = 2000, interaction.depth = 3,
  shrinkage = 0.01, n.minobsinnode = 20, bag.fraction = 0.5,
  cv.folds = 5, verbose = FALSE
)
best_iter <- gbm.perf(gbm_fit, method = "cv", plot.it = FALSE)
p_gbm    <- predict(gbm_fit, newdata = gbm_test, n.trees = best_iter, type = "response")
# cv.fitted contains the cross-validated linear predictor (log-odds) for each
# training customer. Convert it to a probability and use it for the threshold;
# this avoids choosing the cutoff on overfitted in-sample predictions.
p_gbm_tr <- plogis(gbm_fit$cv.fitted)

# ---------------------------------------------------------------------------
# 5. Support vector machine (manual 5-fold CV for cost and gamma)
# ---------------------------------------------------------------------------
cat("Fitting SVM...\n")
set.seed(6100)
svm_folds <- createFolds(y_train, k = 5, list = TRUE, returnTrain = FALSE)
# The earlier grid selected C at its edge, so the grid is extended upwards in C
# and downwards in gamma.
svm_grid <- expand.grid(cost = c(0.1, 0.3, 1, 3, 10),
                        gamma = c(0.001, 0.003, 0.01))
svm_cv <- apply(svm_grid, 1, function(g) {
  aucs <- vapply(svm_folds, function(valid) {
    fit <- svm(x = X_train_z[-valid, , drop = FALSE], y = y_train[-valid],
               kernel = "radial", cost = as.numeric(g["cost"]),
               gamma = as.numeric(g["gamma"]), probability = TRUE, scale = FALSE)
    pr <- predict(fit, X_train_z[valid, , drop = FALSE], probability = TRUE)
    pp <- attr(pr, "probabilities")[, "Yes"]
    as.numeric(pROC::auc(pROC::roc(y_train[valid], pp,
                                   levels = c("No", "Yes"), direction = "<",
                                   quiet = TRUE)))
  }, numeric(1))
  mean(aucs, na.rm = TRUE)
})
svm_tune <- cbind(svm_grid, cv_auc = svm_cv)
best_svm <- svm_tune[which.max(svm_tune$cv_auc), ]
svm_fit <- svm(x = X_train_z, y = y_train, kernel = "radial",
               cost = best_svm$cost, gamma = best_svm$gamma,
               probability = TRUE, scale = FALSE)
p_svm    <- attr(predict(svm_fit, X_test_z,  probability = TRUE), "probabilities")[, "Yes"]
p_svm_tr <- attr(predict(svm_fit, X_train_z, probability = TRUE), "probabilities")[, "Yes"]

# ---------------------------------------------------------------------------
# 6. Deep neural network (two hidden layers, deepnet)
# ---------------------------------------------------------------------------
cat("Tuning and fitting deep neural network...\n")
set.seed(6100)
dnn_folds <- createFolds(y_train, k = 5, list = TRUE, returnTrain = FALSE)
dnn_configs <- list(c(8, 4), c(16, 8), c(32, 16))
dnn_cv <- lapply(dnn_configs, function(hid) {
  aucs <- vapply(dnn_folds, function(valid) {
    capture.output({
      fit <- nn.train(
        x = as.matrix(X_train_range[-valid, , drop = FALSE]),
        y = matrix(as.numeric(y_train[-valid] == "Yes"), ncol = 1),
        hidden = hid, activationfun = "sigm", learningrate = 0.1,
        momentum = 0.5, numepochs = 300, batchsize = 100,
        output = "sigm", visible_dropout = 0, hidden_dropout = 0
      )
    })
    pp <- as.numeric(nn.predict(fit, as.matrix(X_train_range[valid, , drop = FALSE])))
    as.numeric(pROC::auc(pROC::roc(y_train[valid], pp,
                                   levels = c("No", "Yes"), direction = "<",
                                   quiet = TRUE)))
  }, numeric(1))
  mean(aucs, na.rm = TRUE)
})
dnn_tune <- data.frame(hidden = sapply(dnn_configs, paste, collapse = "-"),
                       cv_auc = unlist(dnn_cv))
best_hidden <- dnn_configs[[which.max(unlist(dnn_cv))]]
set.seed(6100)
capture.output({
  dnn_fit <- nn.train(
    x = as.matrix(X_train_range),
    y = matrix(as.numeric(y_train == "Yes"), ncol = 1),
    hidden = best_hidden, activationfun = "sigm", learningrate = 0.1,
    momentum = 0.5, numepochs = 300, batchsize = 100,
    output = "sigm", visible_dropout = 0, hidden_dropout = 0
  )
})
p_dnn    <- as.numeric(nn.predict(dnn_fit, as.matrix(X_test_range)))
p_dnn_tr <- as.numeric(nn.predict(dnn_fit, as.matrix(X_train_range)))

# ---------------------------------------------------------------------------
# 7. Assemble predictions and evaluate
# ---------------------------------------------------------------------------
predictions <- list(
  "Logistic regression" = p_glm,
  "LDA"                 = p_lda,
  "Random forest"       = p_rf,
  "Gradient boosting"   = p_gbm,
  "SVM (RBF)"           = p_svm,
  "Deep neural network" = p_dnn
)
train_predictions <- list(
  "Logistic regression" = p_glm_tr,
  "LDA"                 = p_lda_tr,
  "Random forest"       = p_rf_tr,
  "Gradient boosting"   = p_gbm_tr,
  "SVM (RBF)"           = p_svm_tr,
  "Deep neural network" = p_dnn_tr
)

rows <- lapply(names(predictions), function(nm) {
  p <- predictions[[nm]]
  p_tr <- train_predictions[[nm]]
  roc_obj <- pROC::roc(y_test, p, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  ci <- as.numeric(pROC::ci.auc(roc_obj))
  cut_y <- youden_cut(y_train, p_tr)
  m05 <- binary_metrics(y_test, p, 0.50)
  my  <- binary_metrics(y_test, p, cut_y)
  cal <- calibration(y_test, p)
  data.frame(
    model = nm,
    auc = as.numeric(pROC::auc(roc_obj)),
    auc_low = ci[1], auc_high = ci[3],
    pr_auc = pr_auc(y_test, p),
    brier = mean((p - as.numeric(y_test == "Yes"))^2),
    cal_slope = cal["slope"], cal_intercept = cal["intercept"],
    accuracy_05 = m05$accuracy,
    sensitivity_05 = m05$sensitivity,
    specificity_05 = m05$specificity,
    f1_05 = m05$f1,
    youden_cutoff = cut_y,
    accuracy_youden = my$accuracy,
    sensitivity_youden = my$sensitivity,
    specificity_youden = my$specificity,
    f1_youden = my$f1,
    stringsAsFactors = FALSE
  )
})
results <- bind_rows(rows)

# DeLong test for AUC difference from the GLM.
roc_glm <- pROC::roc(y_test, p_glm, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
results$p_vs_glm <- NA_real_
for (i in seq_len(nrow(results))) {
  if (results$model[i] == "Logistic regression") next
  roc_i <- pROC::roc(y_test, predictions[[results$model[i]]],
                     levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  results$p_vs_glm[i] <- pROC::roc.test(roc_glm, roc_i, method = "delong")$p.value
}

results <- results %>% arrange(desc(auc))
print(results)
write.csv(results, "tables/model_results.csv", row.names = FALSE)
write.csv(rf_tune, "tables/rf_tuning.csv", row.names = FALSE)
write.csv(svm_tune, "tables/svm_tuning.csv", row.names = FALSE)
write.csv(dnn_tune, "tables/dnn_tuning.csv", row.names = FALSE)
write.csv(data.frame(best_iteration = best_iter), "tables/gbm_best_iteration.csv", row.names = FALSE)

# Save test predictions for the appendix / error analysis.
pred_df <- data.frame(customer_index = seq_len(nrow(test)), Churn = test$Churn)
for (nm in names(predictions)) pred_df[[nm]] <- predictions[[nm]]
write.csv(pred_df, "tables/test_predictions.csv", row.names = FALSE)

saveRDS(list(glm = glm_fit, lda = lda_fit, rf = rf_best, gbm = gbm_fit,
             svm = svm_fit, dnn = dnn_fit, results = results,
             predictions = predictions, best_iter = best_iter,
             best_hidden = best_hidden),
        "output/fitted_models.rds")

# AUC comparison plot.
p_auc <- ggplot(results, aes(x = reorder(model, auc), y = auc)) +
  geom_pointrange(aes(ymin = auc_low, ymax = auc_high),
                  colour = "steelblue", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.3f", auc)), hjust = -0.25, size = 3.4) +
  coord_flip() +
  scale_y_continuous(limits = c(0.80, 0.88)) +
  labs(title = "Test-set AUC with 95% DeLong intervals",
       x = NULL, y = "AUC") +
  theme_minimal(base_size = 11)
ggsave("figures/model_auc_comparison.png", p_auc, width = 7, height = 4.5, dpi = 300)

# Confusion matrix for the best model at its training-set Youden cutoff.
best_model <- results$model[1]
best_cut <- results$youden_cutoff[1]
best_pred <- factor(ifelse(predictions[[best_model]] >= best_cut, "Yes", "No"),
                    levels = c("No", "Yes"))
best_cm <- table(Predicted = best_pred, Actual = y_test)
write.csv(as.data.frame.matrix(best_cm), "tables/best_confusion_matrix.csv")
cat("Best model:", best_model, "at cutoff", round(best_cut, 3), "\n")
print(best_cm)

# ---------------------------------------------------------------------------
# 8. ROC and precision-recall curves
# ---------------------------------------------------------------------------
roc_data <- bind_rows(lapply(names(predictions), function(nm) {
  r <- pROC::roc(y_test, predictions[[nm]], levels = c("No", "Yes"),
                 direction = "<", quiet = TRUE)
  data.frame(model = nm, fpr = 1 - r$specificities, tpr = r$sensitivities)
}))
roc_data$model <- factor(roc_data$model, levels = names(predictions))

p_roc <- ggplot(roc_data, aes(x = fpr, y = tpr, colour = model)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 0.9) +
  coord_equal() +
  scale_x_continuous(labels = percent_format(accuracy = 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "ROC curves on the held-out test set",
       subtitle = "Dashed diagonal = random guessing",
       x = "False positive rate", y = "True positive rate", colour = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")
ggsave("figures/roc_curves.png", p_roc, width = 7, height = 5.5, dpi = 300)

pr_data <- bind_rows(lapply(names(predictions), function(nm) {
  y <- as.numeric(y_test == "Yes")
  pr <- PRROC::pr.curve(scores.class0 = predictions[[nm]][y == 1],
                        scores.class1 = predictions[[nm]][y == 0],
                        curve = TRUE)
  data.frame(model = nm, recall = pr$curve[, 1], precision = pr$curve[, 2])
}))
pr_data$model <- factor(pr_data$model, levels = names(predictions))

p_pr <- ggplot(pr_data, aes(x = recall, y = precision, colour = model)) +
  geom_line(linewidth = 0.9) +
  scale_x_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "Precision-recall curves on the test set",
       x = "Recall (sensitivity)", y = "Precision", colour = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")
ggsave("figures/pr_curves.png", p_pr, width = 7, height = 5.5, dpi = 300)

# ---------------------------------------------------------------------------
# 9. Calibration plot
# ---------------------------------------------------------------------------
cal_data <- bind_rows(lapply(names(predictions), function(nm) {
  data.frame(model = nm, p = predictions[[nm]], y = as.numeric(y_test == "Yes")) %>%
    mutate(bin = ntile(p, 10)) %>%
    group_by(model, bin) %>%
    summarise(mean_pred = mean(p), observed = mean(y), n = n(), .groups = "drop")
}))
cal_data$model <- factor(cal_data$model, levels = names(predictions))

p_cal <- ggplot(cal_data, aes(x = mean_pred, y = observed, colour = model)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 0.7) +
  geom_point(size = 1.8) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_x_continuous(labels = percent_format(accuracy = 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "Calibration on the test set",
       subtitle = "Deciles of predicted churn probability; dashed = perfect calibration",
       x = "Mean predicted probability", y = "Observed churn rate", colour = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")
ggsave("figures/calibration.png", p_cal, width = 7, height = 5.5, dpi = 300)

# ---------------------------------------------------------------------------
# 10. Variable importance
# ---------------------------------------------------------------------------
glm_tab <- broom::tidy(glm_fit, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(term != "(Intercept)") %>%
  arrange(desc(abs(log(estimate)))) %>%
  slice_head(n = 15)
write.csv(glm_tab, "tables/glm_top_coefficients.csv", row.names = FALSE)

rf_imp <- data.frame(variable = names(rf_best$variable.importance),
                     importance = as.numeric(rf_best$variable.importance)) %>%
  arrange(desc(importance)) %>% slice_head(n = 15)
write.csv(rf_imp, "tables/rf_top_importance.csv", row.names = FALSE)

gbm_imp <- summary(gbm_fit, n.trees = best_iter, plotit = FALSE) %>%
  as.data.frame() %>% arrange(desc(rel.inf)) %>% slice_head(n = 15)
names(gbm_imp)[1] <- "variable"
write.csv(gbm_imp, "tables/gbm_top_importance.csv", row.names = FALSE)

imp_plot <- bind_rows(
  rf_imp %>% mutate(model = "Random forest", value = importance / max(importance)),
  gbm_imp %>% transmute(variable, model = "Gradient boosting",
                        value = rel.inf / max(rel.inf))
) %>%
  group_by(model) %>% slice_max(value, n = 10) %>% ungroup()

p_imp <- ggplot(imp_plot, aes(x = reorder(variable, value), y = value, fill = model)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  facet_wrap(~ model, scales = "free_y") +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  scale_fill_brewer(palette = "Dark2") +
  labs(title = "Variable importance", x = NULL, y = "Relative importance") +
  theme_minimal(base_size = 10)
ggsave("figures/variable_importance.png", p_imp, width = 9, height = 5, dpi = 300)

cat("Model fitting and evaluation complete.\n")

~~~


## `code/03b_spline_glm.R`

*Spline GLM and linearity comparison.*

~~~r
################################################################################
# 03b_spline_glm.R
# Add a spline-augmented logistic GLM after the main model run.
#
# Motivation:
#   The linear GLM assumes that the log-odds are linear in tenure,
#   MonthlyCharges and TotalCharges. A likelihood-ratio test against a model
#   with natural splines shows strong evidence of non-linearity. The spline
#   GLM keeps the GLM framework but relaxes that assumption; it is compared
#   with the other models on the same test set.
#
# Run after 03_models.R:
#   Rscript code/03b_spline_glm.R
################################################################################

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(ggplot2); library(scales)
  library(pROC); library(PRROC); library(splines)
})

train <- readRDS("output/train.rds")
test  <- readRDS("output/test.rds")
fits  <- readRDS("output/fitted_models.rds")
y_train <- factor(train$Churn, levels = c("No", "Yes"))
y_test  <- factor(test$Churn,  levels = c("No", "Yes"))

# Spline GLM: natural splines with 3 degrees of freedom for each numeric term.
glm_spline <- update(
  fits$glm,
  . ~ . - tenure - MonthlyCharges - TotalCharges +
    ns(tenure, 3) + ns(MonthlyCharges, 3) + ns(TotalCharges, 3)
)
p_spline    <- predict(glm_spline, test,  type = "response")
p_spline_tr <- predict(glm_spline, train, type = "response")

linearity <- anova(fits$glm, glm_spline, test = "Chisq")
write.csv(as.data.frame(linearity), "tables/glm_linearity_test.csv")

# Helpers (same definitions as 03_models.R).
pr_auc <- function(y, p) {
  y <- as.numeric(y == "Yes")
  PRROC::pr.curve(scores.class0 = p[y == 1], scores.class1 = p[y == 0])$auc.integral
}
youden_cut <- function(y, p) {
  thresholds <- sort(unique(p))
  j <- vapply(thresholds, function(cut) mean((p >= cut)[y == "Yes"]) +
                mean(!(p >= cut)[y == "No"]) - 1, numeric(1))
  thresholds[which.max(j)]
}
binary_metrics <- function(y, p, cutoff) {
  pred <- factor(ifelse(p >= cutoff, "Yes", "No"), levels = c("No", "Yes"))
  cm <- table(Predicted = pred, Actual = y)
  tn <- cm["No","No"]; fp <- cm["Yes","No"]; fn <- cm["No","Yes"]; tp <- cm["Yes","Yes"]
  data.frame(accuracy = (tp+tn)/sum(cm), sensitivity = tp/(tp+fn),
             specificity = tn/(tn+fp),
             f1 = 2*tp/(2*tp+fp+fn), stringsAsFactors = FALSE)
}
calibration <- function(y, p) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  fit <- glm(as.numeric(y == "Yes") ~ qlogis(p), family = binomial)
  c(slope = unname(coef(fit)[2]), intercept = unname(coef(fit)[1]))
}

# Add the spline predictions to the existing prediction list.
preds <- fits$predictions
preds[["GLM (spline)"]] <- p_spline

# Evaluate every model consistently, using the old thresholds where available
# and a newly computed training Youden threshold for the spline model.
old <- fits$results
rows <- lapply(names(preds), function(nm) {
  p <- preds[[nm]]
  roc_obj <- pROC::roc(y_test, p, levels = c("No","Yes"), direction = "<", quiet = TRUE)
  ci <- as.numeric(pROC::ci.auc(roc_obj))
  cut_y <- if (nm == "GLM (spline)") youden_cut(y_train, p_spline_tr) else
    old$youden_cutoff[old$model == nm][1]
  m05 <- binary_metrics(y_test, p, 0.50)
  my  <- binary_metrics(y_test, p, cut_y)
  cal <- calibration(y_test, p)
  data.frame(model = nm, auc = as.numeric(pROC::auc(roc_obj)),
             auc_low = ci[1], auc_high = ci[3], pr_auc = pr_auc(y_test, p),
             brier = mean((p - as.numeric(y_test == "Yes"))^2),
             cal_slope = cal["slope"], cal_intercept = cal["intercept"],
             accuracy_05 = m05$accuracy, sensitivity_05 = m05$sensitivity,
             specificity_05 = m05$specificity, f1_05 = m05$f1,
             youden_cutoff = cut_y, accuracy_youden = my$accuracy,
             sensitivity_youden = my$sensitivity, specificity_youden = my$specificity,
             f1_youden = my$f1, stringsAsFactors = FALSE)
}) %>% bind_rows()

roc_glm <- pROC::roc(y_test, preds[["Logistic regression"]],
                     levels = c("No","Yes"), direction = "<", quiet = TRUE)
rows$p_vs_glm <- NA_real_
for (i in seq_len(nrow(rows))) {
  if (rows$model[i] == "Logistic regression") next
  roc_i <- pROC::roc(y_test, preds[[rows$model[i]]],
                     levels = c("No","Yes"), direction = "<", quiet = TRUE)
  rows$p_vs_glm[i] <- pROC::roc.test(roc_glm, roc_i, method = "delong")$p.value
}
rows <- rows %>% arrange(desc(auc))
print(rows)
write.csv(rows, "tables/model_results.csv", row.names = FALSE)

# Update the saved object.
fits$glm_spline <- glm_spline
fits$predictions <- preds
fits$results <- rows
saveRDS(fits, "output/fitted_models.rds")

# ROC curves.
roc_data <- bind_rows(lapply(names(preds), function(nm) {
  r <- pROC::roc(y_test, preds[[nm]], levels = c("No","Yes"), direction = "<", quiet = TRUE)
  data.frame(model = nm, fpr = 1 - r$specificities, tpr = r$sensitivities)
}))
roc_data$model <- factor(roc_data$model, levels = names(preds))
p_roc <- ggplot(roc_data, aes(x = fpr, y = tpr, colour = model)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 0.9) + coord_equal() +
  scale_x_continuous(labels = percent_format(accuracy = 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "ROC curves on the held-out test set",
       subtitle = "Dashed diagonal = random guessing",
       x = "False positive rate", y = "True positive rate", colour = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/roc_curves.png", p_roc, width = 7, height = 5.5, dpi = 300)

# Precision-recall curves.
pr_data <- bind_rows(lapply(names(preds), function(nm) {
  y <- as.numeric(y_test == "Yes")
  pr <- PRROC::pr.curve(scores.class0 = preds[[nm]][y == 1],
                        scores.class1 = preds[[nm]][y == 0], curve = TRUE)
  data.frame(model = nm, recall = pr$curve[, 1], precision = pr$curve[, 2])
}))
pr_data$model <- factor(pr_data$model, levels = names(preds))
p_pr <- ggplot(pr_data, aes(x = recall, y = precision, colour = model)) +
  geom_line(linewidth = 0.9) +
  scale_x_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "Precision-recall curves on the test set",
       x = "Recall (sensitivity)", y = "Precision", colour = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/pr_curves.png", p_pr, width = 7, height = 5.5, dpi = 300)

# Calibration.
cal_data <- bind_rows(lapply(names(preds), function(nm) {
  data.frame(model = nm, p = preds[[nm]], y = as.numeric(y_test == "Yes")) %>%
    mutate(bin = ntile(p, 10)) %>% group_by(model, bin) %>%
    summarise(mean_pred = mean(p), observed = mean(y), n = n(), .groups = "drop")
}))
cal_data$model <- factor(cal_data$model, levels = names(preds))
p_cal <- ggplot(cal_data, aes(x = mean_pred, y = observed, colour = model)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "grey50") +
  geom_line(linewidth = 0.7) + geom_point(size = 1.8) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_x_continuous(labels = percent_format(accuracy = 1)) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  scale_colour_brewer(palette = "Dark2") +
  labs(title = "Calibration on the test set",
       subtitle = "Deciles of predicted churn probability; dashed = perfect calibration",
       x = "Mean predicted probability", y = "Observed churn rate", colour = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/calibration.png", p_cal, width = 7, height = 5.5, dpi = 300)

# AUC comparison plot.
p_auc <- ggplot(rows, aes(x = reorder(model, auc), y = auc)) +
  geom_pointrange(aes(ymin = auc_low, ymax = auc_high), colour = "steelblue",
                  linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.3f", auc)), hjust = -0.25, size = 3.2) +
  coord_flip() + scale_y_continuous(limits = c(0.80, 0.88)) +
  labs(title = "Test-set AUC with 95% DeLong intervals", x = NULL, y = "AUC") +
  theme_minimal(base_size = 11)
ggsave("figures/model_auc_comparison.png", p_auc, width = 7, height = 4.8, dpi = 300)

cat("Spline GLM added. AUC =", round(rows$auc[rows$model == "GLM (spline)"], 4), "\n")

~~~


## `code/04_diagnostics.R`

*VIF, Hosmer-Lemeshow, DeLong and linearity diagnostics.*

~~~r
################################################################################
# 04_diagnostics.R
# Additional diagnostics used in the report:
#   - linearity test: linear GLM vs spline GLM
#   - VIF on a full-rank design matrix
#   - Hosmer-Lemeshow calibration test for the linear GLM
#   - DeLong test: gradient boosting vs spline GLM
# Run after 03b_spline_glm.R:
#   Rscript code/04_diagnostics.R
################################################################################
suppressPackageStartupMessages({
  library(caret); library(car); library(dplyr); library(pROC)
})

train <- readRDS("output/train.rds")
test  <- readRDS("output/test.rds")
fits  <- readRDS("output/fitted_models.rds")

# 1. Linearity test (already saved by 03b, re-saved here for completeness).
lin <- anova(fits$glm, fits$glm_spline, test = "Chisq")
write.csv(as.data.frame(lin), "tables/glm_linearity_test.csv")

# 2. VIF on the full-rank dummy matrix. Structural "No internet service"
# columns are exact linear combinations of InternetService = No and are removed
# before fitting; otherwise vif() cannot be computed.
X <- readRDS("output/model_matrix_train.rds")
lc <- findLinearCombos(X)
Xc <- if (length(lc$remove)) X[, -lc$remove, drop = FALSE] else X
Xc <- Xc[, colnames(Xc) != "MultipleLinesNo phone service", drop = FALSE]
fit_clean <- glm(Churn ~ ., data = data.frame(Churn = train$Churn, Xc),
                 family = binomial)
v <- car::vif(fit_clean)
if (is.null(dim(v))) {
  vif_table <- data.frame(term = names(v), vif = as.numeric(v),
                          stringsAsFactors = FALSE)
} else {
  vif_table <- data.frame(term = rownames(v), vif = v[, 1],
                          stringsAsFactors = FALSE)
}
vif_table <- vif_table %>% arrange(desc(vif))
write.csv(vif_table, "tables/vif.csv", row.names = FALSE)
cat("Maximum VIF:", round(max(vif_table$vif), 2), "\n")

# 3. Hosmer-Lemeshow test for the linear GLM (10 risk groups).
hl_test <- function(y, p, g = 10) {
  breaks <- unique(quantile(p, probs = seq(0, 1, length.out = g + 1)))
  grp <- cut(p, breaks, include.lowest = TRUE)
  obs <- tapply(as.numeric(y == "Yes"), grp, sum)
  exp <- tapply(p, grp, sum)
  n <- tapply(as.numeric(y == "Yes"), grp, length)
  stat <- sum((obs - exp)^2 / (exp * (1 - exp / n)))
  data.frame(chi_square = stat, df = g - 2, p_value = 1 - pchisq(stat, g - 2))
}
p_glm <- predict(fits$glm, test, type = "response")
hl <- hl_test(test$Churn, p_glm)
write.csv(hl, "tables/hosmer_lemeshow.csv", row.names = FALSE)
print(hl)

# 4. DeLong comparison of the two best models.
r_gbm <- roc(test$Churn, fits$predictions[["Gradient boosting"]],
             levels = c("No","Yes"), direction = "<", quiet = TRUE)
r_spl <- roc(test$Churn, fits$predictions[["GLM (spline)"]],
             levels = c("No","Yes"), direction = "<", quiet = TRUE)
dt <- roc.test(r_gbm, r_spl, method = "delong")
write.csv(data.frame(comparison = "Gradient boosting vs spline GLM",
                     p_value = dt$p.value), "tables/delong_gbm_spline.csv",
          row.names = FALSE)
cat("GBM vs spline GLM DeLong p =", signif(dt$p.value, 3), "\n")

~~~


## `code/05_interpretation.R`

*Partial dependence and GLM odds-ratio figures.*

~~~r
################################################################################
# 05_interpretation.R
# Partial-dependence plots for gradient boosting and a forest plot of the
# linear GLM odds ratios. Run after 03_models.R and 03b_spline_glm.R.
#   Rscript code/05_interpretation.R
################################################################################
suppressPackageStartupMessages({
  library(dplyr); library(ggplot2); library(scales); library(broom); library(gbm)
})

train <- readRDS("output/train.rds")
test  <- readRDS("output/test.rds")
X_train <- readRDS("output/model_matrix_train.rds")
fits  <- readRDS("output/fitted_models.rds")
gbm_fit <- fits$gbm
best_iter <- fits$best_iter

# ---------------------------------------------------------------------------
# 1. Partial dependence for gradient boosting
# ---------------------------------------------------------------------------
pdp_numeric <- function(variable, grid) {
  rows <- rep(seq_len(nrow(X_train)), times = length(grid))
  Xg <- as.data.frame(X_train[rows, , drop = FALSE])
  names(Xg) <- make.names(names(Xg))
  Xg[, variable] <- rep(grid, each = nrow(X_train))
  pred <- predict(gbm_fit, newdata = Xg, n.trees = best_iter, type = "response")
  data.frame(x = grid, y = colMeans(matrix(pred, nrow = nrow(X_train))))
}

pd_tenure <- pdp_numeric("tenure", 0:72)
pd_monthly <- pdp_numeric("MonthlyCharges",
                          seq(min(X_train[, "MonthlyCharges"]),
                              max(X_train[, "MonthlyCharges"]), length.out = 50))

p_tenure <- ggplot(pd_tenure, aes(x = x, y = y)) +
  geom_line(colour = "darkorange", linewidth = 1) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  labs(title = "Partial dependence: tenure", x = "Tenure (months)",
       y = "Predicted churn probability") +
  theme_minimal(base_size = 11)

p_monthly <- ggplot(pd_monthly, aes(x = x, y = y)) +
  geom_line(colour = "steelblue", linewidth = 1) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  labs(title = "Partial dependence: monthly charges", x = "Monthly charges ($)",
       y = "Predicted churn probability") +
  theme_minimal(base_size = 11)

ggsave("figures/pdp_tenure.png", p_tenure, width = 7, height = 4, dpi = 300)
ggsave("figures/pdp_monthly.png", p_monthly, width = 7, height = 4, dpi = 300)

# Categorical partial dependence: average prediction when everyone is in each
# category, holding the other predictors at their observed values.
pdp_category <- function(set_values, labels) {
  out <- lapply(seq_along(labels), function(i) {
    Xg <- as.data.frame(X_train)
    names(Xg) <- make.names(names(Xg))
    for (nm in names(set_values[[i]])) {
      nm2 <- make.names(nm)
      Xg[, nm2] <- set_values[[i]][[nm]]
    }
    pred <- predict(gbm_fit, newdata = Xg, n.trees = best_iter, type = "response")
    data.frame(category = labels[i], y = mean(pred))
  })
  bind_rows(out)
}

pd_contract <- pdp_category(
  list(list("ContractOne year" = 0, "ContractTwo year" = 0),
       list("ContractOne year" = 1, "ContractTwo year" = 0),
       list("ContractOne year" = 0, "ContractTwo year" = 1)),
  c("Month-to-month", "One year", "Two year")
)
pd_internet <- pdp_category(
  list(list("InternetServiceFiber optic" = 0, "InternetServiceNo" = 0),
       list("InternetServiceFiber optic" = 1, "InternetServiceNo" = 0),
       list("InternetServiceFiber optic" = 0, "InternetServiceNo" = 1)),
  c("DSL", "Fiber optic", "No internet")
)
pd_payment <- pdp_category(
  list(list("PaymentMethodElectronic check" = 0, "PaymentMethodMailed check" = 0,
            "PaymentMethodCredit card (automatic)" = 0),
       list("PaymentMethodElectronic check" = 1, "PaymentMethodMailed check" = 0,
            "PaymentMethodCredit card (automatic)" = 0),
       list("PaymentMethodElectronic check" = 0, "PaymentMethodMailed check" = 1,
            "PaymentMethodCredit card (automatic)" = 0),
       list("PaymentMethodElectronic check" = 0, "PaymentMethodMailed check" = 0,
            "PaymentMethodCredit card (automatic)" = 1)),
  c("Bank transfer", "Electronic check", "Mailed check", "Credit card")
)

plot_cat_pd <- function(d, title) {
  ggplot(d, aes(x = reorder(category, y), y = y)) +
    geom_col(fill = "steelblue", width = 0.65) +
    geom_text(aes(label = percent(y, accuracy = 0.1)), hjust = -0.2, size = 3.5) +
    coord_flip() +
    scale_y_continuous(labels = percent_format(accuracy = 1),
                       expand = expansion(mult = c(0, 0.12))) +
    labs(title = title, x = NULL, y = "Average predicted churn probability") +
    theme_minimal(base_size = 11)
}
ggsave("figures/pdp_contract.png", plot_cat_pd(pd_contract, "Partial dependence: contract"),
       width = 7, height = 4, dpi = 300)
ggsave("figures/pdp_internet.png", plot_cat_pd(pd_internet, "Partial dependence: internet service"),
       width = 7, height = 4, dpi = 300)
ggsave("figures/pdp_payment.png", plot_cat_pd(pd_payment, "Partial dependence: payment method"),
       width = 7, height = 4, dpi = 300)

# ---------------------------------------------------------------------------
# 2. Linear GLM odds-ratio forest plot (descriptive only; VIFs are high)
# ---------------------------------------------------------------------------
glm_tab <- broom::tidy(fits$glm, exponentiate = TRUE, conf.int = TRUE) %>%
  filter(term != "(Intercept)", !is.na(estimate)) %>%
  mutate(term = gsub("\\.", " ", term),
         term = gsub("Yes$", " = Yes", term)) %>%
  arrange(desc(abs(log(estimate)))) %>%
  slice_head(n = 12)

p_or <- ggplot(glm_tab, aes(x = estimate, y = reorder(term, estimate))) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
  geom_pointrange(aes(xmin = conf.low, xmax = conf.high),
                  colour = "steelblue", linewidth = 0.7) +
  scale_x_log10() +
  labs(title = "Linear GLM: odds ratios with 95% confidence intervals",
       subtitle = "Descriptive only: structural collinearity inflates some VIFs",
       x = "Odds ratio (log scale)", y = NULL) +
  theme_minimal(base_size = 10)
ggsave("figures/glm_odds_ratios.png", p_or, width = 7, height = 5, dpi = 300)

write.csv(glm_tab, "tables/glm_forest_terms.csv", row.names = FALSE)
cat("Interpretation figures complete.\n")

~~~


## `code/run_all.R`

*Complete pipeline entry point.*

~~~r
################################################################################
# run_all.R
# Reproduce the complete MAST6100 Telco churn project from the project root:
#   source("code/run_all.R")
# or:
#   Rscript code/run_all.R
#
# The pipeline can take 20–40 minutes because the SVM grid and GBM
# cross-validation are fitted inside 03_models.R.
################################################################################

if (!file.exists("data/Telco-Customer-Churn.csv")) {
  stop("Run this script from the project root; data/Telco-Customer-Churn.csv is missing.")
}

source("code/01_data_prep.R")
source("code/02_eda.R")
source("code/03_models.R")
source("code/03b_spline_glm.R")
source("code/04_diagnostics.R")
source("code/05_interpretation.R")
source("code/package_versions.R")

# Save the exact environment used for the final run.
writeLines(c(
  paste("Analysis run:", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  paste("R:", R.version.string),
  "",
  capture.output(print(sessionInfo()))
), "output/session_info.txt")

cat("\nAll scripts completed. See report/report.pdf and slides/slides.pdf.\n")

~~~


## `code/session_info.R`

*Session information writer.*

~~~r
# Write a session information file that includes the analysis packages.
pkgs <- c("caret", "dplyr", "tidyr", "ggplot2", "scales", "pROC", "PRROC",
          "ranger", "gbm", "e1071", "deepnet", "MASS", "broom", "car", "gridExtra")
suppressPackageStartupMessages({
  for (p in pkgs) library(p, character.only = TRUE)
})

dir.create("output", showWarnings = FALSE)
writeLines(c(
  paste("Analysis run:", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  paste("R:", R.version.string),
  "",
  capture.output(print(sessionInfo()))
), "output/session_info.txt")
cat(readLines("output/session_info.txt"), sep = "\n")

~~~


## `code/package_versions.R`

*Package version writer.*

~~~r
pkgs <- c("caret","dplyr","tidyr","ggplot2","scales","pROC","PRROC","ranger","gbm","e1071","deepnet","MASS","broom","car","gridExtra")
vers <- data.frame(
  package = pkgs,
  version = vapply(pkgs, function(p) as.character(packageVersion(p)), character(1)),
  stringsAsFactors = FALSE
)
write.csv(vers, "output/package_versions.csv", row.names = FALSE)
print(vers, row.names = FALSE)

~~~


# 4. Key result tables


## `tables/model_results.csv`

~~~
"model","auc","auc_low","auc_high","pr_auc","brier","cal_slope","cal_intercept","accuracy_05","sensitivity_05","specificity_05","f1_05","youden_cutoff","accuracy_youden","sensitivity_youden","specificity_youden","f1_youden","p_vs_glm"
"Gradient boosting",0.853357418998527,0.836251956909991,0.870462881087063,0.674252507011841,0.132474346425997,1.06414918058067,0.0821285684648663,0.807291666666667,0.508928571428571,0.914948453608247,0.583418628454452,0.224498032482899,0.751893939393939,0.830357142857143,0.723582474226804,0.639614855570839,0.00961682884651371
"GLM (spline)",0.851793768409426,0.834531347234354,0.869056189584498,0.662689807654091,0.132952411095519,0.984123051278823,0.0175315866540356,0.805871212121212,0.5375,0.90270618556701,0.594861660079051,0.284831256195456,0.764204545454545,0.775,0.760309278350515,0.635431918008785,0.0121121726487487
"Logistic regression",0.846700110456554,0.829204221102991,0.864195999810117,0.652350018294027,0.135321527461821,0.996227688630706,0.0269897792423423,0.801136363636364,0.530357142857143,0.898840206185567,0.585798816568047,0.280306703327044,0.754734848484849,0.780357142857143,0.74548969072165,0.627873563218391,NA
"Random forest",0.846433173784978,0.82879426353626,0.864072084033696,0.666295948529126,0.135392079441672,1.23066496196748,0.164071806628729,0.803977272727273,0.469642857142857,0.924613402061856,0.559574468085106,0.241176086270968,0.725378787878788,0.832142857142857,0.686855670103093,0.616402116402116,0.926316945502063
"Deep neural network",0.842165638807069,0.824223145447194,0.860108132166945,0.641928241042682,0.136809833369966,1.05084903255416,0.0779164334054093,0.800662878787879,0.510714285714286,0.905283505154639,0.576032225579053,0.226443759523485,0.736742424242424,0.810714285714286,0.710051546391753,0.620218579234973,0.00957738268054321
"LDA",0.836763622974963,0.818408003831645,0.855119242118282,0.637064426028643,0.139772440749224,0.876072978497677,-0.10405361406098,0.796401515151515,0.533928571428571,0.89110824742268,0.581712062256809,0.239921664548212,0.747159090909091,0.785714285714286,0.733247422680412,0.622347949080622,7.72681859908167e-06
"SVM (RBF)",0.835135539396171,0.816406149604117,0.853864929188225,0.641481575037143,0.139464287476591,1.00892392180327,0.0463860696334745,0.801136363636364,0.489285714285714,0.913659793814433,0.566115702479339,0.239469058854636,0.758522727272727,0.748214285714286,0.762242268041237,0.621661721068249,5.19487931405413e-07

~~~


## `tables/rf_tuning.csv`

~~~
"mtry","oob_auc"
2,0.841118848021112
4,0.837000901459926
6,0.833735271127677
8,0.833036713505743
10,0.829992124353381

~~~


## `tables/svm_tuning.csv`

~~~
"cost","gamma","cv_auc"
0.1,0.001,0.834385574795862
0.3,0.001,0.834419282415924
1,0.001,0.835127428125168
3,0.001,0.835541362618285
10,0.001,0.835022021400417
0.1,0.003,0.834062812238884
0.3,0.003,0.834783789989644
1,0.003,0.835913646138988
3,0.003,0.835672578370677
10,0.003,0.831844244656804
0.1,0.01,0.833667132687013
0.3,0.01,0.835337399538601
1,0.01,0.832977457477663
3,0.01,0.82255092249891
10,0.01,0.813953553736396

~~~


## `tables/dnn_tuning.csv`

~~~
"hidden","cv_auc"
"8-4",0.823643599305882
"16-8",0.828972096950976
"32-16",0.837352274862808

~~~


## `tables/gbm_top_importance.csv`

~~~
"variable","rel.inf"
"tenure",32.5516647531671
"InternetServiceFiber.optic",18.8551869404251
"TotalCharges",8.23071026707941
"PaymentMethodElectronic.check",7.68797612558136
"ContractTwo.year",7.15843596448804
"MonthlyCharges",7.13184959023266
"ContractOne.year",4.70057275819806
"InternetServiceNo",3.78212225968716
"OnlineSecurity.Yes",1.77093361635756
"PaperlessBillingYes",1.51496000913645
"SeniorCitizen.Yes",1.27222480997642
"TechSupport.Yes",1.05236867872257
"PhoneServiceYes",0.966396447707579
"MultipleLines.Yes",0.931195972071906
"StreamingTV.Yes",0.612806728640303

~~~


## `tables/rf_top_importance.csv`

~~~
"variable","importance"
"tenure",0.0307934985907596
"TotalCharges",0.0278106182643458
"MonthlyCharges",0.0260128167618191
"Contract",0.0235914770104965
"InternetService",0.0212597532942676
"StreamingMovies",0.00581927811962578
"StreamingTV",0.0051373548845398
"OnlineSecurity",0.00508831941040418
"TechSupport",0.00460543631519044
"MultipleLines",0.00381684401460304
"PaymentMethod",0.00376880025336991
"OnlineBackup",0.00296018629436497
"DeviceProtection",0.00270855952088561
"PaperlessBilling",0.00232441369944875
"Dependents",0.00210120744592317

~~~


## `tables/vif.csv`

~~~
"term","vif"
"MonthlyCharges",706.437089662366
"InternetServiceFiber.optic",148.019035577797
"InternetServiceNo",57.6764957791025
"PhoneServiceYes",35.5725459006855
"StreamingMovies.Yes",24.9821147716718
"StreamingTV.Yes",24.9323222630706
"TotalCharges",19.2887799516863
"tenure",14.8513118208119
"MultipleLines.Yes",7.42793214224303
"OnlineBackup.Yes",6.50930632883749
"DeviceProtection.Yes",6.43961174662153
"TechSupport.Yes",5.41024732866183
"OnlineSecurity.Yes",5.04457077450798
"PaymentMethodElectronic.check",2.14395555066729
"PaymentMethodMailed.check",2.06600721968142
"PaymentMethodCredit.card..automatic.",1.61261905966819
"PartnerYes",1.39402679576959
"ContractTwo.year",1.34088769911844
"ContractOne.year",1.33473302117171
"DependentsYes",1.29137779211827
"PaperlessBillingYes",1.13549578565678
"SeniorCitizen.Yes",1.12114258796832
"genderMale",1.00637003847013

~~~


## `tables/glm_linearity_test.csv`

~~~
"","Resid. Df","Resid. Dev","Df","Deviance","Pr(>Chi)"
"1",4907,4088.50186348626,NA,NA,NA
"2",4901,4023.23454449329,6,65.2673189929678,3.80437880286217e-12

~~~


## `tables/hosmer_lemeshow.csv`

~~~
"chi_square","df","p_value"
5.61786881074211,8,0.689949048295127

~~~


## `tables/delong_gbm_spline.csv`

~~~
"comparison","p_value"
"Gradient boosting vs spline GLM",0.429998473270547

~~~


## `tables/glm_forest_terms.csv`

~~~
"term","estimate","std.error","statistic","p.value","conf.low","conf.high"
"InternetServiceNo",0.199459968113661,0.974635667792777,-1.65409678420934,0.0981078493959504,0.02949750938951,1.34741211623092
"InternetServiceFiber optic",5.00072609326044,0.961361437032673,1.67427468851996,0.0940766266435128,0.761095158664608,33.0030795283101
"ContractTwo year",0.275353636271881,0.205391241387359,-6.2792310356084,3.40251661476206e-10,0.181769403611294,0.407368531516586
"ContractOne year",0.505572704965953,0.12968401317145,-5.25942563279784,1.44506055246233e-07,0.39099689922549,0.650277638312755
"StreamingTV = Yes",1.74420982914897,0.39345164532476,1.41390089414762,0.157391003385449,0.807140571050718,3.77543701189471
"StreamingMovies = Yes",1.73637236620875,0.392595481808445,1.40551309291505,0.159868758746082,0.80486173778355,3.75213325213739
"MultipleLines = Yes",1.54985222254745,0.213051550617174,2.05658951941321,0.0397257272229514,1.0210765488718,2.35434576909481
"PaymentMethodElectronic check",1.31603510704603,0.113394433601704,2.42184295040932,0.0154420225353867,1.05448345806029,1.64501101725288
"OnlineSecurity = Yes",0.7603355063628,0.215555579686441,-1.27111294345858,0.203688471265167,0.498043344384288,1.15968806906017
"Dependents = Yes",0.776015304901624,0.108582916758756,-2.335386115529,0.0195232590932155,0.626668887685289,0.959314526946093
"PaperlessBilling = Yes",1.27847496268435,0.0889402691130433,2.76216762840025,0.00574189902465946,1.07415858290721,1.52238056653806
"SeniorCitizen = Yes",1.27641728852608,0.101125209662598,2.41341561515805,0.0158037869485852,1.04674894700684,1.55613969209206

~~~


## `tables/best_confusion_matrix.csv`

~~~
"","No","Yes"
"No",1123,95
"Yes",429,465

~~~


# 5. Reproducibility information


## `session_info.txt`

~~~
Analysis run: 2026-12-13 19:45:48
R: R version 4.5.2 (2025-10-31 ucrt)

R version 4.5.2 (2025-10-31 ucrt)
Platform: x86_64-w64-mingw32/x64
Running under: Windows 11 x64 (build 26300)

Matrix products: default
  LAPACK version 3.12.1

locale:
[1] LC_COLLATE=English_Cyprus.utf8  LC_CTYPE=English_Cyprus.utf8   
[3] LC_MONETARY=English_Cyprus.utf8 LC_NUMERIC=C                   
[5] LC_TIME=English_Cyprus.utf8    

time zone: Asia/Nicosia
tzcode source: internal

attached base packages:
[1] stats     graphics  grDevices utils     datasets  methods   base     

other attached packages:
 [1] gridExtra_2.3.1 car_3.1-5       carData_3.0-6   broom_1.0.13   
 [5] MASS_7.3-65     deepnet_0.2.1   e1071_1.7-17    gbm_2.3.1      
 [9] ranger_0.18.0   PRROC_1.4       rlang_1.1.6     pROC_1.19.1    
[13] scales_1.4.0    tidyr_1.3.2     dplyr_1.1.4     caret_7.0-1    
[17] lattice_0.22-7  ggplot2_4.0.3  

loaded via a namespace (and not attached):
 [1] gtable_0.3.6         recipes_1.4.0        vctrs_0.6.5         
 [4] tools_4.5.2          generics_0.1.4       stats4_4.5.2        
 [7] parallel_4.5.2       tibble_3.3.0         proxy_0.4-29        
[10] pkgconfig_2.0.3      ModelMetrics_1.2.2.2 Matrix_1.7-4        
[13] data.table_1.18.6.1  RColorBrewer_1.1-3   S7_0.2.1            
[16] lifecycle_1.0.5      compiler_4.5.2       farver_2.1.2        
[19] stringr_1.6.0        codetools_0.2-20     class_7.3-23        
[22] Formula_1.2-6        prodlim_2026.03.11   pillar_1.11.1       
[25] gower_1.0.2          iterators_1.0.14     abind_1.4-8         
[28] rpart_4.1.27         foreach_1.5.2        nlme_3.1-168        
[31] parallelly_1.50.0    lava_1.10            tidyselect_1.2.1    
[34] stringi_1.8.7        future_1.82.0        reshape2_1.4.5      
[37] purrr_1.2.2          listenv_1.1.0        splines_4.5.2       
[40] grid_4.5.2           cli_3.6.5            magrittr_2.0.4      
[43] survival_3.8-3       future.apply_1.21.0  withr_3.0.2         
[46] backports_1.5.1      lubridate_1.9.5      timechange_0.4.0    
[49] globals_0.20.0       nnet_7.3-20          timeDate_4052.112   
[52] hardhat_1.4.3        Rcpp_1.1.0           glue_1.8.0          
[55] ipred_0.9-16         R6_2.6.1             plyr_1.8.9          

~~~


## `package_versions.csv`

~~~
"package","version"
"caret","7.0.1"
"dplyr","1.1.4"
"tidyr","1.3.2"
"ggplot2","4.0.3"
"scales","1.4.0"
"pROC","1.19.1"
"PRROC","1.4"
"ranger","0.18.0"
"gbm","2.3.1"
"e1071","1.7.17"
"deepnet","0.2.1"
"MASS","7.3.65"
"broom","1.0.13"
"car","3.1.5"
"gridExtra","2.3.1"

~~~


# 6. Repository structure

```
mast6100-telco-churn/
  README.md
  data/
    Telco-Customer-Churn.csv
    README.md
  code/
    01_data_prep.R
    02_eda.R
    03_models.R
    03b_spline_glm.R
    04_diagnostics.R
    05_interpretation.R
    run_all.R
    session_info.R
    package_versions.R
  figures/
  tables/
  report/
    report.pdf
    report.md
    report.css
  slides/
    slides.pdf
    slides.html
  session_info.txt
  package_versions.csv
```

The entire pipeline can be reproduced from the project root with:

```r
source("code/run_all.R")
```
