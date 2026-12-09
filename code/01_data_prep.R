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
