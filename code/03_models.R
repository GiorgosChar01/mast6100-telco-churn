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
