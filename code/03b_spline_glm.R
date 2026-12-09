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
