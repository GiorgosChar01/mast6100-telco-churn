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
