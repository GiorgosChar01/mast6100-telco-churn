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
