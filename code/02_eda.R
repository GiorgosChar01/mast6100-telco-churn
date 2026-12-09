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
