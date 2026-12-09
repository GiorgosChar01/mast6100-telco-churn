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
