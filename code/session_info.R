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
