pkgs <- c("caret","dplyr","tidyr","ggplot2","scales","pROC","PRROC","ranger","gbm","e1071","deepnet","MASS","broom","car","gridExtra")
vers <- data.frame(
  package = pkgs,
  version = vapply(pkgs, function(p) as.character(packageVersion(p)), character(1)),
  stringsAsFactors = FALSE
)
write.csv(vers, "output/package_versions.csv", row.names = FALSE)
print(vers, row.names = FALSE)
