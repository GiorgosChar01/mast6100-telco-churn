dir.create("output", showWarnings = FALSE)
writeLines(c(
  paste("Analysis run:", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  paste("R:", R.version.string),
  "",
  capture.output(print(sessionInfo()))
), "output/session_info.txt")
cat(readLines("output/session_info.txt"), sep = "\n")
