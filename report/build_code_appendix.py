import os, textwrap
root = r"C:\Users\gchar\OneDrive\project01\mast6100_churn_project"
out_md = os.path.join(root, "report", "code_and_supporting_materials.md")

def read(p):
    return open(os.path.join(root, p), encoding="utf-8", errors="replace").read()

parts = []
parts.append("""---
title: "Code and Supporting Materials"
subtitle: "MAST6100 Individual Project — Telco Customer Churn"
author: "Giorgos Charalampous"
date: "14 December 2026"
---

> **Note for the marker.** The Moodle submission box for this assessment accepts only document formats (PDF, DOCX, PPTX and similar), so the `.zip` archive was rejected. This PDF is an audit copy of the same code and supporting materials that are in the public GitHub repository:
>
> **https://github.com/GiorgosChar01/mast6100-telco-churn**
>
> The repository contains the complete runnable pipeline, the raw data, the report source and the slide source. This document contains the README, the data documentation, all analysis scripts, the key result tables and the recorded R/package versions.
""")

parts.append("# 1. Project README\n\n" + read("README.md"))
parts.append("# 2. Data documentation\n\n" + read("data/README.md"))

code_files = [
    ("code/01_data_prep.R", "Data preparation, cleaning, split and design matrices"),
    ("code/02_eda.R", "Exploratory data analysis and figures"),
    ("code/03_models.R", "GLM, LDA, random forest, GBM, SVM and deep neural network"),
    ("code/03b_spline_glm.R", "Spline GLM and linearity comparison"),
    ("code/04_diagnostics.R", "VIF, Hosmer-Lemeshow, DeLong and linearity diagnostics"),
    ("code/05_interpretation.R", "Partial dependence and GLM odds-ratio figures"),
    ("code/run_all.R", "Complete pipeline entry point"),
    ("code/session_info.R", "Session information writer"),
    ("code/package_versions.R", "Package version writer"),
]
parts.append("# 3. Analysis code\n")
for path, desc in code_files:
    parts.append(f"## `{path}`\n\n*{desc}.*\n\n~~~r\n{read(path)}\n~~~\n")

parts.append("# 4. Key result tables\n")
table_files = [
    "tables/model_results.csv",
    "tables/rf_tuning.csv",
    "tables/svm_tuning.csv",
    "tables/dnn_tuning.csv",
    "tables/gbm_top_importance.csv",
    "tables/rf_top_importance.csv",
    "tables/vif.csv",
    "tables/glm_linearity_test.csv",
    "tables/hosmer_lemeshow.csv",
    "tables/delong_gbm_spline.csv",
    "tables/glm_forest_terms.csv",
    "tables/best_confusion_matrix.csv",
]
for path in table_files:
    parts.append(f"## `{path}`\n\n~~~\n{read(path)}\n~~~\n")

parts.append("# 5. Reproducibility information\n")
parts.append("## `session_info.txt`\n\n~~~\n" + read("session_info.txt") + "\n~~~\n")
parts.append("## `package_versions.csv`\n\n~~~\n" + read("package_versions.csv") + "\n~~~\n")

parts.append("""# 6. Repository structure

```
mast6100-telco-churn/
  README.md
  data/
    Telco-Customer-Churn.csv
    README.md
  code/
    01_data_prep.R
    02_eda.R
    03_models.R
    03b_spline_glm.R
    04_diagnostics.R
    05_interpretation.R
    run_all.R
    session_info.R
    package_versions.R
  figures/
  tables/
  report/
    report.pdf
    report.md
    report.css
  slides/
    slides.pdf
    slides.html
  session_info.txt
  package_versions.csv
```

The entire pipeline can be reproduced from the project root with:

```r
source("code/run_all.R")
```
""")

open(out_md, "w", encoding="utf-8").write("\n\n".join(parts))
print(out_md, len("\n\n".join(parts)))
