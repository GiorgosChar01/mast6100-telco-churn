# MAST6100 Individual Mini Project — Telco Customer Churn

**Author:** Giorgos Charalampous  
**Module:** MAST6100 Machine Learning and Deep Learning with R  
**GitHub:** https://github.com/GiorgosChar01/mast6100-telco-churn

## Research question

Can customer account and service characteristics predict churn, and how do a
logistic GLM, LDA, random forest, gradient boosting, a support vector machine and
a deep neural network compare in discrimination, calibration and
interpretability on customers not used for fitting?

## Key findings

- 7,043 customers, 19 predictors, 26.5% churn.
- Gradient boosting: test AUC **0.853** (95% CI 0.836–0.870), PR-AUC **0.676**,
  Brier **0.132**.
- Spline GLM: AUC **0.852**; statistically indistinguishable from boosting
  (DeLong p = 0.43).
- Linear GLM: AUC **0.847**.
- Deep neural network: AUC **0.842**, below the linear GLM (p = 0.010).
- LDA 0.837; SVM 0.836.
- Drivers: tenure, contract type, fibre-optic internet, electronic-check
  payment, monthly charges, online security and tech support.
- Recommendation: deploy a calibrated GLM or gradient-boosting score, choose the
  threshold from the retention budget, and monitor calibration/drift. Deep
  learning is not justified at this sample size.

## Repository contents

| Path | Contents |
|---|---|
| `data/Telco-Customer-Churn.csv` | Raw public dataset (IBM/Kaggle). |
| `data/README.md` | Source, shape, target, missingness and citation. |
| `code/01_data_prep.R` | Cleaning, stratified split, imputation, design matrices. |
| `code/02_eda.R` | EDA tables and figures. |
| `code/03_models.R` | GLM, LDA, random forest, GBM, SVM and deep neural network. |
| `code/03b_spline_glm.R` | Spline GLM (relaxes the linearity assumption). |
| `code/04_diagnostics.R` | Linearity test, VIF, Hosmer–Lemeshow, DeLong. |
| `code/05_interpretation.R` | Partial dependence and GLM odds-ratio plot. |
| `code/run_all.R` | Runs the complete pipeline. |
| `figures/` | Figures used in the report and slides. |
| `tables/` | Model results, tuning, importance and diagnostics. |
| `report/report.pdf` | Final 9-page report. |
| `report/report.md`, `report.css` | Report source and print styles. |
| `slides/slides.pdf` | Five-slide deck. |
| `slides/slides.html` | Slide source. |
| `GITHUB_SETUP.md` | Exact steps to create the public repository and push. |
| `output/` | Intermediate fits and generated outputs (large `.rds` files ignored by Git). |

## Requirements

R 4.5.2 was used. Required packages:

```r
install.packages(c(
  "caret", "dplyr", "tidyr", "ggplot2", "scales", "pROC", "PRROC",
  "ranger", "gbm", "e1071", "deepnet", "MASS", "broom", "car", "gridExtra"
))
```

`deepnet` provides the two-hidden-layer neural network; `ranger` the random
forest; `gbm` gradient boosting; `e1071` the SVM; `pROC`/`PRROC` the ROC and
precision–recall metrics.

## Reproduce

From the project root:

```r
source("code/run_all.R")
```

or run the scripts in order:

```text
Rscript code/01_data_prep.R
Rscript code/02_eda.R
Rscript code/03_models.R
Rscript code/03b_spline_glm.R
Rscript code/04_diagnostics.R
Rscript code/05_interpretation.R
```

The full model run can take 20–40 minutes because the SVM grid and GBM
cross-validation are fitted inside the script. All random operations use seed
`6100`.

## Report and slides

- `report/report.pdf` — 9-page individual report.
- `slides/slides.pdf` — 5-slide summary deck.
- The report includes the GitHub URL, dataset exposition, mathematical
  foundations, assumptions, model comparison, calibration, limitations and
  reproducibility details.

## Data citation

IBM (2019). *Telco Customer Churn* [Data set]. IBM GitHub repository.
https://github.com/IBM/telco-customer-churn-on-icp4d

The dataset is public and commonly used for churn modelling; it contains no
personal names or contact details, only an arbitrary customer ID (removed before
modelling).
