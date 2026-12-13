---
title: "Predicting Customer Churn in Telecommunications: A Comparison of Classical and Deep Learning Classifiers"
subtitle: "MAST6100 Machine Learning and Deep Learning with R — Individual Mini Project"
author: "Giorgos Charalampous"
date: "9 December 2026"
---

<div class="title-meta">
Module: MAST6100 &nbsp;|&nbsp; Dataset: IBM Telco Customer Churn &nbsp;|&nbsp;
GitHub: <span class="url">https://github.com/GiorgosChar01/mast6100-telco-churn</span>
</div>

<div class="abstract">
**Abstract.** Customer churn directly affects subscription revenue, so a model that ranks customers by churn risk can support retention decisions. This project uses the public IBM Telco Customer Churn dataset (7,043 customers, 19 predictors, 26.5% churn) to answer two questions: which customer characteristics are associated with churn, and how do classical classifiers and a deep neural network compare out of sample? I compare a logistic GLM (linear and spline specifications), linear discriminant analysis, random forest, gradient boosting, a radial-basis-function support vector machine, and a two-hidden-layer neural network. Models are trained on a stratified 70% split, tuned by cross-validation or out-of-bag error, and evaluated on the remaining 30% using AUC, precision–recall AUC, Brier score, calibration and threshold-based metrics. Gradient boosting performs best (AUC 0.853, 95% CI 0.836–0.870), but a spline GLM is statistically indistinguishable from it (AUC 0.852, p = 0.43), and the linear GLM is only 0.007 AUC behind. The deep network (AUC 0.842) does not improve on the simpler models. Tenure, contract type, fibre-optic internet, electronic-check payment and online security are the dominant signals. The practical recommendation is a well-calibrated GLM or gradient-boosting model, not a deep network, with the decision threshold chosen from the relative cost of missed churners and false alarms.
</div>

# 1. Introduction and research question

Telecommunication markets are saturated, and acquiring a new customer is usually more expensive than retaining an existing one. A churn model is useful only if it supports a decision: which customers should receive a retention offer, and how many false alarms can the business tolerate? This leads to two research questions.

**RQ1 (description).** Which customer account and service characteristics are associated with churn?

**RQ2 (prediction and comparison).** How do a logistic GLM, LDA, random forest, gradient boosting, an SVM and a deep neural network compare in discrimination, calibration and interpretability on customers not used for fitting?

The contribution is a transparent, reproducible comparison rather than a search for the single highest AUC. I report uncertainty, calibration and operating characteristics, and I discuss why a more complex model is not automatically preferable.

# 2. Dataset and preprocessing

## 2.1 Source and sample

The data are the public IBM Telco Customer Churn dataset, distributed through Kaggle and the IBM GitHub repository (IBM, 2019). Each row is one customer; the target `Churn` is Yes/No. The raw file has 7,043 rows and 21 columns: one customer identifier, 19 predictors and the target. This satisfies the brief's minimum of 1,000 observations and 10 predictors. `customerID` is an arbitrary key and is excluded from modelling.

The sample is 26.5% churn (1,869 customers) and 73.5% non-churn (5,174). This imbalance matters: a constant “No” classifier is already 73.5% accurate, so accuracy alone is misleading; AUC, precision–recall AUC and sensitivity/specificity are more informative.

## 2.2 Data quality and preprocessing

There are 22 duplicate rows once the identifier is removed. They are retained because the file has no stable customer key for distinguishing a repeated customer from two different customers with identical characteristics; the duplicate rate is only 0.31%. Eleven `TotalCharges` cells (0.16%) are blank because the field is stored as text in the raw file. After the split, these are imputed with the **training-set median** and the same value is applied to the test set; this avoids leakage. All other predictors are complete, so no observations are removed.

The service variables `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` and `MultipleLines` contain structural levels such as “No internet service” and “No phone service”. These are recoded to “No”: they mean the customer does not have the service, and keeping them as separate levels creates exact linear dependencies among dummy variables. Recoding reduces the design matrix from 30 to 23 columns and makes the coefficients easier to interpret.

A stratified 70/30 split is used: 4,931 customers for training and 2,112 for testing. The churn rates are almost identical (26.55% and 26.52%). Numeric predictors are centred and scaled for the SVM; the neural network uses min–max scaling to [0,1]. Tree models and the GLM use the raw/dummy variables. All preprocessing statistics are learned from the training set only.

<div class="table-caption">**Table 1.** Dataset summary and data-quality checks.</div>

| Item | Value |
|---|---:|
| Customers | 7,043 |
| Predictors (after excluding ID) | 19 |
| Target | Churn: Yes / No |
| Churn rate | 26.5% |
| Missing cells | 11 in TotalCharges (0.16%) |
| Duplicate rows (excluding ID) | 22 (retained) |
| Training / test | 4,931 / 2,112 |
| Training / test churn | 26.55% / 26.52% |

**Limitations of the data.** The data are observational and come from one telecommunications provider; they contain no time dimension, acquisition channel, competitor information or customer lifetime value. The 11 imputed values are negligible, but the sample may not represent other markets. Any causal reading of the coefficients is therefore inappropriate.

# 3. Exploratory analysis

Churn is strongly associated with contract type, tenure, internet service and payment method (Figure 1). Month-to-month customers churn at 42.7%, compared with 11.3% on one-year and 2.8% on two-year contracts. Fibre-optic customers churn at 41.9%, versus 19.0% for DSL and 7.4% for customers with no internet. Electronic-check payers churn at 45.3%, versus 15–19% for the other payment methods. Churn falls monotonically with tenure: 52.9% in the first six months, 28.7% at 13–24 months and 6.6% after 60 months.

<div class="figure-row">
<img src="../figures/churn_by_contract.png" style="width:49%">
<img src="../figures/churn_by_tenure.png" style="width:49%">
</div>
<div class="caption">**Figure 1.** Churn rate by contract type and tenure band. Both variables show large, monotone differences.</div>

Churners have shorter tenure (mean 18.0 vs 37.6 months), pay higher monthly charges (mean \$74.44 vs \$61.27) and have lower total charges (mean \$1,532 vs \$2,553), reflecting their shorter time with the company (Figure 3). The numeric predictors are correlated: tenure and TotalCharges have r = 0.83, and MonthlyCharges and TotalCharges have r = 0.65. This is structural rather than accidental: TotalCharges is approximately tenure times monthly charges. It warns that individual GLM coefficients for these variables will be unstable; tree models and regularisation are better suited to prediction.

<div class="figure-row">
<img src="../figures/churn_by_internet.png" style="width:49%">
<img src="../figures/churn_by_payment.png" style="width:49%">
</div>
<div class="caption">**Figure 2.** Churn rate by internet service and payment method. Fibre-optic service and electronic-check payment are high-risk groups.</div>

<div class="figure-row">
<img src="../figures/numeric_by_churn.png" style="width:100%">
</div>
<div class="caption">**Figure 3.** Tenure, monthly charges and total charges by churn status.</div>

# 4. Methods

## 4.1 Logistic regression (GLM)

For a binary response <i>Y</i><sub>i</sub> ∈ {0,1} and predictors <i>x</i><sub>i</sub>, the logistic model is

<div class="equation">
<i>p</i><sub>i</sub> = 1 / (1 + exp(−<i>x</i><sub>i</sub><sup>T</sup><b>β</b>)),
&nbsp;&nbsp; log(<i>p</i><sub>i</sub> / (1 − <i>p</i><sub>i</sub>)) = <i>x</i><sub>i</sub><sup>T</sup><b>β</b>.
</div>

The coefficients are estimated by maximum likelihood, maximising
Σ<sub>i</sub> [<i>y</i><sub>i</sub> log <i>p</i><sub>i</sub> + (1 − <i>y</i><sub>i</sub>) log(1 − <i>p</i><sub>i</sub>)]. The model assumes independent observations, a correctly specified linear predictor on the log-odds scale, and no severe collinearity. It does not assume normally distributed predictors. I fit a linear specification for interpretable odds ratios and a **spline specification** with natural splines (3 df) for tenure, MonthlyCharges and TotalCharges to relax the linearity assumption. A likelihood-ratio test compares them.

## 4.2 Linear discriminant analysis (LDA)

LDA assumes that <i>x</i> given <i>Y</i> = <i>k</i> is multivariate normal with class-specific mean <b>μ</b><sub>k</sub> and a **common** covariance matrix <b>Σ</b>. The Bayes classifier assigns the class with the largest discriminant

<div class="equation">
δ<sub>k</sub>(<i>x</i>) = <i>x</i><sup>T</sup><b>Σ</b><sup>−1</sup><b>μ</b><sub>k</sub>
− ½ <b>μ</b><sub>k</sub><sup>T</sup><b>Σ</b><sup>−1</sup><b>μ</b><sub>k</sub>
+ log π<sub>k</sub>.
</div>

The decision boundary is linear in <i>x</i>. LDA can be more efficient than logistic regression when its Gaussian assumptions hold, but it is sensitive to non-normal dummy predictors and unequal covariance. It is included as a classical generative benchmark.

## 4.3 Random forest

A random forest averages <i>B</i> deep decision trees. Each tree is grown on a bootstrap sample, and at each split only a random subset of <i>m</i> predictors is considered:

<div class="equation">
<i>f̂</i><sub>RF</sub>(<i>x</i>) = (1/<i>B</i>) Σ<sub>b=1</sub><sup>B</sup> <i>T</i><sub>b</sub>(<i>x</i>).
</div>

Inside each tree, a split is chosen to maximise the weighted decrease in Gini impurity,
<i>G</i> = 1 − Σ<sub>k</sub> <i>p̂</i><sub>k</sub><sup>2</sup>, where <i>p̂</i><sub>k</sub> is the proportion of class <i>k</i> in the node. This is the criterion used by <code>ranger</code> for classification. Random feature selection decorrelates the trees and reduces variance. The out-of-bag (OOB) samples provide an internal estimate of error. I tune <i>m</i> over {2,4,6,8,10}, use 500 trees and a minimum leaf size of 10, and report permutation importance. Random forests capture interactions and nonlinearity without a linearity assumption, but they are less transparent and can be poorly calibrated at the extremes.

## 4.4 Gradient boosting

Gradient boosting builds an additive model

<div class="equation">
<i>F</i><sub>m</sub>(<i>x</i>) = <i>F</i><sub>m−1</sub>(<i>x</i>) + ν <i>h</i><sub>m</sub>(<i>x</i>),
</div>

where each <i>h</i><sub>m</sub> is a small regression tree fitted to the negative gradient (pseudo-residual) of the logistic loss

<div class="equation">
<i>L</i>(<i>y</i>,<i>F</i>) = −[<i>y</i> log <i>p</i> + (1 − <i>y</i>) log(1 − <i>p</i>)],
&nbsp;&nbsp; <i>p</i> = 1 / (1 + <i>e</i><sup>−<i>F</i></sup>).
</div>

For this loss the negative gradient is simply the residual
<i>r</i><sub>i</sub> = <i>y</i><sub>i</sub> − <i>p̂</i><sub>i</sub>, so each new tree is fitted to the current residuals and then added with a small weight. The learning rate ν = 0.01 shrinks each tree; interaction depth is 3, and the number of trees is chosen by 5-fold cross-validation. Boosting can achieve low bias and capture interactions, but it requires careful tuning and is less interpretable; partial-dependence plots are used to describe its behaviour.

## 4.5 Support vector machine (RBF)

The soft-margin SVM solves

<div class="equation">
min<sub><i>w</i>,<i>b</i>,<b>ξ</b></sub> ½ ||<i>w</i>||<sup>2</sup> + <i>C</i> Σ<sub>i</sub> ξ<sub>i</sub>
&nbsp;&nbsp; subject to &nbsp;&nbsp;
<i>y</i><sub>i</sub>(<i>w</i><sup>T</sup><i>φ</i>(<i>x</i><sub>i</sub>) + <i>b</i>) ≥ 1 − ξ<sub>i</sub>,
&nbsp; ξ<sub>i</sub> ≥ 0.
</div>

Its dual is

<div class="equation">
max<sub><b>α</b></sub> Σ<sub>i</sub> α<sub>i</sub> − ½ Σ<sub>i</sub>Σ<sub>j</sub> α<sub>i</sub>α<sub>j</sub><i>y</i><sub>i</sub><i>y</i><sub>j</sub><i>K</i>(<i>x</i><sub>i</sub>,<i>x</i><sub>j</sub>)
&nbsp; subject to &nbsp; 0 ≤ α<sub>i</sub> ≤ <i>C</i>, &nbsp; Σ<sub>i</sub> α<sub>i</sub><i>y</i><sub>i</sub> = 0.
</div>

Only inner products of <i>φ</i>(<i>x</i>) appear, so the kernel trick replaces them with
<i>K</i>(<i>x</i>,<i>x</i>′) = exp(−γ ||<i>x</i> − <i>x</i>′||<sup>2</sup>) without explicitly constructing the high-dimensional feature map. I standardise the predictors and tune <i>C</i> and γ by stratified 5-fold cross-validation on AUC. Class probabilities are obtained by Platt scaling. SVMs are strong in small-to-medium samples but can be sensitive to scaling and probability calibration.

## 4.6 Deep neural network

The deep model is a fully connected feed-forward network with two hidden layers:

<div class="equation">
<i>h</i><sup>(1)</sup> = σ(<b>W</b><sup>(1)</sup><i>x</i> + <b>b</b><sup>(1)</sup>),
&nbsp;&nbsp;
<i>h</i><sup>(2)</sup> = σ(<b>W</b><sup>(2)</sup><i>h</i><sup>(1)</sup> + <b>b</b><sup>(2)</sup>),
&nbsp;&nbsp;
<i>p̂</i> = σ(<b>w</b><sup>(3)T</sup><i>h</i><sup>(2)</sup> + <i>b</i><sup>(3)</sup>),
</div>

where σ(<i>z</i>) = 1 / (1 + <i>e</i><sup>−<i>z</i></sup>). The loss is binary cross-entropy,
−(1/<i>n</i>) Σ<sub>i</sub> [<i>y</i><sub>i</sub> log <i>p̂</i><sub>i</sub> + (1 − <i>y</i><sub>i</sub>) log(1 − <i>p̂</i><sub>i</sub>)]. Backpropagation starts from the output error
δ<sup>(3)</sup> = <i>p̂</i> − <i>y</i> and propagates it backwards:
δ<sup>(<i>l</i>)</sup> = (<b>W</b><sup>(<i>l</i>+1)T</sup>δ<sup>(<i>l</i>+1)</sup>) ⊙ σ′(<b>z</b><sup>(<i>l</i>)</sup>),
so the gradient for a weight matrix is ∂<i>L</i>/∂<b>W</b><sup>(<i>l</i>)</sup> = δ<sup>(<i>l</i>)</sup>(<b>h</b><sup>(<i>l</i>−1)</sup>)<sup>T</sup>.
Weights are updated by mini-batch gradient descent with momentum (learning rate 0.1, momentum 0.5), batch size 100 and a fixed 300 epochs. The hidden sizes (8,4), (16,8) and (32,16) are compared by stratified 5-fold CV; the largest network is selected. The implementation does not use dropout or validation-based early stopping, so the network is regularised only by the modest architecture and the fixed training budget. This is a deliberate limitation: with 4,931 training customers, a very large network would overfit.

## 4.7 Validation and metrics

Models are compared on the held-out 30% test set. Discrimination is measured by AUC and precision–recall AUC (PR-AUC); overall accuracy is reported but is not the primary criterion because of the 26.5% event rate. Probability quality is measured by the Brier score and a calibration slope/intercept from a logistic regression of the outcome on the predicted log-odds. For each model, a classification threshold is chosen on the **training** predictions by Youden's <i>J</i> = sensitivity + specificity − 1, then applied once to test. AUC differences from the linear GLM are tested with DeLong's test. Hyperparameters are tuned on training data only; the test set is not used for model selection.

# 5. Results

## 5.1 Model tuning

The random forest selected <i>m</i> = 2 by OOB AUC (0.841); larger <i>m</i> values were slightly worse. Gradient boosting selected 812 trees by 5-fold CV. The SVM selected an interior point of the extended grid (<i>C</i> = 1, γ = 0.003); the 5-fold CV AUC was 0.836. The neural network compared three architectures by stratified 5-fold CV and selected two hidden layers of 32 and 16 units (CV AUC 0.831) over 16/8 and 8/4.

The linearity test strongly rejects the linear GLM: adding natural splines for tenure, MonthlyCharges and TotalCharges improves the deviance (<i>p</i> &lt; 0.001). The spline GLM raises test AUC from 0.847 to 0.852, so the linear specification is misspecified for prediction, even though it remains useful for description.

## 5.2 Discrimination, calibration and operating characteristics

<div class="table-caption">**Table 2.** Test-set performance. AUC intervals are 95% DeLong intervals; accuracy, sensitivity and specificity are at each model's Youden threshold, selected on OOB predictions for the random forest, cross-validated predictions for GBM and training predictions otherwise. Calibration slope is from a logistic regression of the outcome on the predicted log-odds (1 = perfect).</div>

| Model | AUC (95% CI) | PR-AUC | Brier | Cal. slope | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient boosting | **0.853** (0.836–0.870) | **0.674** | **0.132** | 1.06 | 0.752 | 0.830 | 0.724 |
| GLM (spline) | 0.852 (0.835–0.869) | 0.663 | 0.133 | 0.98 | 0.764 | 0.775 | 0.760 |
| Logistic regression | 0.847 (0.829–0.864) | 0.652 | 0.135 | 1.00 | 0.755 | 0.780 | 0.745 |
| Random forest | 0.846 (0.828–0.864) | 0.666 | 0.135 | 1.23 | 0.725 | 0.832 | 0.687 |
| Deep neural network | 0.842 (0.824–0.860) | 0.642 | 0.137 | 1.05 | 0.737 | 0.811 | 0.710 |
| LDA | 0.837 (0.818–0.855) | 0.637 | 0.140 | 0.88 | 0.747 | 0.786 | 0.733 |
| SVM (RBF) | 0.835 (0.816–0.854) | 0.641 | 0.139 | 1.01 | 0.759 | 0.748 | 0.762 |

Gradient boosting has the highest AUC and PR-AUC, but its advantage over the linear GLM is only **0.007 AUC** (DeLong <i>p</i> = 0.010); the spline GLM is statistically indistinguishable from boosting (0.852 vs 0.853, <i>p</i> = 0.43). The deep network is **worse** than the linear GLM (0.842 vs 0.847, <i>p</i> = 0.010) and does not justify its extra complexity. LDA and SVM are the weakest, consistent with their assumptions and the binary/dummy nature of many predictors.

The AUC intervals overlap substantially and the top four point estimates differ by less than 0.01 AUC, so the practical ranking is ambiguous. DeLong tests still detect small differences: boosting and the spline GLM are each about 0.005–0.007 AUC above the linear GLM (<i>p</i> ≈ 0.010–0.012), while boosting versus the spline GLM is not significant (<i>p</i> = 0.43) and the random forest versus the linear GLM is not significant (<i>p</i> = 0.93). The clear losses are SVM/LDA, about 0.010–0.012 AUC below the linear GLM, and the neural network, about 0.005 AUC below. These intervals are conditional on the fitted models, so they describe test-set sampling variability rather than the additional uncertainty from refitting on a different training sample.

<div class="figure-row">
<img src="../figures/model_auc_comparison.png" style="width:70%">
</div>
<div class="caption">**Figure 4.** Test-set AUC with 95% DeLong intervals. The top four models overlap substantially.</div>

<div class="figure-row">
<img src="../figures/roc_curves.png" style="width:49%">
<img src="../figures/pr_curves.png" style="width:49%">
</div>
<div class="caption">**Figure 5.** ROC and precision–recall curves on the test set. The curves are close; the PR curve is more informative under class imbalance.</div>

Calibration is good for the GLM, spline GLM, gradient boosting, SVM and neural network (slopes 0.98–1.06). A slope above 1 means the predictions are too moderate across the risk range, so the random forest (1.23) is **under-confident**; a slope below 1 means the predictions are too extreme, so LDA (0.88) is **over-confident**. The Brier score ranks the models similarly to AUC, with gradient boosting best and LDA/SVM worst. These diagnostics are the numerical counterpart of the assumptions: the linearity test changes the GLM specification, the VIF explains why some GLM intervals are wide, and the calibration slopes show which models can be used as probabilities rather than only as rankings.

<div class="figure-row">
<img src="../figures/calibration.png" style="width:80%">
</div>
<div class="caption">**Figure 6.** Calibration by deciles of predicted risk. The dashed diagonal is perfect calibration.</div>

At the conventional 0.5 threshold, all models have accuracy near 0.80 but sensitivity only about 0.50, because 0.5 is a high threshold when the event rate is 26.5%. At the out-of-sample Youden thresholds (about 0.22–0.28 for the better models), gradient boosting identifies about 83% of churners while correctly classifying about 72% of non-churners; the random forest reaches 83% sensitivity but only 69% specificity. The choice of threshold is therefore a business decision: a retention campaign with limited capacity should choose a higher threshold (higher precision, lower recall), while a broad campaign should choose a lower one.

## 5.3 What drives churn?

Gradient-boosting importance and partial dependence agree with the EDA. Tenure is the dominant variable (33% relative importance), followed by fibre-optic internet (19%), total charges (8%), electronic-check payment (8%), monthly charges (7%) and contract type (12% combined). Online security and tech support are protective; paperless billing and senior-citizen status are associated with higher risk.

<div class="figure-row">
<img src="../figures/variable_importance.png" style="width:100%">
</div>
<div class="caption">**Figure 7.** Permutation importance (random forest) and relative influence (gradient boosting).</div>

<div class="figure-row">
<img src="../figures/pdp_tenure.png" style="width:49%">
<img src="../figures/pdp_contract.png" style="width:49%">
</div>
<div class="caption">**Figure 8.** Partial dependence for tenure and contract type from gradient boosting. Predicted churn falls steeply over the first two years and is lower on longer contracts.</div>

The linear GLM odds ratios point in the same direction but must be read cautiously. Contract and service variables are strongly associated with churn, yet some confidence intervals are very wide (for example, fibre-optic service) because monthly charges are a deterministic function of the service portfolio and several service indicators are structurally related. The maximum VIF in the full dummy design is above 700; the GLM is therefore a descriptive/predictive benchmark, not a causal model. The forest/boosting importance and partial-dependence curves are more trustworthy for ranking drivers.

<div class="figure-row">
<img src="../figures/glm_odds_ratios.png" style="width:75%">
</div>
<div class="caption">**Figure 9.** Linear GLM odds ratios with 95% confidence intervals. Wide intervals reflect structural collinearity; the figure is descriptive.</div>

# 6. Discussion

## 6.1 Interpretation

The substantive story is stable across models. Long-tenure customers on two-year contracts are much less likely to churn; month-to-month customers, fibre-optic customers, electronic-check payers and customers without online security or tech support are at higher risk. The tenure partial-dependence curve is steepest in the first 12–24 months, which is exactly where retention spending is likely to have the highest marginal return.

The comparison also illustrates the limits of standard techniques. LDA assumes Gaussian predictors and equal covariance; both assumptions are questionable with binary service indicators, and its AUC is 0.010 below the linear GLM. The SVM is sensitive to kernel/scaling choices and its probability calibration is only approximate. The random forest captures interactions but is under-confident at the high-risk end. The deep network is flexible but data-hungry: with 4,931 training customers and 23 predictors, a 32/16 network does not beat a spline GLM, and its calibration is only slightly worse. This is a useful negative result: deep learning is not automatically the best choice for tabular data of this size.

Gradient boosting is the best point estimate, but the gain over the spline GLM is 0.001 AUC and is not statistically distinguishable. The spline GLM is simpler, calibrated, and yields smooth partial effects. For a business that needs a defensible, explainable score, the spline GLM is arguably the better choice; for pure ranking, gradient boosting is reasonable. A linear GLM is only 0.007 AUC behind and is the easiest to communicate, provided its coefficients are not over-interpreted.

## 6.2 Limitations and threats to validity

1. **Observational data.** Associations are not causal. A retention offer may change behaviour in ways the model cannot identify.
2. **Single provider and cross-section.** The data have no time dimension and no competitor or macroeconomic variables; temporal validation and drift monitoring are needed before deployment.
3. **Class imbalance and threshold.** Accuracy is misleading; the operating threshold must reflect the cost of a missed churner versus a false alarm. No cost matrix was supplied.
4. **Structural collinearity.** MonthlyCharges is a function of the service portfolio, and several service indicators are related. GLM coefficients are unstable; VIFs exceed 700 in the full design. Importance and partial dependence are more reliable than individual coefficients.
5. **Model selection and test reuse.** Hyperparameters were tuned on training data, and the test set was used once for comparison. The reported AUCs are optimistic to the extent that the same test set informed the narrative; a nested CV or external validation would be stronger.
6. **Deep learning specification.** The network uses a fixed 300-epoch schedule, no dropout, and a small architecture; a larger tuning budget or a Keras implementation with dropout/early stopping might change its ranking. The conclusion is therefore about this reasonable specification, not about deep learning in general.
7. **GBM tuning.** The tree depth (3) and shrinkage (0.01) were fixed a priori; only the number of trees was tuned by cross-validation. A fuller grid could change the GBM ranking slightly.
8. **Imputation.** Eleven TotalCharges values were median-imputed; the impact is negligible, but multiple imputation would be more principled.

# 7. Conclusion

Churn is predictable at a moderate level: the best model reaches AUC 0.853 and identifies about 83% of churners at a threshold that correctly classifies about 72% of non-churners. The dominant signals are tenure, contract type, fibre-optic internet, electronic-check payment, monthly charges, online security and tech support. A spline GLM is statistically indistinguishable from gradient boosting and is easier to explain; a linear GLM is only slightly worse. The deep neural network does not improve on these models for this tabular dataset. The practical recommendation is to deploy a calibrated GLM or gradient-boosting score, choose the threshold from the retention budget, and monitor calibration and drift over time.

# 8. Reproducibility and GitHub

All code, data and outputs are in the GitHub repository:
<span class="url">https://github.com/GiorgosChar01/mast6100-telco-churn</span>.
The repository contains the raw data, the R pipeline (`code/01_data_prep.R` to `code/05_interpretation.R`), the report source, the five-slide deck and the session information. The analysis is fully scripted; the random seed is 6100, and the data split is stratified. Package versions are recorded in `session_info.txt`; R 4.5.2 was used. The test set is created once in `01_data_prep.R`, and all preprocessing statistics are learned from the training set.

# References

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

Grau, J., Grosse, I., & Keilwagen, J. (2015). PRROC: Computing and visualizing precision-recall and receiver operating characteristic curves in R. *Bioinformatics*, 31(15), 2595–2597.

IBM (2019). Telco Customer Churn [Data set]. IBM GitHub repository. https://github.com/IBM/telco-customer-churn-on-icp4d

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.). Springer.

Kuhn, M. (2008). Building predictive models in R using the caret package. *Journal of Statistical Software*, 28(5), 1–26.

Robin, X., Turck, N., Hainard, A., et al. (2011). pROC: An open-source package for R and S+ to analyze and compare ROC curves. *BMC Bioinformatics*, 12, 77.

Venables, W. N., & Ripley, B. D. (2002). *Modern Applied Statistics with S* (4th ed.). Springer.

Wright, M. N., & Ziegler, A. (2017). ranger: A fast implementation of random forests for high dimensional data in C++ and R. *Journal of Statistical Software*, 77(1), 1–17.
