# Data

## Source

- **Dataset:** IBM Telco Customer Churn
- **Public copies:** IBM GitHub repository and Kaggle
- **URL used:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Accessed:** 9 December 2026
- **Citation:** IBM (2019). Telco Customer Churn [Data set]. IBM GitHub repository.

## Shape and variables

- 7,043 rows, one per customer.
- 21 columns: `customerID`, 19 predictors, and the binary target `Churn` (Yes/No).
- Numeric predictors: `tenure`, `MonthlyCharges`, `TotalCharges`.
- Categorical predictors: gender, SeniorCitizen, Partner, Dependents, PhoneService,
  MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
  TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling,
  PaymentMethod.
- `customerID` is an arbitrary key and is removed before modelling.

## Quality

- Target balance: 1,869 churn (26.5%) and 5,174 non-churn (73.5%).
- 22 duplicate rows after removing `customerID`; they are retained because there is no stable customer key to distinguish repeated customers from different customers with identical values.
- 11 blank `TotalCharges` cells (0.16%). They are converted to `NA` and imputed
  with the **training-set median** after the split; the same value is used in the
  test set.
- Service levels "No internet service" and "No phone service" are recoded to
  "No" to remove structural dummy-variable dependencies.

## Ethics and limitations

The data are observational and supplied for analytics education. They contain no
names, addresses or payment details. The sample is from one telecommunications
provider and is not a probability sample of all customers; results should not be
generalised without external validation. No causal claims are made.
