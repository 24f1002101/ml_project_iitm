# Heavy Equipment Selling Price Prediction

## Project Overview

This project focuses on predicting the selling price of heavy equipment using machine learning and advanced feature engineering.

The project was developed as part of the Kaggle **Heavy Equipment Selling Price Prediction Challenge**. The objective is to accurately predict equipment selling prices based on historical transactions, equipment specifications, manufacturing year, operational usage, geographical information, and product configurations.

The final solution combines XGBoost and LightGBM regressors using a weighted ensemble to minimize the Root Mean Squared Logarithmic Error (RMSLE).

---

## Project Objectives

- Perform Exploratory Data Analysis (EDA) to understand the dataset.
- Identify relationships between equipment characteristics and selling prices.
- Handle missing values and inconsistent data.
- Engineer meaningful temporal and historical features.
- Apply appropriate categorical encoding techniques.
- Perform feature selection using Mutual Information.
- Train and compare multiple regression models.
- Optimize model performance through hyperparameter tuning.
- Build a weighted ensemble model for final predictions.

---

## Dataset

The dataset is provided through the Kaggle competition.

**Competition:** [Heavy Equipment Selling Price Prediction Challenge](https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge)

### Dataset Files

| File | Description |
|---|---|
| `train.csv` | Training data containing features and target values |
| `test.csv` | Test data for generating predictions |
| `metadata.csv` | Additional information about dataset features |
| `sample_submission.csv` | Required submission format |

### Dataset Details

- Training samples: 138,701
- Testing samples: 15,000
- Target variable: `TargetValue`
- Problem type: Supervised Machine Learning — Regression
- Evaluation metric: RMSLE

### Important Features

- `TransactionID`
- `AssetID`
- `ProductConfigID`
- `ManufactureYear`
- `TransactionDate`
- `OperationalHoursMeter`
- `AssetScaleFactor`
- `UtilizationTier`
- `RegionCode`
- `VendorPartnerID`
- `Spec_FullDescriptor`
- `Spec_BaseClass`
- `Spec_SubClass`
- `FunctionalClassification`

---

## Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing, feature selection and model tuning |
| XGBoost | Gradient boosting regression |
| LightGBM | Gradient boosting regression |
| Regular Expressions | Extracting numerical specifications |
| Jupyter Notebook | Development and experimentation |
| Kaggle | Model development and competition submission |

---

## Project Workflow

```mermaid
flowchart TD
    A[Data Collection] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning]
    C --> D[Feature Engineering]
    D --> E[Historical Price Features]
    E --> F[Categorical Encoding]
    F --> G[Missing Value Imputation]
    G --> H[Feature Selection Experiment]
    H --> I[Model Training]
    I --> J[Hyperparameter Tuning]
    J --> K[XGBoost and LightGBM Ensemble]
    K --> L[Final Predictions]
    L --> M[Kaggle Submission]
```

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the
distribution, quality, and relationships of different features
within the dataset.

The analysis includes:

- Missing value analysis.
- Numerical and categorical feature analysis.
- Manufacturing year distribution.
- Asset age distribution.
- Equipment utilization analysis.
- Operational hours analysis.
- Selling price distribution across equipment categories.
- Regional transaction volume and median selling prices.
- Relationship between asset age and selling price.
- Cardinality analysis of categorical features.
- Monthly, quarterly, and weekday selling price trends.

Matplotlib was used to create histograms, bar charts, box plots,
line charts, and hexbin density plots.

---

## Data Cleaning and Preprocessing

The following preprocessing techniques were implemented:

- Replaced invalid manufacturing years such as `1000` and
  `1001` with missing values.
- Replaced negative asset ages with missing values.
- Filled missing utilization tiers with `Low`.
- Created missing value indicator features.
- Applied median imputation using training data statistics.
- Used zero as a fallback for columns without a valid median.
- Clipped operational hours at 20,000 to reduce the influence
  of extreme values.
- Removed raw identifiers and transaction dates from the final
  model inputs after extracting useful features.

### Categorical Encoding

Different encoding techniques were applied depending on the
nature and cardinality of the features.

| Encoding Technique | Application |
|---|---|
| Ordinal Encoding | UtilizationTier |
| One-Hot Encoding | DataOriginCode, CabinType |
| Target Encoding | High-cardinality categorical features |
| Manual Ordinal Mapping | AssetScaleFactor |

#### Utilization Tier Mapping

| Category | Encoded Value |
|---|---:|
| Low | 0 |
| Medium | 1 |
| High | 2 |

#### Asset Scale Factor Mapping

| Category | Encoded Value |
|---|---:|
| Mini | 0 |
| Compact | 1 |
| Small | 2 |
| Medium | 3 |
| Large / Medium | 4 |
| Large | 5 |

Scikit-learn's `Pipeline` and `ColumnTransformer` were used
to organize the preprocessing workflow.

---

## Feature Engineering

Feature engineering is one of the key components of this project.

### 1. Date-Based Features

The following features were extracted from `TransactionDate`:

- `TransactionYear`
- `TransactionMonth`
- `TransactionDay`
- `TransactionDOW`
- `TransactionQuarter`

These features help capture temporal patterns and seasonal
variations in equipment selling prices.

### 2. Asset Age

Asset age was calculated using the transaction year and
manufacturing year.

```python
AssetAge = TransactionYear - ManufactureYear
```

This feature helps the model capture the relationship between
equipment age and selling price.

### 3. Average Specification

Numerical values were extracted from the
`FunctionalClassification` column using regular expressions.

If multiple numerical values were present, the average of the
first two values was calculated.

The extracted information was stored in:

```python
Avg_specification
```

### 4. Missing Value Indicators

Binary indicator features were created to preserve information
about missing values.

```python
0 = Value is present
1 = Value is missing
```

This allows the model to learn whether missing information
itself is associated with equipment selling prices.

### 5. Historical Price Features

Historical transaction information was used to create
additional predictive features for both `AssetID` and
`ProductConfigID`.

| Feature | Description |
|---|---|
| `asset_hist_count` | Number of previous asset transactions |
| `asset_hist_mean_price` | Historical average asset price |
| `asset_last_price` | Most recent recorded asset price |
| `asset_days_since_last` | Days since the previous asset transaction |
| `config_hist_count` | Number of previous configuration transactions |
| `config_hist_mean_price` | Historical average configuration price |
| `config_last_price` | Most recent configuration price |
| `config_days_since_last` | Days since the previous configuration transaction |

Transactions were sorted chronologically to construct
historical features.

These features were among the most informative predictors
identified during Mutual Information analysis.

---

## Target Transformation

The target variable was transformed using a logarithmic
transformation.

```python
y_train_log = np.log1p(y_train)
```

This transformation helps reduce the influence of large
target values and aligns model training with the competition's
RMSLE evaluation metric.

After prediction, the original price scale was restored using:

```python
predictions = np.expm1(predictions_log)
```

Negative predictions were clipped to zero.

---

## Feature Selection

Mutual Information Regression was used to measure the
relationship between individual features and the target variable.

```python
from sklearn.feature_selection import mutual_info_regression
```

### Top Features Based on Mutual Information

| Feature | Mutual Information Score |
|---|---:|
| config_last_price | 0.834480 |
| config_hist_mean_price | 0.806501 |
| ProductConfigID | 0.770892 |
| Spec_FullDescriptor | 0.768804 |
| Spec_BaseClass | 0.479291 |
| Avg_specification | 0.355994 |
| Spec_SubClass | 0.200921 |
| AssetScaleFactor | 0.157058 |
| Spec_VariantModifier | 0.127284 |
| AssetAge | 0.117252 |

Features with a Mutual Information score greater than or equal
to `0.011497` were selected.

A total of **47 features** were retained during this experiment.

### Feature Selection Results

| Experiment | Cross-Validation Score |
|---|---:|
| XGBoost with selected features | 0.217303 |
| XGBoost with all features | 0.214260 |

Since the model trained using all features achieved a lower
error, feature selection was not applied to the final models.

This experiment demonstrates that removing less informative
individual features does not necessarily improve the overall
performance of a machine learning model.

---

## Machine Learning Models

The following regression models were explored:

### 1. Mean-Based Baseline

A simple baseline submission was generated using the mean
selling price from the training dataset.

### 2. Linear Regression

Linear Regression was implemented as a traditional regression
model for experimentation and comparison.

### 3. Ridge Regression

Ridge Regression was trained using standardized features
and optimized using `GridSearchCV`.

- Best alpha: `1`
- Holdout RMSLE: `0.278013`

### 4. XGBoost Regressor

XGBoost was trained to capture complex nonlinear relationships
between equipment characteristics and selling prices.

Hyperparameter tuning was performed using `RandomizedSearchCV`.

### 5. LightGBM Regressor

LightGBM was implemented as another gradient boosting model
to improve predictive performance and complement XGBoost.

Hyperparameter tuning was also performed using
`RandomizedSearchCV`.

---

## Hyperparameter Tuning

Randomized Search Cross-Validation was used to identify
effective hyperparameter combinations for XGBoost and LightGBM.

### Tuning Configuration

- Random state: `42`
- Validation split: `5%`
- Randomized search iterations: `8`
- Cross-validation folds: `2`
- Scoring: Negative Root Mean Squared Error on log-transformed targets

### Best XGBoost Search Parameters

| Parameter | Value |
|---|---:|
| n_estimators | 800 |
| learning_rate | 0.05 |
| max_depth | 8 |
| subsample | 0.8 |
| colsample_bytree | 0.7 |
| min_child_weight | 3 |
| reg_alpha | 0.1 |
| reg_lambda | 1.0 |

### Best LightGBM Search Parameters

| Parameter | Value |
|---|---:|
| n_estimators | 800 |
| learning_rate | 0.05 |
| max_depth | 8 |
| num_leaves | 63 |
| subsample | 0.9 |
| colsample_bytree | 0.8 |
| min_child_samples | 20 |
| reg_alpha | 0 |
| reg_lambda | 1.0 |

---

## Model Performance

Lower RMSLE values indicate better predictive performance.

| Model | Evaluation Type | Score |
|---|---|---:|
| XGBoost — Selected Features | Cross-validation | 0.217303 |
| XGBoost — All Features | Cross-validation | 0.214260 |
| LightGBM — All Features | Cross-validation | 0.214575 |
| Ridge Regression | Holdout validation | 0.278013 |

The cross-validation scores represent RMSE calculated on
log-transformed target values.

XGBoost achieved a slightly lower cross-validation error
than LightGBM. Therefore, a higher weight was assigned to
XGBoost in the final ensemble.

An earlier Kaggle submission achieved a public leaderboard
score of **0.20008**, as recorded during experimentation.

---

## Final Model Configuration

Both gradient boosting models were trained with a maximum of
6,000 estimators, a smaller learning rate, and early stopping
to further improve predictive performance.

| Parameter | XGBoost | LightGBM |
|---|---:|---:|
| n_estimators | 6000 | 6000 |
| learning_rate | 0.02 | 0.02 |
| max_depth | 8 | -1 |
| subsample | 0.85 | 0.85 |
| colsample_bytree | 0.8 | 0.8 |
| reg_alpha | 0.1 | 0.1 |
| reg_lambda | 1.5 | 1.5 |
| Early stopping rounds | 100 | 100 |
| Best iteration reported | 5464 | 5381 |

---

## Final Ensemble Model

The final predictions were generated by combining XGBoost
and LightGBM using weighted averaging in logarithmic space.

| Model | Ensemble Weight |
|---|---:|
| XGBoost | 75% |
| LightGBM | 25% |

### Ensemble Implementation

```python
pred_xgb_log = xgb_final.predict(X_test)

pred_lgbm_log = lgbm_final.predict(
    X_test,
    num_iteration=lgbm_final.best_iteration_
)

blend_log = (
    0.75 * pred_xgb_log +
    0.25 * pred_lgbm_log
)

pred_final = np.clip(
    np.expm1(blend_log),
    0,
    None
)
```

The ensemble combines the predictive capabilities of both
gradient boosting models while assigning greater importance
to XGBoost based on the observed cross-validation results.

---

## Evaluation Metric

The competition uses Root Mean Squared Logarithmic Error
(RMSLE) as its evaluation metric.

$$
RMSLE = \sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
\left(
\log(1+\hat{y}_i)-\log(1+y_i)
\right)^2
}
$$

Where:

- $n$ represents the number of observations.
- $y_i$ represents the actual selling price.
- $\hat{y}_i$ represents the predicted selling price.

RMSLE measures differences between actual and predicted
values on a logarithmic scale, making it useful for price
prediction problems with widely varying target values.

---

## Repository Structure

```text
Heavy-Equipment-Selling-Price-Prediction/
│
├── notebook.ipynb
├── README.md
└── submission.csv
```

The competition dataset can be downloaded separately
from Kaggle.

---

## Installation and Usage

### Step 1: Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn xgboost lightgbm kagglehub notebook
```

### Step 2: Download the Dataset

Download the dataset from the Kaggle competition page:

[Heavy Equipment Selling Price Prediction Challenge](https://www.kaggle.com/competitions/heavy-equipment-selling-price-prediction-challenge)

### Step 3: Open the Notebook

```bash
jupyter notebook notebook.ipynb
```

The notebook was originally developed in the Kaggle environment.

If running locally, update the `/kaggle/input/` and
`/kaggle/working/` file paths according to your local
dataset location.

### Step 4: Run the Notebook

Execute the notebook cells sequentially to perform:

1. Data loading and exploration.
2. Data cleaning.
3. Feature engineering.
4. Historical feature generation.
5. Data preprocessing.
6. Feature selection experiments.
7. Model training.
8. Hyperparameter tuning.
9. Ensemble prediction.
10. Submission file generation.

Training the final gradient boosting models may require
significant computational time.

---

## Submission Format

The final predictions are saved in `submission.csv`.

```python
submission = pd.DataFrame({
    'TransactionID': test_ids,
    'TargetValue': pred_final
})

submission.to_csv('submission.csv', index=False)
```

### Sample Predictions

| TransactionID | TargetValue |
|---|---:|
| 1139307 | 65368.58 |
| 1139419 | 80466.86 |
| 1139522 | 32449.66 |
| 1139684 | 20981.06 |

---

## Key Learnings

Through this project, I gained practical experience in:

- Working with large real-world datasets.
- Performing exploratory data analysis.
- Handling missing values and inconsistent data.
- Engineering meaningful numerical and categorical features.
- Creating historical transaction-based features.
- Handling high-cardinality categorical variables.
- Implementing target encoding.
- Performing Mutual Information-based feature selection.
- Comparing multiple machine learning models.
- Optimizing models through hyperparameter tuning.
- Implementing early stopping.
- Building weighted ensemble models.
- Evaluating regression models using RMSLE.
- Participating in Kaggle machine learning competitions.

---

## Future Improvements

- Experiment with CatBoost Regressor.
- Implement time-based cross-validation.
- Generate target-dependent historical features within
  validation folds to reduce potential data leakage.
- Fit preprocessing transformations independently within
  each cross-validation fold.
- Optimize ensemble weights using validation predictions.
- Explore Bayesian hyperparameter optimization using Optuna.
- Implement SHAP for model explainability.
- Explore stacking and additional ensemble techniques.
- Deploy the trained model as a price prediction application.

---

## Conclusion

This project demonstrates an end-to-end machine learning
approach for predicting heavy equipment selling prices.

By combining exploratory data analysis, historical transaction
features, advanced categorical encoding, logarithmic target
transformation, hyperparameter tuning, and ensemble learning,
the project explores effective techniques for solving a
real-world regression problem.

The final solution uses a weighted ensemble of XGBoost
and LightGBM to generate equipment selling price predictions.

---

## Author

**Mohan Babu Alam**

Machine Learning | Data Science | Python

---

If you found this project useful, consider giving this
repository a star!
