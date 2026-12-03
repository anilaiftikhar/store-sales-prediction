# 📊 Store Sales Forecasting | Machine Learning

An end-to-end retail sales forecasting project using Python and Machine Learning to predict daily sales across 1,115 stores. This project explores historical sales patterns, promotional activities, store characteristics, calendar effects, and competition-related features to develop a predictive model.

## 1. Business Problem

Retail businesses need reliable sales forecasts to make effective operational and financial decisions. Inaccurate demand forecasting can create two major problems:

- **Overstocking:** Excess inventory increases storage costs, ties up working capital, and creates potential waste.
- **Understocking:** Insufficient inventory leads to missed sales opportunities and reduced customer satisfaction.

Retailers therefore need a forecasting approach that considers historical demand, promotions, seasonal patterns, store-level characteristics, and other operational factors.

## 2. Project Objectives

The main objectives of this project are to:

- Analyze historical sales patterns across retail stores.
- Identify relationships between sales, promotions, holidays, and store operations.
- Investigate seasonal and day-of-week sales variations.
- Explore store-level characteristics and competitive conditions.
- Engineer useful time-based and store-related features.
- Develop a machine learning model for daily sales prediction.
- Evaluate model performance using a chronological validation strategy.
- Generate sales predictions for the competition test dataset.

## 3. Dataset Overview

The project uses the **Rossmann Store Sales** dataset from Kaggle.

**Dataset source:** [Rossmann Store Sales – Kaggle Competition](https://www.kaggle.com/competitions/rossmann-store-sales/data)

The dataset contains information about 1,115 stores, historical daily sales, promotions, operating status, holidays, and store characteristics.

### Dataset files

| File | Description |
|---|---|
| `train.csv` | Historical store-level daily sales records |
| `test.csv` | Records for which sales predictions are required |
| `store.csv` | Store characteristics and competition information |

### Important variables

| Feature | Description |
|---|---|
| `Store` | Unique store identifier |
| `Sales` | Daily sales; prediction target |
| `Customers` | Daily customer count |
| `Open` | Whether the store was operating |
| `Promo` | Indicates an active promotion |
| `StateHoliday` | State holiday information |
| `SchoolHoliday` | School holiday indicator |
| `StoreType` | Store classification |
| `Assortment` | Product assortment category |
| `CompetitionDistance` | Distance to the nearest competitor |
| `Promo2` | Participation in a continuing promotion program |

The `Customers` variable was excluded from final modeling because it is unavailable in the test dataset and would not be available when making the intended predictions.

## 4. Tools and Technologies

- **Python:** Main programming language
- **Pandas & NumPy:** Data manipulation and numerical analysis
- **Matplotlib & Seaborn:** Exploratory data visualization
- **Scikit-learn:** Data preprocessing, model development, and evaluation
- **Jupyter Notebook / Google Colab:** Development environment

## 5. Project Workflow

### Phase 1 — Data Understanding and Cleaning

- Inspected dataset dimensions, data types, missing values, and distributions.
- Examined store operating status and zero-sales observations.
- Investigated missing competition and promotional information.
- Reviewed potential outliers before deciding whether they represented genuine high-demand observations.

### Phase 2 — Exploratory Data Analysis

The EDA investigated several factors associated with daily sales:

**Promotional activity:** Average sales were approximately 7,991 on promotional days compared with 4,406 on non-promotional days.

**Day of the week:** Sales differed considerably across weekdays. Sunday initially appeared to have low sales because many stores were closed. Among open stores, Sunday had the highest average sales, approximately 8,225.

**Holidays:** State holidays were strongly associated with store closures. School holidays showed somewhat higher average sales, although this relationship should not be interpreted as causal.

**Seasonality:** December consistently showed the highest average sales among open stores, suggesting an important seasonal pattern.

**Customer traffic:** Customer count and sales had a positive correlation of approximately 0.82. However, customer count was excluded from the final prediction model because it was unavailable in the test dataset.

**Store-level characteristics:** Sales varied substantially across stores, motivating the inclusion of store characteristics in the modeling process.

### Phase 3 — Feature Engineering

The project created additional predictive features, including:

- Year, month, day, and week of year.
- Competition age in months.
- Indicators for missing competition information.
- Active Promo2 indicators based on promotional intervals.
- Encoded categorical features for holidays, store types, assortment, and promotional intervals.

The datasets were joined using the `Store` identifier.

### Phase 4 — Chronological Validation

Instead of using a random train-validation split, the project used a chronological out-of-time validation strategy.

- **Cutoff date:** May 31, 2015.
- Historical observations before the cutoff were used for training.
- Observations after the cutoff were used for validation.

This approach was selected to better reflect the forecasting scenario and reduce temporal data leakage.

### Phase 5 — Preprocessing

- Handled missing competition-related values.
- Created missing-value indicators.
- Applied one-hot encoding to categorical variables.
- Aligned training, validation, and test feature columns.
- Excluded unavailable prediction-time information, particularly `Customers`.

### Phase 6 — Machine Learning

The final model was:

**HistGradientBoostingRegressor**

Final model configuration:

- `max_iter`: 500
- `learning_rate`: 0.05
- `max_leaf_nodes`: 31
- `l2_regularization`: 1.0
- `random_state`: 42

The model was selected to capture nonlinear relationships in tabular retail data while supporting missing values.

## 6. Model Evaluation

The final model was evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

| Model | Validation MAE | Validation RMSE |
|---|---:|---:|
| Mean Baseline | ~2,687 | ~3,101 |
| HistGradientBoostingRegressor | **1,043.46** | **1,466.13** |

The final model reduced validation MAE by approximately **61% compared with the mean baseline**.

These metrics represent performance on the project's chronological validation set, not the unseen Kaggle test dataset.

## 7. Business Insights

The analysis produced several useful findings:

1. **Promotional activity:** Promotional days had substantially higher average sales than non-promotional days.
2. **Sunday sales:** Open stores recorded particularly high average sales on Sundays, despite widespread Sunday closures.
3. **Seasonality:** December consistently showed the highest average sales, highlighting the importance of seasonal demand planning.
4. **Store differences:** Average sales varied considerably between stores, supporting the use of store-level characteristics in forecasting.
5. **Competition:** Competitive proximity showed associations with sales, although the relationship was not consistently linear.

These are observational findings and should not be interpreted as proof of causation.

## 8. Business Recommendations

Based on the analysis:

- Prepare inventory and staffing plans ahead of December's higher-demand period.
- Consider promotional schedules when planning inventory and operational capacity.
- Evaluate Sunday staffing and inventory requirements using store operating patterns.
- Account for differences between individual stores rather than applying one uniform demand estimate.
- Use sales forecasts as decision-support inputs alongside operational knowledge and current business conditions.

## 9. Final Prediction and Submission

The final model was applied to the competition test dataset.

Additional prediction rules were applied:

- Negative sales predictions were clipped to zero.
- Predictions for closed stores were set to zero.

The resulting predictions were exported as `submission.csv`, containing the required `Id` and `Sales` columns.

## 10. Repository Structure

```text
store-sales-prediction/
│
├── README.md
├── notebooks/
│   └── store_sales_prediction.ipynb
│
├── data/
├── assets/
│
└── outputs/
    └── submission.csv
```

The raw Kaggle dataset files are not included in this repository. Download them from the official competition page.

## 11. How to Reproduce

1. Download the dataset from the [Kaggle competition page](https://www.kaggle.com/competitions/rossmann-store-sales/data).
2. Place the dataset files in the appropriate data directory.
3. Open `notebooks/store_sales_prediction.ipynb` in Jupyter Notebook or Google Colab.
4. Install the required Python libraries.
5. Run the notebook cells in sequence.
6. Review the validation results and generated predictions.

## 12. Limitations and Future Improvements

- The available historical data limits the validation period to June–July 2015.
- Customer count is strongly related to sales but is unavailable in the test dataset, so it cannot be used as a final prediction feature.
- Observed relationships between promotions, holidays, competition, and sales do not establish causation.
- Further validation across additional time periods would provide stronger evidence of model generalization.
- Future work could explore additional forecasting models, feature selection, and systematic hyperparameter optimization.

---

**Project Focus:** Retail Analytics | Exploratory Data Analysis | Feature Engineering | Time-Based Validation | Machine Learning | Sales Forecasting

**Model:** HistGradientBoostingRegressor  
**Validation MAE:** 1,043.46  
**Validation RMSE:** 1,466.13
