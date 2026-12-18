# Forecasting hourly bike rentals for BikeSouth

[English notebook](Sprint_14_proj.ipynb) · [Original Russian notebook](Sprint_14_proj.ru.ipynb) · [Russian README](README.ru.md) · [Project brief in Russian](Project_explanation.md)

How many bikes will customers rent in a given hour? A warm evening after rain and a dry afternoon can have the same air temperature but very different demand. This project tests whether k-nearest neighbors or a decision tree can capture those differences better than BikeSouth's linear model.

**The tuned decision tree cut test RMSE by 24.2%.** Its mean absolute error was about 206 bikes per hour, down from 313 for the supplied linear regression.

## Results on the held-out data

| Model | RMSE, bikes ↓ | MAE, bikes ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Supplied linear regression | 411.454 | 312.531 | 0.586 |
| Tuned decision tree | **311.735** | **206.080** | **0.763** |

The test set contains 1,752 hours. Only the baseline and the model selected on the training data were evaluated on it.

## Model selection

Both candidates used the same five shuffled folds of the 7,008 training rows. Optuna ran 30 trials per model to minimize mean validation RMSE. The table shows the tuned configurations.

| Model | Mean RMSE ↓ | RMSE standard deviation | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| k-nearest neighbors | 321.207 | 7.393 | 214.275 | 0.753 |
| Decision tree | **315.897** | 9.311 | **211.279** | **0.761** |

The tree had lower mean error and more variation across folds. Its maximum depth was 15, with at least 63 samples per split and 19 per leaf. The shuffled folds measure performance on held-out observations. A future deployment would need a separate check on later dates.

## What the tree used

[`BikeFeatureEngineer`](bike_feature_engineer.py) combines four time flags into a time-of-day category. It also derives temperature bands, distance from 24 °C, the gap between air temperature and dew point, and a high-humidity flag. The pipeline imputes missing values, scales numerical features and one-hot encodes categories.

Temperature, the nighttime indicator and the gap between temperature and dew point were the three highest-ranked features by the fitted tree's impurity-based importance.

## Run the analysis

The notebook reads the two CSV files from the course data host. For an offline run, change the two `load_dataset` arguments in section 2 to the local filenames [ds_s14_train_data.csv](ds_s14_train_data.csv) and [ds_s14_test_data.csv](ds_s14_test_data.csv).

The [original environment](requirements.txt) used Python 3.9. For a fresh Python 3.12 environment, use these versions to keep the same scikit-learn release. Run these commands from the repository root.

```bash
python -m pip install numpy==1.26.4 pandas==2.3.2 scipy==1.14.1 scikit-learn==1.6.1 joblib==1.5.3 optuna==4.9.0
python -m pip install matplotlib==3.9.4 seaborn==0.13.2 phik==0.12.5 jupyterlab
python -m jupyter lab Sprint_14_proj.ipynb
```

The notebook loads `baseline_linear_regression_pipeline.joblib` in section 3. Section 11 saves the fitted tree and checks its RMSE after reloading. Use a working copy to preserve the original artifacts.

## Predict with the supplied tree

Keep `bike_feature_engineer.py` next to `best_dtree_pipeline.joblib`. The saved pipeline expects the renamed input columns from section 2, before feature engineering. With `X_test` available in the notebook, run

```python
import joblib
from bike_feature_engineer import BikeFeatureEngineer

tree = joblib.load("best_dtree_pipeline.joblib")
print(tree.predict(X_test.head()))
```

The supplied pipelines use scikit-learn 1.6.1. Load only trusted Joblib files.
