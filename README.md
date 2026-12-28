# Student Social Media & Mental Health Prediction

An educational machine-learning project that explores how students' social-media habits and daily routines relate to a mental-health score. It combines a Jupyter notebook for data analysis and model development with a FastAPI prediction service and a browser-based form.

> **Important:** This is an ML-based educational and awareness tool, not a clinical assessment. Its predictions must not be used to diagnose a condition or replace professional mental-health advice.

## Table of Contents

- [Live Demo](#live-demo)
- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Preprocessing and Feature Engineering](#preprocessing-and-feature-engineering)
- [Model Experiments and Results](#model-experiments-and-results)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Final Model](#final-model)
- [Application Architecture](#application-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Deployment Notes](#deployment-notes)
- [Possible Future Improvements](#possible-future-improvements)
- [Disclaimer](#disclaimer)
- [Author and Acknowledgements](#author-and-acknowledgements)

## Live Demo

[Open Live Application](https://mental-health-score-1-7tu7.onrender.com/)

Note: The application is hosted on Render's free tier. If the service is inactive, its first startup may take approximately 1 minute. Please wait for the application to load.

## Project Overview

Students' social-media usage is one part of a broader daily routine that also includes sleep, study, physical activity, and perceived stress. These factors can be explored together to understand associations in a dataset; the analysis does not establish that one behavior causes a particular mental-health outcome.

This project trains regression models to estimate the dataset's `Mental_Health_Score` from student and lifestyle inputs. The web application accepts those inputs and displays a predicted score and a descriptive signal. It is intended to make a small ML experiment accessible through an interactive interface and to support learning about data analysis, preprocessing, regression, and API integration.

## Objectives

- Analyze student social-media usage and its relationship to the recorded mental-health score.
- Explore associations between stress, sleep, physical activity, study habits, and the target.
- Train and compare machine-learning regression models.
- Package preprocessing and prediction into a reusable scikit-learn pipeline.
- Expose predictions through a FastAPI backend and a user-friendly web form.

## Dataset

The repository includes **Student Social Media And Mental Health Impact.csv**.

| Dataset detail | Value |
|---|---|
| Records in the CSV | 5,000 |
| Source columns | 13 |
| Target | `Mental_Health_Score` |
| Missing values in the inspected CSV | 0 |
| Duplicate rows in the inspected CSV | 2 |
| Rows after the notebook removes duplicates | 4,998 |

The dataset's original source and license are not documented in the repository.

### Input fields

| Dataset column | Meaning |
|---|---|
| `Age` | Student age in years |
| `Gender` | Recorded gender category |
| `Country` | Recorded country; less frequent values are grouped for modeling |
| `Academic_Level` | Academic level |
| `Most_Used_Platform` | Most-used social-media platform |
| `Purpose_Of_Use` | Primary recorded purpose of use |
| `Avg_Daily_Usage_Hours` | Average daily social-media usage in hours |
| `Daily_Unlocks` | Number of daily phone unlocks |
| `Study_Hours` | Study hours per day |
| `Sleep_Hours_Per_Night` | Sleep hours per night |
| `Physical_Activity_Hours` | Physical activity hours per day |
| `Stress_Level` | Ordered stress category |
| `Mental_Health_Score` | Numeric target predicted by the regression model |

The six numeric predictor columns are `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Study_Hours`, `Sleep_Hours_Per_Night`, and `Physical_Activity_Hours`. The categorical predictors are `Gender`, `Country`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, and `Stress_Level`. `Mental_Health_Score` is the numeric target, not an input feature.

For training, the notebook derives `Grouped_country` from `Country` and uses it instead of the original country column. Consequently, the model pipeline receives 12 predictors, including this derived country feature, and excludes the target.

## Exploratory Data Analysis

The notebook uses Pandas, Matplotlib, and Seaborn for inspection and visualization. Its analyses include:

- DataFrame shape, column types, descriptive statistics, and missing-value counts.
- Duplicate detection (two duplicate rows are reported in the source data).
- A histogram with a KDE curve for `Mental_Health_Score`.
- A correlation heatmap for numeric columns.
- Stress-level counts and a stress-level versus score box plot.
- Scatter plots of average daily usage and sleep hours against the score, colored by stress level.
- Most-used-platform frequency counts.
- An IQR-based outlier count for numeric columns.

In the notebook's IQR check, `Study_Hours` has 2 flagged values and `Physical_Activity_Hours` has 22; the other inspected numeric columns have 0. This check is an exploratory count, not a claim that those observations are erroneous. The notebook contains inline chart outputs; the repository does not include separately exported chart image files.

## Preprocessing and Feature Engineering

The notebook applies these steps before and during model fitting:

1. Remove duplicate rows with `drop_duplicates()`.
2. Clip `Physical_Activity_Hours` to the interval 0–24.
3. Create `Grouped_country`, retaining the ten most frequent country values and mapping other values to `Other`.
4. Split the data into training and test sets with a 70:30 ratio and `random_state=42`.
5. Apply `np.log1p` to `Study_Hours`, followed by `StandardScaler`. The log transform reduces the influence of skew before scaling.
6. Scale the other numeric predictors with `StandardScaler`.
7. Encode `Stress_Level` ordinally: `Low = 0`, `Medium = 1`, `High = 2`, `Very High = 3`.
8. One-hot encode `Gender`, `Academic_Level`, `Most_Used_Platform`, `Grouped_country`, and `Purpose_Of_Use`. The encoder uses `handle_unknown="ignore"`.
9. Combine the transformations with a `ColumnTransformer` and each estimator in a scikit-learn `Pipeline`.

Keeping preprocessing and the estimator in one pipeline allows the same transformations to be fitted with training data and then applied to test or prediction inputs.

## Model Experiments and Results

The notebook evaluates Linear Regression, a default Random Forest, K-Nearest Neighbors (KNN), a tuned Random Forest, Gradient Boosting, and Extra Trees. These are regression results; **R² is not classification accuracy**.

| Model | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.739794 | 0.536178 | 0.676032 |
| Random Forest (Default) | 0.877749 | 0.347168 | 0.463378 |
| Random Forest (Tuned) | 0.871038 | 0.357946 | 0.475927 |
| KNN | 0.840023 | 0.383573 | Not calculated |
| Gradient Boosting | 0.787382 (5-fold CV) | 0.449243 (5-fold CV) | Not calculated |
| Extra Trees | **0.914565** | **0.273180** | **0.387370** |

The Gradient Boosting values above are five-fold cross-validation means over the training split, not test-set measurements. The notebook does not calculate an RMSE for KNN or Gradient Boosting. Extra Trees has the best reported test-set R² and lowest test-set MAE and RMSE among the evaluated models.

The tuned Extra Trees search reports a best five-fold cross-validation R² of **0.890893**. This CV score and the final test-set metrics are different evaluation results and should not be compared as if they were measured on the same data.

### Regression metrics

- **R² Score:** Measures how much target variation is explained by a regression model relative to a mean-value baseline. It is not a classification accuracy percentage.
- **Mean Absolute Error (MAE):** Average absolute difference between predicted and observed scores, in target-score units.
- **Root Mean Squared Error (RMSE):** Square root of the average squared prediction error, in target-score units; larger errors contribute more heavily than with MAE.

## Hyperparameter Tuning

The notebook uses `RandomizedSearchCV` with five-fold cross-validation, R² scoring, `random_state=42`, and parallel jobs (`n_jobs=-1`) for both searches.

### Random Forest

The Random Forest search samples 15 configurations from these ranges:

| Parameter | Search values |
|---|---|
| `n_estimators` | 200, 300, 500 |
| `max_depth` | 5, 8, 10, 15, 20 |
| `min_samples_split` | 5, 10, 15 |
| `min_samples_leaf` | 2, 4, 6, 8 |
| `max_features` | 0.7, 0.8, 1.0 |

Best Random Forest parameters reported by the notebook: `n_estimators=300`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=2`, and `max_features=0.8`.

### Extra Trees

The Extra Trees search samples 30 configurations from these ranges:

| Parameter | Search values |
|---|---|
| `n_estimators` | 200, 300, 500, 700 |
| `max_depth` | `None`, 10, 15, 20, 25, 30 |
| `min_samples_split` | 2, 5, 10, 15 |
| `min_samples_leaf` | 1, 2, 4, 6 |
| `max_features` | 0.6, 0.8, 1.0 |

Best Extra Trees parameters reported by the notebook: `n_estimators=200`, `max_depth=25`, `min_samples_split=2`, `min_samples_leaf=1`, and `max_features=1.0`. Its best cross-validation R² is 0.890893.

## Final Model

Extra Trees was selected because it achieved the strongest test-set results among the evaluated models. The selected estimator is the best pipeline returned by the Extra Trees `RandomizedSearchCV`; it contains both the fitted preprocessing `ColumnTransformer` and the regressor.

The notebook saves this complete pipeline as `Mental_Health_Model.pkl` using Joblib. At startup, `main.py` loads that file with `joblib.load()` and calls its `predict()` method after preparing an input row. Run the backend from the project root so the relative model path resolves.

## Application Architecture

```text
User
  -> HTML form (index.html)
  -> JavaScript validation and JSON request (script.js)
  -> FastAPI + Pydantic validation (main.py)
  -> country grouping and input-row construction
  -> saved preprocessing pipeline
  -> Extra Trees regression model
  -> JSON prediction response
  -> score displayed in the frontend
```

The frontend collects 12 values, including the custom stress-level selection. JavaScript performs client-side validation and sends a JSON `POST` request. The API validates the request with the `StudentData` Pydantic model, maps the fields into the names expected by the pipeline, and maps countries not in its recognized list to `Other`. The saved pipeline processes the row and produces a numeric prediction rounded to two decimal places. The page displays the score and a descriptive signal band.

## Technology Stack

| Area | Technologies present in the repository |
|---|---|
| Data analysis and training | Python, Pandas, NumPy, Matplotlib, Seaborn |
| Modeling and preprocessing | scikit-learn, Joblib |
| API | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Source control | Git, GitHub repository |
| Backend URL configured in frontend | Render domain (`mental-health-score-tpqg.onrender.com`) |

`requirements.txt` lists FastAPI, Joblib, Pydantic, Uvicorn, Pandas, and `scikit-learn==1.9.0`. The notebook also imports NumPy, Matplotlib, and Seaborn; Matplotlib and Seaborn are not listed in the requirements file.

## Project Structure

```text
Mental-Health-Score/
├── index.html
├── style.css
├── script.js
├── main.py
├── ML_Project.ipynb
├── Student Social Media And Mental Health Impact.csv
├── Mental_Health_Model.pkl
├── requirements.txt
└── README.md
```

| File | Purpose |
|---|---|
| `ML_Project.ipynb` | Dataset exploration, preprocessing, model experiments, tuning, and model export |
| `Student Social Media And Mental Health Impact.csv` | Source dataset used by the notebook |
| `Mental_Health_Model.pkl` | Serialized final preprocessing-and-model pipeline loaded by the API |
| `main.py` | FastAPI application, request/response models, country grouping, and prediction endpoint |
| `index.html` | Prediction form and result-panel markup |
| `style.css` | Frontend presentation and responsive styling |
| `script.js` | Form validation, API request, and result rendering |
| `requirements.txt` | Python runtime dependencies |
| `README.md` | Project documentation |

## API Reference

The FastAPI application defines the following endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Returns a welcome message |
| `POST` | `/predict` | Validates student data and returns a predicted score |

### `GET /`

Response:

```json
{
  "message": "Welcome to Mental Health Score Prediction API"
}
```

### `POST /predict`

All fields are required. The JSON request body contains:

| Field | Type and accepted values |
|---|---|
| `age` | Integer from 10 to 100 |
| `gender` | `"Male"` or `"Female"` |
| `country` | String |
| `academic_level` | `"Undergraduate"`, `"Graduate"`, or `"High School"` |
| `most_used_platform` | `"Facebook"`, `"LinkedIn"`, `"Instagram"`, `"Snapchat"`, `"Twitter"`, `"YouTube"`, `"TikTok"`, `"LINE"`, `"KakaoTalk"`, `"VKontakte"`, `"WhatsApp"`, or `"WeChat"` |
| `purpose_of_use` | `"Networking"`, `"Education"`, `"Entertainment"`, or `"News"` |
| `avg_daily_usage_hours` | Number from 0 to 24 |
| `daily_unlocks` | Integer greater than or equal to 0 |
| `study_hours` | Number from 0 to 24 |
| `physical_activity_hours` | Number from 0 to 24 |
| `sleep_hours_per_night` | Number from 0 to 24 |
| `stress_level` | `"Low"`, `"Medium"`, `"High"`, or `"Very High"` |

Example request:

```http
POST /predict
Content-Type: application/json
```

```json
{
  "age": 21,
  "gender": "Female",
  "country": "India",
  "academic_level": "Undergraduate",
  "most_used_platform": "Instagram",
  "purpose_of_use": "Education",
  "avg_daily_usage_hours": 4.5,
  "daily_unlocks": 60,
  "study_hours": 5.0,
  "physical_activity_hours": 1.0,
  "sleep_hours_per_night": 8.0,
  "stress_level": "Medium"
}
```

Successful response shape (the numeric value below is illustrative):

```json
{
  "predicted_mental_health_score": 6.23
}
```

The response field is a floating-point score rounded to two decimal places. Invalid types, values outside the declared numeric bounds, or unsupported literal values are rejected by Pydantic/FastAPI with an HTTP 422 validation response. The web form also performs client-side required-field and numeric-range checks. The backend accepts a country string and groups values outside its recognized country list as `Other`.

## Deployment Notes

The frontend's `API_BASE` constant points to `https://mental-health-score-tpqg.onrender.com`, which indicates a Render-domain backend URL is configured in the client. The repository does not contain a Render service manifest or other deployment configuration, and it does not identify a frontend hosting provider. Therefore, reproducible hosting/build instructions cannot be confirmed from the checked-in files.

## Possible Future Improvements

These are ideas, not features currently implemented:

- Document the dataset's provenance, license, collection process, and limitations.
- Add automated tests for preprocessing consistency, API validation, and prediction responses.
- Make the API base URL configurable for local and hosted environments.
- Pin a supported Python version and declare notebook-only dependencies.
- Review CORS policy and deployment settings before exposing a production API.
- Evaluate model behavior across relevant student groups and clearly communicate uncertainty and limitations.

## Disclaimer

This project's score is a machine-learning estimate based on the included dataset and is intended only for educational and awareness purposes. It is not a diagnosis, screening instrument, or substitute for professional mental-health assessment, care, or advice.

## Author and Acknowledgements

- **Author:** Not identified in the project files; placeholder.
- **Acknowledgements:** The repository includes a student social-media and mental-health dataset, a notebook documenting the ML workflow, and the open-source Python libraries listed above. Dataset attribution and licensing details are not provided in the repository.
