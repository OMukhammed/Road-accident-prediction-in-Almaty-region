# Road Accident Analysis and Prediction in the Almaty Region (2015–2025)
# An End-to-End Data Science and Machine Learning Project Using Geospatial Accident Records

### Almaty Region, Kazakhstan | 2015–2025

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Data%20Analysis-Pandas-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Forecasting-Statsmodels-4B8BBE" />
  <img src="https://img.shields.io/badge/Environment-Jupyter-orange?logo=jupyter&logoColor=white" />
</p>

<p align="center">
  <b>An end-to-end data science project on accident severity classification, clustering and time-series forecasting using historical road accident records.</b>
</p>

---

## Overview

This project investigates road traffic accidents in the Almaty Region of Kazakhstan using historical accident records from 2015 to 2025. It applies data science, statistical analysis, and machine learning techniques to examine accident patterns, classify accident severity, identify groups of similar accidents, and forecast monthly accident counts.

The project follows an analytical workflow covering data cleaning, preprocessing, exploratory analysis, supervised learning, unsupervised learning, model evaluation, and time-series forecasting.

The primary objective is to explore how historical accident characteristics, road conditions, weather, lighting, and geographic attributes can support a better understanding of road safety patterns.

## Key Results

| Area | Result |
|:---|:---|
| Severity classification | Tuned Random Forest detected **~83%** of severe accidents (precision 0.44, ROC-AUC 0.76, with accident type) |
| Strongest features | Accident type, speed limit, accident location |
| Clustering | A distinct group of higher-speed, out-of-town accidents with more injured |
| Forecasting | SARIMA: MAE **49.1**, MAPE **22.0%**, lower error than both naive baselines |

## Tech Stack

| Category | Tools |
|:---|:---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Statistical Modeling | Statsmodels |
| Development | Jupyter Notebook |

## Dataset

The repository includes the processed file `AlmatyDTP.csv` (14,977 rows, 12 columns), derived from a source file of 28,117 rows and 41 columns. The source file is almatytochki.xlsx.

| Feature | Description |
|---|---|
| `Accident_Type` | Type of accident (code) |
| `Accident_Date` | Date of the accident |
| `Lighting_Conditions` | 1 – day, 2 – night, 3 – twilight |
| `Street_Lighting_Night` | 1 – switched off, 2 – switched on, 3 – none |
| `Fault_Person_Condition` | Condition of the at-fault person (code) |
| `Number_of_Injured` | Number of injured people |
| `Accident_Location` | Location (settlement, highway, etc.) |
| `District` | District code |
| `Weather_Conditions` | 1 – clear, 2 – overcast, 3 – rain, 4 – fog, 5 – snow |
| `Speed_Limit` | Speed limit on the road section |
| `Fault_Person_Gender` | 1 – male, 2 – female, 0 – not specified |
| `Road_Surface_Condition` | Road surface condition (code) |

## Methodology and Results

### 01 — Data Preparation

- Kept records from 2015 onwards and removed columns not needed for the analysis.
- Treated blank values as missing and filled street lighting as “switched off” for daytime accidents.
- Dropped incomplete rows.
- Merged equivalent snowy/icy road surface labels and removed rare combined values.
- Encoded Russian-language categories as numeric codes.
- Consolidated duplicate district codes.

### 02 — Supervised Learning: Is the Accident Severe?

A **severe accident** is one with more than 1 injured person. These make up about 28% of records, so the classes are imbalanced. A naive model that labels everything “not severe” already reaches **72.0% accuracy**, so recall, F1 and ROC-AUC are more informative.

**Setup:** 80/20 stratified split (`random_state=42`), GridSearchCV (Decision Tree), RandomizedSearchCV with class weighting (Random Forest), five-fold cross-validation, confusion matrices and learning curves.

Target `Severe_Accident`: `0` = 0–1 injured, `1` = more than 1 injured.

#### With `Accident_Type`

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree (depth=5) | 0.723 | 0.51 | 0.37 | 0.43 | 0.758 |
| Random Forest (200 trees) | 0.708 | 0.47 | 0.30 | 0.37 | 0.714 |
| **Random Forest (tuned, balanced)** | 0.652 | 0.44 | **0.83** | **0.57** | **0.760** |

#### Without `Accident_Type`

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree (depth=5) | 0.719 | 0.49 | 0.08 | 0.14 | 0.624 |
| Random Forest (200 trees) | 0.697 | 0.41 | 0.19 | 0.26 | 0.604 |
| Random Forest (tuned, balanced) | 0.633 | 0.39 | 0.58 | 0.47 | 0.643 |

> **Conclusion:** accident type is the strongest feature (importance ≈ 0.61). Without it, the models separate the classes poorly. Since accident type is only known after an accident happens, the second table is more realistic for advance prediction.

To compare the models under identical conditions, they were re-run on `AlmatyDTP.csv` (scikit-learn 1.9.1), so some values may differ slightly from those in the notebook.

<p align="center">
  <img src="images/confusion_matrix_rf.png" width="42%" alt="Tuned Random Forest confusion matrix">
  <img src="images/feature_importance.png" width="55%" alt="Feature importance">
</p>

### 03 — Unsupervised Learning: K-Means Clustering

Features were scaled with `StandardScaler`, the number of clusters was explored with the Elbow method (k = 3 and 4), and the results were visualized with PCA in 2D and 3D.

| Cluster (k=4) | Avg. injured | Avg. speed limit | Profile |
|---|---|---|---|
| 0 | 1.34 | 63 | Mostly dark hours and twilight |
| 1 | 1.15 | 50 | Daytime, fewer injured |
| 2 | 1.31 | 48 | Mostly in settlements, higher average accident type code |
| 3 | **2.21** | **84** | Out-of-town roads, most injured |

<p align="center">
  <img src="images/elbow.png" width="45%" alt="Elbow method">
  <img src="images/clusters_pca.png" width="45%" alt="PCA clusters">
</p>

### 04 — Time-Series Forecasting

Model: `SARIMA(1,1,1)(1,1,1,12)`, fitted with the statsmodels `SARIMAX` class on monthly accident counts. The first 90% (2015-01 – 2024-09) was used for training and the last 14 months (2024-10 – 2025-11) for testing.

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| **SARIMA** | **49.1** | **56.5** | **22.0%** |
| Naive (last value) | 64.7 | 72.3 | 26.7% |
| Seasonal naive | 80.1 | 96.4 | 29.9% |

![SARIMA test](images/sarima_test.png)

The notebook forecast for 2025-11 – 2026-11 shows roughly **306–425** accidents per month, peaking in July 2026. It comes from a model trained only on data up to September 2024.

<details>
<summary>Trend and seasonality decomposition</summary>

![Decomposition](images/decomposition.png)

</details>

## Repository Structure

```text
road-accident-prediction/
│
├── road_accident_analysis.ipynb
├── AlmatyDTP.csv
├── images/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/OMukhammed/Road-accident-prediction-in-Almaty-region.git
cd Road-accident-prediction-in-Almaty-region
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open `Final_Project.ipynb` and run it from the **Supervised learning** section onwards. The earlier preprocessing cells require the unpublished source file.

## Limitations

- Results depend on the quality and completeness of historical records.
- Severity is defined only by the number of injured people.
- Dropping incomplete rows did not affect all years equally, so the 2024–2025 growth should not be read as a real increase in accidents. This also affects the forecast.
- K-Means and some models treat categorical codes as numbers.
- `Speed_Limit = 0` may represent an unknown value.
- Coordinate-based spatial modeling is not implemented.
- Forecasts are exploratory estimates, not real-time accident-risk predictions.

## Future Work

- Rebuild the time series from the uncleaned records.
- Use consistent one-hot encoding and try K-Prototypes clustering.
- Try gradient boosting and decision threshold tuning.
- Improve interpretability using SHAP.
- Integrate GIS coordinates for spatial analysis.
- Develop interactive dashboards and a reproducible ML pipeline.

---

## Author

**Mukhammed Otegen**

B.Sc. Student in Information Systems  
SDU University

**Areas of Interest:** Data Science · Machine Learning · Applied Artificial Intelligence · Predictive Analytics
