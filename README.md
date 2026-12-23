# Road Accident Analysis and Prediction
### Almaty Region, Kazakhstan | 2015–2025

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Data%20Analysis-Pandas-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Environment-Jupyter-orange?logo=jupyter&logoColor=white" />
</p>

<p align="center">
  <b>An end-to-end data science project exploring road accident patterns, severity classification, clustering, and time-series forecasting using historical geospatial accident records.</b>
</p>

---

## Overview

Road traffic accidents remain an important public safety challenge. This project applies data science, statistical analysis, and machine learning to historical accident records from the Almaty Region of Kazakhstan.

The workflow covers data preprocessing, exploratory analysis, supervised and unsupervised machine learning, and time-series forecasting.

**Project Highlights**

| Component | Description |
|:---|:---|
| Dataset | 14,977 records and 12 features |
| Study Period | 2015–2025 |
| Classification | Decision Tree & Random Forest |
| Clustering | K-Means |
| Dimensionality Reduction | PCA (2D & 3D) |
| Forecasting | SARIMAX |
| Environment | Python & Jupyter Notebook |

## Objectives

- Analyze historical road accident patterns.
- Investigate factors associated with accident severity.
- Build machine learning models for severity classification.
- Identify groups of similar accidents through clustering.
- Explore seasonal and long-term accident trends.
- Forecast future monthly accident counts.

## Tech Stack

| Category | Tools |
|:---|:---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Statistical Modeling | Statsmodels |
| Development | Jupyter Notebook |

## Methodology

### 01 — Data Preparation

- Filtered historical accident records.
- Removed redundant columns.
- Handled missing values.
- Standardized bilingual categorical labels.
- Consolidated district identifiers.
- Grouped similar road surface conditions.
- Prepared the processed dataset for modeling.

### 02 — Supervised Learning

**Objective:** Classify road accidents based on severity.

Models:
- Decision Tree Classifier
- Random Forest Classifier

Techniques:
- 80/20 train-test split
- Stratified sampling
- GridSearchCV
- RandomizedSearchCV
- Five-fold cross-validation
- Class weighting
- Confusion matrices
- Learning curves

**Target Variable: Severe_Accident**

- `0` — Non-severe (0–1 injured person)
- `1` — Severe (more than 1 injured person)

### 03 — Unsupervised Learning

**Objective:** Discover patterns and similarities among accident records.

Methods:
- K-Means clustering
- Elbow Method
- StandardScaler
- Principal Component Analysis (PCA)
- 2D and 3D cluster visualization

### 04 — Time-Series Analysis

**Objective:** Examine temporal accident patterns and forecast monthly accident counts.

Methods:
- Monthly aggregation
- Seasonal decomposition
- SARIMAX
- Trend and seasonality analysis
- 12-month forecasting

**SARIMAX Configuration**

| Parameter | Value |
|:---|:---|
| Order | (1, 1, 1) |
| Seasonal Order | (1, 1, 1, 12) |
| Seasonal Period | 12 months |
| Train-Test Split | 90/10 |

## Repository Structure

```text
road-accident-prediction/
│
├── road_accident_analysis.ipynb
├── AlmatyDTP.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/road-accident-prediction.git
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open `road_accident_analysis.ipynb` and run the analysis.

## Model Evaluation

Classification models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Learning Curves

Numerical performance results will be reported after verifying the final notebook execution.

## Limitations

- Results depend on the quality and completeness of historical records.
- Accident severity is defined using the number of injured people.
- Geographic analysis is based on available district and location attributes; coordinate-based spatial modeling is not implemented.
- Forecasts represent exploratory estimates rather than real-time accident-risk predictions.
- The processed dataset does not include the original source file used in the initial preprocessing stage.

## Future Work

- Integrate detailed GIS coordinates for spatial analysis.
- Explore additional machine learning algorithms.
- Improve model interpretability using SHAP.
- Compare alternative forecasting models.
- Develop interactive accident visualization dashboards.
- Build a reproducible end-to-end ML pipeline.

---

## Author

**Mukhammed Otegen**

B.Sc. Student in Information Systems  
SDU University

**Areas of Interest:** Data Science · Machine Learning · Applied Artificial Intelligence · Predictive Analytics

---

<p align="center">
  <i>Academic Data Science & Machine Learning Project</i>
</p>
