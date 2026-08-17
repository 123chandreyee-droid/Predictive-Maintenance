# Predictive Maintenance: Machine Failure Prediction

## Overview

This project develops a **machine learning framework for predicting machine failures** using operating and maintenance parameters.

The analysis uses the **AI4I 2020 Predictive Maintenance Dataset** and investigates the relationship between machine operating conditions and failure events.

Multiple classification algorithms are evaluated and compared using cross-validation and failure-sensitive performance metrics.

---

## Objectives

- Perform exploratory data analysis on machine operating parameters
- Investigate relationships between operating conditions and machine failure
- Develop machine learning models for failure prediction
- Address class imbalance through appropriate model configuration and evaluation metrics
- Compare Logistic Regression, Random Forest and Gradient Boosting
- Perform stratified cross-validation
- Identify the most influential machine parameters using feature importance

---

## Dataset

The dataset contains **10,000 observations** describing machine operating conditions.

The input variables include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

The target variable is **Machine Failure**.

Only **3.39% of observations correspond to machine failures**, creating a significant class imbalance.

---

## Methodology

The project follows the following workflow:

1. Load and inspect the dataset
2. Perform data quality checks
3. Analyze machine failure distribution
4. Explore operating parameter distributions
5. Perform correlation analysis
6. Investigate operating parameters against failure events
7. Encode categorical machine type
8. Split the data using stratified train-test sampling
9. Train Logistic Regression, Random Forest and Gradient Boosting models
10. Evaluate models using accuracy, precision, recall, F1-score and ROC-AUC
11. Perform 5-fold stratified cross-validation
12. Analyze Random Forest feature importance
13. Evaluate the final Gradient Boosting model using a confusion matrix

---

## Machine Learning Models

### Logistic Regression

Used as an interpretable baseline model with class-balanced weighting to account for the imbalanced target distribution.

### Random Forest

An ensemble of decision trees used to capture nonlinear relationships between machine operating parameters and failure events.

### Gradient Boosting

A sequential ensemble method used to improve predictive performance by iteratively reducing model errors.

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **98.60%** | **90.00%** | **66.18%** | **76.27%** | **96.81%** |
| Random Forest | 98.35% | 87.23% | 60.29% | 71.30% | 97.05% |
| Logistic Regression | 82.45% | 14.18% | 82.35% | 24.19% | 90.70% |

Gradient Boosting achieved the highest F1-score on the held-out test set.

---

## Cross-Validation

5-fold stratified cross-validation was performed using F1-score as the evaluation metric.

| Model | Mean CV F1 | Std. CV F1 |
|---|---:|---:|
| Logistic Regression | 0.2329 | 0.0050 |
| Random Forest | 0.6917 | 0.0221 |
| **Gradient Boosting** | **0.7217** | **0.0545** |

The results indicate that Gradient Boosting provides the strongest overall balance between precision and recall among the evaluated models.

---

## Confusion Matrix

For the Gradient Boosting model:

| | Predicted No Failure | Predicted Failure |
|---|---:|---:|
| **Actual No Failure** | 1927 | 5 |
| **Actual Failure** | 23 | 45 |

The model correctly identified **45 failure events** while producing only **5 false positive predictions** on the test set.

---

## Feature Importance

Random Forest feature importance identified the following as the most influential parameters:

| Feature | Importance |
|---|---:|
| **Torque** | **0.3215** |
| **Rotational Speed** | **0.2912** |
| **Tool Wear** | **0.2037** |
| Air Temperature | 0.1001 |
| Process Temperature | 0.0678 |
| Type L | 0.0091 |
| Type M | 0.0068 |

The analysis indicates that **torque, rotational speed and tool wear** were the dominant features used by the Random Forest model for machine failure prediction.

---

## Key Takeaways

The project demonstrates a complete machine learning workflow for predictive maintenance, covering **data exploration, preprocessing, classification, cross-validation, model comparison and feature-importance analysis**.

The results show that ensemble learning methods, particularly Gradient Boosting, can effectively capture nonlinear relationships between machine operating parameters and failure events.

---

## Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Jupyter Notebook**

---

## Project Structure

```text
Predictive-Maintenance/
│
├── Predictive_Maintenance.ipynb
├── README.md
└── requirements.txt
