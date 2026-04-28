<p align="center">
  <h1> Customer Intelligence System</h1>
  <h3>End-to-End Machine Learning Project for Retail Analytics</h3>

  <p>
    <b>Predict • Forecast • Segment</b><br>
    Turning retail transaction data into business intelligence through machine learning.
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12-blue"/>
    <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-orange"/>
    <img src="https://img.shields.io/badge/Scikit--Learn-ML-red"/>
    <img src="https://img.shields.io/badge/Status-Completed-success"/>
  </p>
</p>

---

## Overview

Customer Intelligence System is an end-to-end machine learning project built on real-world UK retail transaction data to generate actionable business intelligence.

This project simulates how a data science team would solve core commercial problems using predictive and unsupervised analytics. It combines three major machine learning paradigms in one integrated project:

- **Classification** : Predict customer churn risk  
- **Regression** : Forecast future sales revenue  
- **Clustering** : Segment customers based on purchasing behavior  

Using over **500K+ retail transactions**, the project transforms raw transactional data into:
- customer retention insights  
- revenue forecasting signals  
- behavioral customer segments  
- decision-support analytics for targeted business strategies

Rather than treating each model as an isolated exercise, this project is designed as a unified analytics system demonstrating the full machine learning workflow:
data preparation → feature engineering → modeling → evaluation → business interpretation.

### Project Highlights

- End-to-end machine learning workflow
- Real-world e-commerce dataset (UCI Online Retail)
- Covers Classification, Regression, and Clustering
- Includes RFM Analysis, K-Means, SMOTE, Ridge/Lasso Regression
- Designed as both a portfolio project and interview-ready case study

---

## Business Problem

Retail businesses generate massive volumes of transactional data, but raw transactions alone do not answer critical business questions such as:

- Which customers are likely to stop purchasing?
- How can future revenue be estimated from historical sales behavior?
- How can customers be grouped for personalized retention and marketing strategies?

Without predictive and behavioral analytics, businesses often struggle with:

- Customer churn and lost revenue opportunities  
- Poor demand planning and inaccurate forecasting  
- Limited understanding of customer value segments  
- Generic marketing strategies instead of targeted actions  

This project addresses these challenges through a data-driven analytics approach by solving three interconnected business problems:

### Problem 1 — Customer Retention Risk
Identify customers likely to churn so businesses can take proactive retention actions.

### Problem 2 — Revenue Forecasting
Predict future sales trends to support planning, inventory, and revenue expectations.

### Problem 3 — Customer Segmentation
Discover meaningful customer groups (Champions, Loyal, At Risk, Lost) for targeted decision-making.

### Business Value Delivered
This system demonstrates how machine learning can support:

- Customer retention strategy  
- Revenue planning  
- Segmentation-driven marketing  
- Data-informed business decisions

---

## Project Objectives

The objective of this project is to build an end-to-end machine learning system that transforms retail transaction data into actionable business intelligence through predictive analytics and customer behavior modeling.

### Primary Objectives

- Predict customers at risk of churn using classification models
- Forecast future revenue using regression techniques
- Segment customers using unsupervised clustering methods
- Translate model outputs into interpretable business insights

### Technical Objectives

- Perform large-scale data cleaning and exploratory analysis
- Engineer business-driven features including RFM metrics and time-based features
- Apply and compare multiple machine learning algorithms
- Evaluate models using appropriate classification, regression, and clustering metrics
- Build a project that demonstrates complete machine learning lifecycle practices

### Learning Objectives

This project was also designed to strengthen practical understanding of:

- Classification, Regression, and Unsupervised Learning
- Feature Engineering and Model Evaluation
- Regularization (Ridge / Lasso)
- RFM Analysis and K-Means Clustering
- Business storytelling with data
---

## Core Modules

### Customer Churn Prediction

The first module focuses on predicting customers at risk of churn using supervised classification techniques.

### Objective
Identify customers likely to stop purchasing so retention strategies can be applied proactively.

### Features Engineered

Customer-level features created:

- Recency  
- Frequency  
- Monetary Value  
- Average Order Value  
- Unique Products Purchased  
- Days Active  
- Purchase Rate  

### Models Evaluated

| Model | Purpose |
|------|---------|
| Logistic Regression | Baseline classification model |
| Random Forest | Nonlinear ensemble model |
| Gradient Boosting | Sequential boosted classifier |

### Techniques Applied

- StandardScaler  
- SMOTE for class imbalance  
- Train/Test split with stratification  
- Cross Validation  
- GridSearchCV hyperparameter tuning

### Evaluation Metrics

- Accuracy  
- Precision  
- Recall  
- F1 Score  
- ROC-AUC

### Business Outcome
This module demonstrates how behavioral purchase signals can be used to identify retention risk and support proactive customer engagement strategies.

---

## Sales Forecasting

This module predicts future monthly revenue using supervised regression techniques and time-based feature engineering.

### Objective
Forecast sales trends to support planning and demand estimation.

### Features Engineered

- Revenue Lag Features  
- Rolling Means  
- Month and Quarter Features  
- Seasonal Indicators  
- Holiday Period Signals

### Models Evaluated

| Model | Purpose |
|------|---------|
| Linear Regression | Baseline regression model |
| Ridge Regression | L2 regularized model |
| Lasso Regression | Feature-selective regularized model |

### Evaluation Metrics

- MAE  
- RMSE  
- R-Squared

### Key Concepts Demonstrated

- Time-based train/test splitting  
- Regularization  
- Trend and seasonality modeling  
- Residual analysis

### Business Outcome
Shows how machine learning can support revenue forecasting and business planning through predictive trend modeling.

---

## Customer Segmentation

This module uses unsupervised learning to group customers into meaningful behavioral segments.

### Objective
Segment customers for targeted marketing and customer value analysis.

### Methodology

Used **RFM Analysis**:

- Recency  
- Frequency  
- Monetary Value

### Modeling Approach

- StandardScaler  
- Elbow Method  
- Silhouette Analysis  
- K-Means Clustering  
- PCA for Visualization

### Customer Segments Identified

| Segment | Description |
|---------|-------------|
| Champions | High-value loyal customers |
| Loyal Customers | Consistent repeat customers |
| At Risk | Previously strong customers showing decline |
| Lost Customers | Low activity / inactive customers |

### Key Concepts Demonstrated

- Unsupervised Learning  
- Cluster Evaluation  
- Customer Behavior Profiling  
- PCA Visualization

### Business Outcome
Transforms transaction behavior into actionable customer segments for retention and marketing strategies.

---

## Dataset

This project uses the **UCI Online Retail Dataset**, a real-world transactional dataset from a UK-based online retailer.

### Dataset Overview

| Attribute | Details |
|---------|---------|
| Source | UCI Machine Learning Repository |
| Transactions | 541,909+ |
| Customers | 4,000+ |
| Time Period | Dec 2010 – Dec 2011 |
| Domain | E-Commerce / Retail |
| Granularity | Invoice-level transactional data |

### Key Features

The dataset includes:

- **InvoiceNo** — Unique invoice identifier  
- **StockCode** — Product identifier  
- **Description** — Product description  
- **Quantity** — Units purchased  
- **InvoiceDate** — Transaction timestamp  
- **UnitPrice** — Price per item  
- **CustomerID** — Unique customer identifier  
- **Country** — Customer location  

### Data Preparation Performed

Before modeling, the dataset was cleaned and transformed through:

- Removed missing customer identifiers
- Excluded cancelled/returned orders
- Removed invalid quantity and pricing records
- Created transaction value feature (`TotalAmount`)
- Engineered time-based features from invoice dates
- Built customer-level features for modeling
- Created RFM variables for segmentation

### Derived Modeling Features

Additional engineered features included:

- Recency  
- Frequency  
- Monetary Value  
- Purchase Rate  
- Lag Features  
- Rolling Revenue Features  
- Seasonal Indicators

This transformed raw transaction data into structured inputs for classification, regression, and clustering models.

---

## Tech Stack

This project combines data engineering, machine learning, and analytical tooling across the full model development lifecycle.

### Programming & Analysis

| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Matplotlib / Seaborn | Visualization and exploratory analysis |

---

### Machine Learning

| Library | Usage |
|---------|-------|
| Scikit-Learn | Modeling, preprocessing, evaluation |
| Imbalanced-Learn | SMOTE for class imbalance |
| SciPy | Statistical analysis |
| Yellowbrick | Clustering diagnostics (Elbow Method) |

---

### Models Used

**Classification**
- Logistic Regression  
- Random Forest  
- Gradient Boosting  

**Regression**
- Linear Regression  
- Ridge Regression  
- Lasso Regression  

**Clustering**
- K-Means Clustering  
- PCA for cluster visualization

---

### Supporting Tools

| Tool | Role |
|------|------|
| Jupyter Notebook | Experimentation and development |
| Joblib | Model persistence |
| Git & GitHub | Version control |
| VS Code | Development environment |

---

### Concepts Demonstrated

- Feature Engineering  
- SMOTE  
- Cross Validation  
- GridSearchCV  
- Regularization (L1 / L2)  
- RFM Analysis  
- K-Means Clustering  
- PCA  
- Time-Based Feature Modeling

---

## System Architecture

This project follows an end-to-end machine learning workflow where raw transactional data is progressively transformed into business intelligence through feature engineering, predictive modeling, and segmentation.

### Architecture Flow

```text
                    +----------------------+
                    |    Raw Retail Data   |
                    +----------------------+
                               |
                               v
                    +----------------------+
                    |  Data Cleaning & EDA |
                    +----------------------+
                               |
                               v
                    +-----------------------+
                    |  Feature Engineering  |
                    +-----------------------+
                      /        |         \
                     v         v          v

      +---------------+ +----------------+ +---------------+
      |  Churn Model  | | Forecast Model | | Segmentation  |
      +---------------+ +----------------+ +---------------+
                \              |                   /
                 \             |                  /
                               v

                    +---------------------+
                    |  Business Insights  |
                    +---------------------+
```

---

### Project Components

**Data Layer**
- Raw transaction ingestion
- Cleaning and transformation
- Customer-level feature generation

**Modeling Layer**
- Classification pipeline
- Revenue forecasting pipeline
- Customer clustering pipeline

**Insight Layer**
- Model evaluation
- Segment interpretation
- Business decision support

---

### Machine Learning Pipeline

```text
Data Ingestion
- Preprocessing
- Feature Engineering
- Model Training
- Evaluation
- Business Interpretation
```

---

## Project Workflow

The project was developed in phased progression, with each phase building on the previous one and introducing additional machine learning concepts.

### Development Roadmap

| Phase | Focus Area | Outcome |
|------|-------------|---------|
| Phase 0 | Setup & Data Ingestion | Project environment and dataset preparation |
| Phase 1 | EDA & Data Cleaning | Data understanding and feature preparation |
| Phase 2 | Churn Prediction | Classification modeling pipeline |
| Phase 3 | Sales Forecasting | Regression modeling pipeline |
| Phase 4 | Customer Segmentation | Unsupervised clustering pipeline |
| Phase 5 | Documentation & Portfolio | Final project packaging |

---

### Workflow Progression

```text
Phase 0  :  Data Setup
Phase 1  :  EDA & Cleaning
Phase 2  :  Classification
Phase 3  :  Regression
Phase 4  :  Clustering
Phase 5  :  Documentation
```

---

### Machine Learning Lifecycle Followed

```text
Problem Definition
   |
   v
Data Preparation
   |
   v
Feature Engineering
   |
   v
Model Development
   |
   v
Evaluation
   |
   v
Business Interpretation
```

---

### Methodology Highlights

- Incremental phase-based development approach  
- Separate modeling pipelines for each ML paradigm  
- Reusable feature engineering workflow  
- Version-controlled experimentation using Git branches  
- Business interpretation integrated into every modeling phase

---

## Key Results

### Model Outcomes Summary

| Module | Best Approach | Outcome |
|-------|----------------|---------|
| Churn Prediction | Gradient Boosting / Random Forest | Strong churn risk classification |
| Sales Forecasting | Lasso Regression | Best revenue forecasting performance |
| Customer Segmentation | K-Means (K=4) | Four meaningful customer segments identified |

---

### Highlights

Built and evaluated models across **three machine learning paradigms**  
Engineered customer-level, temporal, and RFM-based features  
Identified interpretable customer segments for business action  
Demonstrated full machine learning lifecycle from raw data to insights

---

### Representative Results

**Customer Churn Prediction**
- High-performing classification models using behavioral signals
- Strong precision / recall tradeoff through tuned models
- Successful handling of class imbalance using SMOTE

**Sales Forecasting**
- Lasso Regression performed best among tested models
- Captured broad revenue trends despite limited monthly observations
- Demonstrated regularization and time-based modeling concepts

**Customer Segmentation**
- Optimal segmentation achieved with 4 clusters
- Champions segment clearly isolated
- Distinct behavioral groups identified through RFM + K-Means

---

## Key Insights

### Business Insights Generated

This project was designed not only to build predictive models, but to extract meaningful business insights from transactional data.

### Customer Behavior Insights

- A small group of customers contributes disproportionately high revenue, reflecting strong customer concentration.
- Distinct behavioral patterns emerge between loyal, at-risk, and inactive customers.
- Recency and frequency provide strong signals for retention risk.

---

### Revenue Insights

- Sales patterns show clear seasonality, including strong year-end spikes.
- Historical transaction behavior can support future revenue estimation.
- Time-based features contribute meaningfully to forecasting behavior.

---

### Segmentation Insights

- Customer populations are not homogeneous; they naturally separate into distinct value segments.
- High-value “Champion” customers represent a strategic retention opportunity.
- At-risk segments can be targeted before churn occurs.

---

### Data Science Insights

This project reinforced several important practical observations:

- Feature engineering often drives more value than model complexity.
- Business interpretation is as important as model performance.
- Different machine learning paradigms solve different business questions best.

---

### Key Takeaway

Raw transaction data can be transformed into:
- predictive signals  
- behavioral intelligence  
- decision-support insights  

---

## Repository Structure

```text
customer-intelligence-system/
├── data/
│   └── retail.csv
│
├── notebooks/
│   ├── 00_setup.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_churn.ipynb
│   ├── 03_forecasting.ipynb
│   └── 04_segmentation.ipynb
│
├── models/
│   ├── churn_model.pkl
│   ├── forecast_model.pkl
│   └── segmentation_model.pkl
│
├── src/
│   └── features.py
│
├── requirements.txt
└── README.md
```

---

## How to Run

Run the notebooks in sequence:

```text
00_setup.ipynb
01_eda.ipynb
02_churn.ipynb
03_forecasting.ipynb
04_segmentation.ipynb
```

Recommended order:

1. Setup and data ingestion  
2. Exploratory analysis  
3. Churn prediction  
4. Sales forecasting  
5. Customer segmentation

---

## Future Enhancements

- Streamlit dashboard (stretch goal)
- SHAP explainability
- XGBoost experimentation
- Advanced segmentation techniques

---

## Topics Covered

This project covers practical concepts commonly discussed in data science interviews:

- Classification vs Regression vs Clustering
- Feature Engineering
- SMOTE and Class Imbalance
- Random Forest vs Gradient Boosting
- Ridge vs Lasso Regularization
- Time-Based Train/Test Splits
- RFM Analysis
- K-Means Clustering
- Elbow Method and Silhouette Score
- PCA for Dimensionality Reduction
- Business Interpretation of Model Outputs

---

## Author

**Hrishikesh Shetty**

Biomedical Data Science | Machine Learning | Generative AI | Analytics

This project was developed as part of a hands-on machine learning portfolio focused on solving real-world business problems through data science.