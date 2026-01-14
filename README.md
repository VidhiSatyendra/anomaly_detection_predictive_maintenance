# Predictive Maintenance – Anomaly Detection & Failure Prediction

## Problem Statement
Unplanned machine failures cause significant downtime and maintenance costs in industrial environments.  
Failures are rare, unpredictable, and often occur after gradual degradation in sensor readings.

The goal of this project is to build a **predictive maintenance system** that:
- Detects early signs of abnormal machine behavior
- Prioritizes identifying failures over predicting normal operation
- Works even when failure labels are limited or unreliable

---

## Dataset
**Predictive Maintenance Dataset (Kaggle)**  

The dataset contains machine sensor readings such as:
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Target variable:
- `Machine failure`
  - `0` → Normal operation
  - `1` → Failure

Failure cases represent a small percentage of the data, making this a **highly imbalanced classification problem**.

---

## Approach Overview

This project follows a **real-world modeling strategy**, not a textbook ML workflow.

### 1. Exploratory Data Analysis (EDA)
- Validated data quality and sensor ranges
- Identified strong class imbalance (~3–4% failures)
- Removed failure-type indicator columns to prevent **target leakage**
- Confirmed that failures are associated with abnormal multivariate sensor patterns rather than a single threshold

### 2. Modeling Strategy
Two complementary approaches were implemented:

#### Isolation Forest (Anomaly Detection)
- Trained only on **healthy machine data**
- Learns normal operating behavior
- Flags deviations as potential early warning signals
- Suitable for detecting **unknown or emerging failure patterns**

#### Random Forest (Supervised Baseline)
- Trained using labeled data
- Uses class weighting to handle imbalance
- Achieves higher recall for known failure patterns
- Serves as a diagnostic and confirmation model

---

## Evaluation Philosophy

Machine failure (`1`) is treated as the **positive class**.

In predictive maintenance:
- Missing a failure is far more costly than a false alarm
- Evaluation prioritizes:
  - Recall (failure)
  - F1-score (failure)

Accuracy is intentionally deprioritized due to severe class imbalance and asymmetric failure costs.

---

## Model Comparison

| Model            | Strength                             | Limitation               |
|------------------|--------------------------------------|--------------------------|
| Isolation Forest | Detects early and unknown failures   | Higher false positives   |
| Random Forest    | Strong performance on known failures | Requires reliable labels |

---

## Results

The models were evaluated with a strong focus on detecting machine failures (`1`), as missed failures are significantly more costly than false alarms.

### Isolation Forest
- Successfully identified abnormal operating patterns prior to failure
- Effective as an early warning system
- Higher false positive rate, which is acceptable in maintenance scenarios

### Random Forest
- Achieved higher recall for known failure patterns
- Performed well in diagnosing failure causes
- Dependent on availability and quality of labeled failure data

### Key Observation
Anomaly scores tend to increase before actual failure events, making Isolation Forest suitable for proactive monitoring rather than post-failure prediction.

---

## Key Design Decisions
- **Relative paths** are used to ensure portability across environments
- **Isolation Forest** is trained only on normal data to avoid bias from rare failures
- **Failure-type indicator columns** are excluded to prevent target leakage
- Models are trained via **scripts**, not notebooks, to support automation and scheduling

---

## Final Recommendation

A **hybrid approach** is recommended:
- Use **Isolation Forest** for continuous monitoring and early anomaly detection
- Use **Random Forest** for failure confirmation and diagnostics

This approach balances early warning capability with predictive accuracy, helping reduce unplanned downtime and maintenance costs.

---

## Project Structure

anomaly_detection_predictive_maintenance/
│
├── data/
│ └── predictive_maintenance.csv
│
├── notebooks/
│ ├── 02_EDA.ipynb
│ └── 03_model_experiments.ipynb
│
├── models/
│ ├── isolation_forest.pkl
│ └── scaler.pkl
│
├── scripts/
│ └── train_model.py
│
├── README.md
└── requirements.txt

---

## How to Run

### 1. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate     # Windows
 ```

### 2. Install dependencies
pip install -r requirements.txt

### 3. Train anomaly detection model (Run from the project root):
python scripts/train_model.py

#This will: Load and preprocess data, train an Isolation Forest model on healthy machine data and save trained model and scaler in models/ directory

---

## Operational Context
- In a real deployment, this system would:
- Continuously score incoming sensor data
- Trigger alerts when anomaly scores exceed a defined threshold
- Allow maintenance teams to investigate before failures occur
- False positives are acceptable, while missed failures are not.

---

## Future Improvements
- Threshold tuning based on operational cost
- Model monitoring for data drift
- Deployment as a scheduled pipeline (Airflow / Databricks)
- Integration with alerting and maintenance systems

---

## Key Takeaway
- This project demonstrates how anomaly detection and supervised learning can be combined to build a production-oriented predictive maintenance system, prioritizing failure detection and operational reliability over textbook metrics.