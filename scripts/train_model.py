#import os
#print('currect dict:', os.getcwd())

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest



# Configuration

DATA_PATH = "data/predictive_maintenance.csv"
MODEL_PATH = "models/isolation_forest.pkl"
SCALER_PATH = "models/scaler.pkl"

FEATURES = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]'
]


# Load and prepare data

def load_data(path):
    df = pd.read_csv(path)
    df = df.rename(columns={'Machine failure': 'failure'})
    return df


def remove_leakage(df):
    leakage_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    return df.drop(columns=leakage_cols, errors='ignore')

# Train Isolation Forest

def train_isolation_forest(df):
    normal_df = df[df['failure'] == 0]

    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(normal_df[FEATURES])

    model = IsolationForest(
        n_estimators=200,
        contamination=0.04,
        random_state=42
    )

    model.fit(X_normal_scaled)
    return model, scaler

def main():
    df = load_data(DATA_PATH)
    df = remove_leakage(df)

    model, scaler = train_isolation_forest(df)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print("Isolation Forest model and scaler saved successfully.")


if __name__ == "__main__":
    main()
