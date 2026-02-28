import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples=10000):
    np.random.seed(42)
    data=pd.DataFrame({
        "resource_margin": np.random.uniform(0, 1, n_samples),
        "dependency_depth": np.random.randint(1, 11, n_samples),
        "volatility_exposure": np.random.uniform(0, 1, n_samples),
        "timeline_compression": np.random.uniform(0, 1, n_samples),
        "slack_ratio": np.random.uniform(0, 1, n_samples),
        "risk_concentration": np.random.uniform(0, 1, n_samples),
        "uncertainty_index": np.random.uniform(0, 1, n_samples),
        "stress_sensitivity": np.random.uniform(0, 1, n_samples)
    })

    risk_score = (
        1.2 * data["volatility_exposure"] * (data["dependency_depth"] / 5) +
        1.0 * data["timeline_compression"] +
        1.0 * data["risk_concentration"] +
        1.0 * data["uncertainty_index"] +
        1.0 * data["stress_sensitivity"] -
        1.2 * data["resource_margin"] -
        1.0 * data["slack_ratio"]
    )

    # Center distribution for balance
    risk_score = risk_score - risk_score.mean()

    # Moderate noise
    risk_score += np.random.normal(0, 0.1, n_samples)

    data["collapse"] = (risk_score > 0).astype(int)
    return data

if __name__=="__main__":
    df=generate_dataset(15000)
    os.makedirs("data",exist_ok=True)
    df.to_csv("data/decision_data.csv", index=False)
    print("Dataset generated")