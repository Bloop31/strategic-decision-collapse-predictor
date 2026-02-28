import joblib
import pandas as pd
from ml.feature_engineering import engineer_features

#here loading the artifacts once
model=joblib.load("models/model.pkl")
scaler=joblib.load("models/scaler.pkl")

def predict_decision(data_dict):
    df=pd.DataFrame([data_dict])

    df=engineer_features(df)
    X_scaled=scaler.transform(df)
    
    probability=model.predict_proba(X_scaled)[:, 1][0]

    feature_importance = model.calibrated_classifiers_[0].estimator.feature_importances_
    feature_names=df.columns

    contribution=sorted(
        zip(feature_names, feature_importance),
        key=lambda x: x[1],
        reverse=True
    )[:3]
    top_features=[name for name, _ in contribution]
    risk_level="LOW"
    if probability>0.7:
        risk_level="HIGH"
    elif probability>0.4:
        risk_level="MEDIUM"

    return {
        "collapse_probability": round(float(probability), 4),
        "risk_level": risk_level,
        "top_risk_factors": top_features
    }