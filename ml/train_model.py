import pandas as pd
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.calibration import CalibratedClassifierCV
from feature_engineering import engineer_features

#load dataset
df=pd.read_csv("data/decision_data.csv")
#apply feature engineering
df=engineer_features(df)

#seperate features and target
X=df.drop("collapse",axis=1)
y=df["collapse"]

#split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

#scale feature
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

#base model
model=GradientBoostingClassifier()

#calibrate probabilities
calibrated_model = CalibratedClassifierCV(model, method="sigmoid", cv=5)
calibrated_model.fit(X_train_scaled, y_train)
#Predictions
y_pred_proba=calibrated_model.predict_proba(X_test_scaled)[:,1]
threshold = 0.6  # try 0.6 first
y_pred_custom = (y_pred_proba >= threshold).astype(int)

print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba))
print(f"Using threshold = {threshold}")
print(classification_report(y_test, y_pred_custom))

# Save model and scaler
joblib.dump(calibrated_model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model training complete.")

print("Mean risk_proxy collapse=1:", df[df["collapse"]==1]["risk_proxy"].mean())
print("Mean risk_proxy collapse=0:", df[df["collapse"]==0]["risk_proxy"].mean())

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import numpy as np

#roc curve
fpr,tpr,_=roc_curve(y_test,y_pred_proba)

plt.plot(fpr, tpr)
plt.plot([0,1],[0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

importances = calibrated_model.base_estimator.feature_importances_
feature_names = X.columns

importance_df = sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True
)

print("\nTop Feature Importances:")
for name, score in importance_df[:10]:
    print(name, round(score, 4))