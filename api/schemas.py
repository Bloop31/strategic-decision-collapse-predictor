from pydantic import BaseModel

class DecisionInput(BaseModel):
    resource_margin: float
    dependency_depth: int
    volatility_exposure: float
    timeline_compression: float
    slack_ratio: float
    risk_concentration: float
    uncertainty_index: float
    stress_sensitivity: float