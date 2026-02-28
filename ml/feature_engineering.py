import pandas as pd
import numpy as np


def engineer_features(df):

    #Interaction Features
    df["volatility_dependency"] = (
        df["volatility_exposure"] * (df["dependency_depth"] / 5)
    )

    df["risk_pressure"] = (
        df["volatility_exposure"] *
        df["timeline_compression"]
    )

    df["fragility_index"] = (
        df["stress_sensitivity"] *
        df["risk_concentration"]
    )

    #Stability Margin
    df["stability_margin"] = (
        df["resource_margin"] +
        df["slack_ratio"] -
        df["uncertainty_index"]
    )

    df["risk_proxy"] = (
        0.6 * df["volatility_dependency"] +
        0.5 * df["timeline_compression"] +
        0.5 * df["risk_concentration"] +
        0.5 * df["uncertainty_index"] +
        0.5 * df["stress_sensitivity"] -
        0.7 * df["resource_margin"] -
        0.6 * df["slack_ratio"]
    )
    #Nonlinear Transforms
    df["dependency_squared"] = df["dependency_depth"] ** 2
    df["inverse_resource"] = 1 / (df["resource_margin"] + 0.01)
    return df