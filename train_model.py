"""Train the models used by the web app and save them with joblib.

Run once:  python train_model.py
Creates:   models/titanic_tree.joblib, models/housing_linear.joblib,
           models/housing_tree.joblib, models/metadata.json
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

BASE = Path(__file__).parent
DATA, MODELS = BASE / "data", BASE / "models"
SEED = 42

TITANIC_FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
HOUSING_NUM = ["longitude", "latitude", "housing_median_age", "total_rooms",
               "total_bedrooms", "population", "households", "median_income"]
HOUSING_FEATURES = HOUSING_NUM + ["ocean_proximity"]


def train_titanic():
    df = pd.read_csv(DATA / "titanic.csv")
    X, y = df[TITANIC_FEATURES], df["survived"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ["pclass", "age", "sibsp", "parch", "fare"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["sex", "embarked"]),
    ])
    model = Pipeline([("prep", prep), ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=SEED))])
    model.fit(X_tr, y_tr)
    joblib.dump(model, MODELS / "titanic_tree.joblib")
    return model, {"test_accuracy": accuracy_score(y_te, model.predict(X_te)), "test_rows": len(y_te)}


def _housing_prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), HOUSING_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    ])


def train_housing():
    df = pd.read_csv(DATA / "housing.csv")
    X, y = df[HOUSING_FEATURES], df["median_house_value"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    models, meta = {}, {}
    for key, est in [("linear", LinearRegression()),
                     ("tree", DecisionTreeRegressor(max_depth=10, random_state=SEED))]:
        m = Pipeline([("prep", _housing_prep()), ("model", est)]).fit(X_tr, y_tr)
        pred = m.predict(X_te)
        joblib.dump(m, MODELS / f"housing_{key}.joblib")
        models[key] = m
        meta[key] = {"rmse": mean_squared_error(y_te, pred) ** 0.5, "r2": r2_score(y_te, pred)}
    return models, meta


def main():
    MODELS.mkdir(exist_ok=True)
    _, t_meta = train_titanic()
    _, h_meta = train_housing()
    meta = {"titanic": t_meta, "housing": h_meta}
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
