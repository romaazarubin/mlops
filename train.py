"""Сравнение моделей оценки квартиры и регистрация лучшей в MLflow."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------- Конфигурация -----------------------------
DATA_PATH = "features/train_features.csv"
TARGET_COL = "price"

# Подготовленные признаки (порядок строго как в service/predict.py)
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

PARAMS = {
    "test_size": 0.2,
    "random_state": 42,
}

CANDIDATES = {
    "baseline_const": {"model": "constant", "value": 10_000_000},
    "baseline_median": {"model": "median"},
    "linear": {"model": "linear", "log_target": True},
    "ridge": {"model": "ridge", "alpha": 100, "log_target": True},
}
CV_FOLDS = 5
EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    before = len(df)
    df = df.dropna()
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]

    df = df[np.isfinite(df).all(axis=1)]
    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Выравниваем типы данных под то, что присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)

    return df


# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "constant":
        return DummyRegressor(strategy="constant", constant=params["value"])
    if params["model"] == "median":
        return DummyRegressor(strategy="median")
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=PARAMS["random_state"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])

    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_percent": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def data_tags() -> dict:
    raw_pointer = yaml.safe_load(Path("data.dvc").read_text(encoding="utf-8"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "git_commit": revision,
        "dvc_data_md5": raw_pointer["outs"][0]["md5"],
        "train_features_sha256": hashlib.sha256(Path(DATA_PATH).read_bytes()).hexdigest(),
    }


def log_predictions(X, y, predictions):
    with tempfile.TemporaryDirectory() as tmp:
        pred_path = os.path.join(tmp, "test_predictions.csv")
        pd.DataFrame({
            **{c: X[c].values for c in FEATURE_COLS},
            "y_true": y.values,
            "y_pred": predictions,
            "abs_error": np.abs(y.values - predictions),
        }).to_csv(pred_path, index=False)
        mlflow.log_artifact(pred_path, artifact_path="predictions")


# ----------------------------- Обучение -----------------------------
def train():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"],
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=PARAMS["random_state"])
    tags = data_tags()
    results = {}

    for name, params in CANDIDATES.items():
        model = build_model(params)
        with mlflow.start_run(run_name=name, tags=tags) as run:
            mlflow.log_params({
                **params,
                **PARAMS,
                "cv_folds": CV_FOLDS,
                "n_samples": len(df),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "features": ",".join(FEATURE_COLS),
            })
            cv_predictions = cross_val_predict(model, X_train, y_train, cv=cv)
            cv_metrics = evaluate(y_train, cv_predictions)
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})

            model.fit(X_train, y_train)
            train_metrics = evaluate(y_train, model.predict(X_train))
            mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                input_example=X_train.head(3),
            )
            results[name] = {"run_id": run.info.run_id, "model": model,
                             "uri": model_info.model_uri, "cv_mae": cv_metrics["mae"]}
            print(f"{name}: cv_mae={cv_metrics['mae']:,.0f} руб.", flush=True)

    # Выбор по кросс-валидации до просмотра отложенной выборки.
    selected = min(results, key=lambda name: results[name]["cv_mae"])
    # Финально проверяем выбранную модель и медианный baseline.
    for name in dict.fromkeys((selected, "baseline_median")):
        result = results[name]
        predictions = result["model"].predict(X_test)
        metrics = evaluate(y_test, predictions)
        result["test_mae"] = metrics["mae"]
        with mlflow.start_run(run_id=result["run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            log_predictions(X_test, y_test, predictions)
        print(f"{name}: test_mae={metrics['mae']:,.0f} руб.", flush=True)

    if results[selected]["test_mae"] >= results["baseline_median"]["test_mae"]:
        selected = "baseline_median"

    winner = results[selected]
    version = mlflow.register_model(winner["uri"], REGISTERED_MODEL_NAME).version
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_TAG, version)
    client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "model_type", selected)
    with mlflow.start_run(run_id=winner["run_id"]):
        mlflow.set_tag("selection", CHAMPION_TAG)
    print(f"Champion: {selected}, {REGISTERED_MODEL_NAME} v{version}, run_id={winner['run_id']}", flush=True)


if __name__ == "__main__":
    train()
