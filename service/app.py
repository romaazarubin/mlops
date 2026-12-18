from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sqlite3
from logging.config import dictConfig

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
except ImportError:
    import predict as prediction_models

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT
            )
            """
        )
        conn.commit()


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (timestamp, model, status, raw_input, features, prediction, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
        })

    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
    }
    return records, stats


init_db()


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    if app.config["predictor"] is None:
        app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])

    data = request.get_json()
    app.logger.info(f"Request data: {data}")

    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms_1 = int(data["rooms"]) == 1
        rooms_2 = int(data["rooms"]) == 2
        rooms_3 = int(data["rooms"]) == 3
        first_floor = int(data["floor"]) == 1
        last_floor = int(data["floor"]) == floors_count
    except (ValueError, KeyError, TypeError) as exc:
        log_prediction(raw_input=data or {}, features=None, output_price=None, status="error", error=str(exc))
        return {"status": "error", "data": "Ошибка парсинга данных"}

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms_1,
        "rooms_2": rooms_2,
        "rooms_3": rooms_3,
        "first_floor": first_floor,
        "last_floor": last_floor,
    }
    row = [features[name] for name in prediction_models.FEATURES]

    try:
        price = app.config["predictor"]([row])[0]
        price = int(price)
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        log_prediction(raw_input=data, features=features, output_price=None, status="error", error=str(exc))
        return {"status": "error", "data": str(exc)}, 501

    app.logger.info(f"Prediction: {price} | Features: {features}")
    log_prediction(raw_input=data, features=features, output_price=price, status="success")

    return {"status": "success", "data": price}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        db_path=DB_PATH,
        active_model=app.config.get("model_name", MODEL_NAME),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
