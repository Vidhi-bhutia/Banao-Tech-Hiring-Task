from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test_unlabelled.csv"
CUSTOMERS_PATH = ROOT / "customers.csv"
PRODUCTS_PATH = ROOT / "products.csv"
SUBMISSION_PATH = ROOT / "predictions.csv"
POLICY_CALL_THRESHOLD = 45 / (0.35 * 1150)
VALIDATION_START = pd.Timestamp("2026-04-01")

REQUIRED_ORDER_FIELDS = [
    "order_placed_at",
    "customer_id",
    "sku",
    "sales_channel",
    "payment_mode",
    "discount_pct",
    "qty",
    "order_value_inr",
    "promised_delivery_days",
    "delivery_pincode",
    "is_gift",
    "customer_prior_orders",
    "customer_prior_returns",
]
NUMERIC_INPUT_FIELDS = [
    "discount_pct",
    "qty",
    "order_value_inr",
    "promised_delivery_days",
    "customer_prior_orders",
    "customer_prior_returns",
]
NUMERIC_FEATURES = [
    "discount_pct",
    "qty",
    "promised_delivery_days",
    "customer_prior_orders",
    "customer_prior_returns",
    "prior_return_rate",
    "customer_tenure_days",
    "product_list_price_log",
    "warranty_months",
    "price_to_list_ratio",
    "no_address_captured",
    "order_hour",
    "order_weekday",
    "order_month",
]
CATEGORICAL_FEATURES = [
    "sales_channel",
    "payment_mode",
    "is_gift",
    "shield_member",
    "customer_state",
    "product_family",
    "sku",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_reference_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    customers = pd.read_csv(CUSTOMERS_PATH, dtype={"customer_id": str})
    products = pd.read_csv(PRODUCTS_PATH, dtype={"sku": str})
    if customers["customer_id"].duplicated().any():
        raise ValueError("customers.csv contains duplicate customer_id values.")
    if products["sku"].duplicated().any():
        raise ValueError("products.csv contains duplicate sku values.")
    return customers, products


def load_orders(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"customer_id": str, "sku": str, "delivery_pincode": str})


def make_features(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_ORDER_FIELDS) - set(orders.columns))
    if missing:
        raise ValueError("Missing required order fields: " + ", ".join(missing))

    frame = orders.copy()
    placed = pd.to_datetime(frame["order_placed_at"], errors="coerce")
    if placed.isna().any():
        raise ValueError("order_placed_at must contain valid timestamps.")
    for column in NUMERIC_INPUT_FIELDS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any() or not np.isfinite(frame[column]).all():
            raise ValueError(column + " must contain finite numeric values.")
    if (frame["qty"] <= 0).any():
        raise ValueError("qty must be greater than zero.")
    if (frame["order_value_inr"] < 0).any():
        raise ValueError("order_value_inr cannot be negative.")
    if not frame["discount_pct"].between(0, 100).all():
        raise ValueError("discount_pct must be between 0 and 100.")
    if (frame["promised_delivery_days"] < 0).any():
        raise ValueError("promised_delivery_days cannot be negative.")
    if (frame["customer_prior_orders"] < 0).any() or (
        frame["customer_prior_returns"] < 0
    ).any():
        raise ValueError("Prior order and return counts cannot be negative.")
    if not frame["is_gift"].isin(["Y", "N"]).all():
        raise ValueError("is_gift must be Y or N.")

    frame = frame.merge(
        customers[["customer_id", "state", "signup_date", "shield_member"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        products[["sku", "family", "list_price_inr", "warranty_months"]],
        on="sku",
        how="left",
        validate="many_to_one",
    )

    signup = pd.to_datetime(frame["signup_date"], errors="coerce")
    tenure_days = (placed - signup).dt.days
    raw_ratio = frame["order_value_inr"] / (
        frame["qty"] * pd.to_numeric(frame["list_price_inr"], errors="coerce")
    )
    # October 2025 gateway amounts are inflated by 100x in the export.
    adjusted_ratio = np.where(raw_ratio >= 10, raw_ratio / 100, raw_ratio)

    postal = frame["delivery_pincode"].fillna("").astype(str).str.strip().str.zfill(6)
    features = pd.DataFrame(index=frame.index)
    features["discount_pct"] = frame["discount_pct"]
    features["qty"] = frame["qty"]
    features["promised_delivery_days"] = frame["promised_delivery_days"]
    features["customer_prior_orders"] = frame["customer_prior_orders"]
    features["customer_prior_returns"] = frame["customer_prior_returns"]
    features["prior_return_rate"] = frame["customer_prior_returns"] / frame[
        "customer_prior_orders"
    ].clip(lower=1)
    features["customer_tenure_days"] = tenure_days.clip(lower=0)
    features["product_list_price_log"] = np.log1p(
        pd.to_numeric(frame["list_price_inr"], errors="coerce").clip(lower=0)
    )
    features["warranty_months"] = pd.to_numeric(
        frame["warranty_months"], errors="coerce"
    )
    features["price_to_list_ratio"] = pd.Series(adjusted_ratio, index=frame.index).clip(
        lower=0, upper=2
    )
    features["no_address_captured"] = postal.eq("000000").astype(int)
    features["order_hour"] = placed.dt.hour
    features["order_weekday"] = placed.dt.dayofweek
    features["order_month"] = placed.dt.month
    features["sales_channel"] = frame["sales_channel"]
    features["payment_mode"] = frame["payment_mode"]
    features["is_gift"] = frame["is_gift"]
    features["shield_member"] = frame["shield_member"].fillna("Unknown")
    features["customer_state"] = frame["state"].fillna("Unknown")
    features["product_family"] = frame["family"].fillna("Unknown")
    features["sku"] = frame["sku"].fillna("Unknown")
    return features[FEATURE_COLUMNS]


def make_pipeline() -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(C=0.5, max_iter=1500)),
        ]
    )


def deduplicate_training_data(orders: pd.DataFrame) -> pd.DataFrame:
    duplicate_labels = orders.groupby("order_id")["returned"].nunique()
    if (duplicate_labels > 1).any():
        raise ValueError("Duplicate order_id values have conflicting returned labels.")
    return orders.drop_duplicates("order_id", keep="first").copy()


def fit_model(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> Pipeline:
    features = make_features(orders, customers, products)
    labels = pd.to_numeric(orders["returned"], errors="raise").astype(int)
    if not labels.isin([0, 1]).all():
        raise ValueError("returned must contain only 0 and 1.")
    pipeline = make_pipeline()
    pipeline.fit(features, labels)
    return pipeline


def probability_logits(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_calibrator(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> LogisticRegression:
    """Fit a probability correction on the latest quarter scored strictly out of time."""
    placed = pd.to_datetime(orders["order_placed_at"], errors="raise")
    latest = placed.max()
    quarter_start = pd.Timestamp(
        year=latest.year,
        month=((latest.month - 1) // 3) * 3 + 1,
        day=1,
    )
    calibration_training = orders.loc[placed < quarter_start]
    calibration_period = orders.loc[placed >= quarter_start]
    if calibration_training.empty or calibration_period.empty:
        raise ValueError("A prior training period and a complete recent quarter are required to calibrate.")
    calibration_model = fit_model(calibration_training, customers, products)
    calibration_probabilities = calibration_model.predict_proba(
        make_features(calibration_period, customers, products)
    )[:, 1]
    calibrator = LogisticRegression(C=1e6, max_iter=1000)
    calibrator.fit(
        probability_logits(calibration_probabilities),
        calibration_period["returned"].astype(int).to_numpy(),
    )
    return calibrator


def apply_calibration(
    model: Pipeline,
    calibrator: LogisticRegression,
    features: pd.DataFrame,
) -> np.ndarray:
    raw_probabilities = model.predict_proba(features)[:, 1]
    return calibrator.predict_proba(probability_logits(raw_probabilities))[:, 1]


def get_reasons(
    pipeline: Pipeline,
    features: pd.DataFrame,
    order: dict[str, Any],
) -> list[str]:
    preprocess = pipeline.named_steps["preprocess"]
    encoded = preprocess.transform(features)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    contributions = encoded[0] * pipeline.named_steps["model"].coef_[0]
    names = preprocess.get_feature_names_out()
    ranked = np.argsort(contributions)[::-1]
    reasons: list[str] = []
    seen: set[str] = set()

    for index in ranked:
        if contributions[index] <= 0.01:
            break
        name = str(names[index]).split("__", 1)[-1]
        reason = reason_for_feature(name, order)
        if reason and reason not in seen:
            reasons.append(reason)
            seen.add(reason)
        if len(reasons) == 3:
            break

    if not reasons:
        reasons.append(
            "The score reflects a combination of order and customer-history patterns."
        )
    reasons.append("These are historical associations, not causes or a guarantee.")
    return reasons


def reason_for_feature(name: str, order: dict[str, Any]) -> str | None:
    if name in {"customer_prior_returns", "prior_return_rate"}:
        count = int(float(order.get("customer_prior_returns", 0)))
        if count:
            return f"Past returns on the account raised the score ({count} previously recorded)."
        return "The prior-return pattern for this order raised the score."
    if name == "payment_mode_cod" and str(order.get("payment_mode", "")).lower() == "cod":
        return "Cash-on-delivery orders were a higher-risk segment in historical data."
    if name == "sales_channel_marketplace" and order.get("sales_channel") == "marketplace":
        return "Marketplace orders were a higher-risk segment in historical data."
    if name == "shield_member_Y":
        return (
            "Shield-member orders showed higher return propensity; use a helpful call, "
            "not an automatic hold."
        )
    if name == "no_address_captured" and str(order.get("delivery_pincode", "")).zfill(6) == "000000":
        return "No delivery pincode was captured, so confirming the delivery details may help."
    if name == "customer_prior_orders":
        return "The customer's order history raised the score."
    if name == "discount_pct":
        return "The checkout discount level raised the score."
    if name == "promised_delivery_days":
        return "The promised delivery window raised the score."
    if name.startswith("product_family_"):
        family = name.removeprefix("product_family_")
        return f"{family} orders contributed to the score in historical data."
    if name.startswith("payment_mode_"):
        return "The payment-method pattern contributed to the score."
    if name.startswith("sales_channel_"):
        return "The sales-channel pattern contributed to the score."
    if name in {"order_month", "order_hour", "order_weekday"}:
        return "Order timing contributed to the score in historical data."
    if name in {"product_list_price_log", "price_to_list_ratio", "warranty_months"}:
        return "The product and price pattern contributed to the score."
    if name in {"customer_tenure_days", "customer_state"} or name.startswith(
        "customer_state_"
    ):
        return "The broad customer-segment pattern contributed to the score."
    return None


class ReturnsRiskService:
    def __init__(
        self,
        pipeline: Pipeline,
        customers: pd.DataFrame,
        products: pd.DataFrame,
    ) -> None:
        self.pipeline = pipeline
        self.customers = customers
        self.products = products
        self.customer_ids = set(customers["customer_id"].astype(str))
        self.skus = set(products["sku"].astype(str))

    def predict(self, order: dict[str, Any]) -> dict[str, Any]:
        features = make_features(pd.DataFrame([order]), self.customers, self.products)
        score = float(self.pipeline.predict_proba(features)[0, 1])
        warnings = []
        if str(order["customer_id"]) not in self.customer_ids:
            warnings.append(
                "Customer reference not found; customer segment features use an unknown value."
            )
        if str(order["sku"]) not in self.skus:
            warnings.append(
                "Product reference not found; product family and price features are incomplete."
            )
        return {
            "order_id": order.get("order_id"),
            "score": round(score, 6),
            "score_type": "relative_risk_score",
            "recommended_action": (
                "Use the score to prioritize a capped, measured confirmation-call pilot; "
                "do not automatically hold."
            ),
            "data_warnings": warnings,
            "reasons": get_reasons(
                self.pipeline,
                features,
                order,
            ),
        }


def evaluate_holdout(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> dict[str, Any]:
    placed = pd.to_datetime(orders["order_placed_at"], errors="raise")
    train_mask = placed < VALIDATION_START
    validation_mask = ~train_mask
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("The chronological holdout requires data on both sides of 2026-04-01.")
    train = orders.loc[train_mask]
    validation = orders.loc[validation_mask]
    calibrator = fit_calibrator(train, customers, products)
    model = fit_model(train, customers, products)
    validation_features = make_features(validation, customers, products)
    probabilities = apply_calibration(model, calibrator, validation_features)
    labels = validation["returned"].astype(int).to_numpy()
    threshold = POLICY_CALL_THRESHOLD
    called = probabilities >= threshold
    selected_probabilities = probabilities[called]
    expected_avoided = float(selected_probabilities.sum() * 0.35)
    call_cost = int(called.sum()) * 45
    actual_returns_called = int(labels[called].sum())
    top_count = max(1, int(np.ceil(len(labels) * 0.10)))
    top_indices = np.argsort(probabilities)[-top_count:]
    top_twenty_count = max(1, int(np.ceil(len(labels) * 0.20)))
    top_twenty_indices = np.argsort(probabilities)[-top_twenty_count:]
    return {
        "validation_start": VALIDATION_START.strftime("%Y-%m-%d"),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "validation_return_rate": float(labels.mean()),
        "mean_predicted_return_rate": float(probabilities.mean()),
        "accuracy_at_0_5": float(accuracy_score(labels, probabilities >= 0.5)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "call_threshold": float(threshold),
        "call_share": float(called.mean()),
        "call_precision": float(precision_score(labels, called, zero_division=0)),
        "call_recall": float(recall_score(labels, called, zero_division=0)),
        "calls": int(called.sum()),
        "realized_returns_in_called_group": actual_returns_called,
        "estimated_returns_prevented_if_policy_transfers": expected_avoided,
        "call_cost_inr": call_cost,
        "estimated_net_savings_inr_if_policy_transfers": expected_avoided * 1150 - call_cost,
        "holdout_label_returns_prevented_at_35pct": actual_returns_called * 0.35,
        "holdout_label_net_savings_at_35pct_inr": actual_returns_called * 0.35 * 1150 - call_cost,
        "top_10pct_precision": float(labels[top_indices].mean()),
        "top_20pct_precision": float(labels[top_twenty_indices].mean()),
        "no_flag_accuracy": float(accuracy_score(labels, np.zeros(len(labels), dtype=int))),
    }


def write_predictions(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    model: Pipeline,
) -> None:
    features = make_features(orders, customers, products)
    scores = model.predict_proba(features)[:, 1]
    submission = pd.DataFrame({"order_id": orders["order_id"], "score": scores})
    if submission["order_id"].duplicated().any():
        raise ValueError("test_unlabelled.csv contains duplicate order_id values.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Model produced a non-finite or out-of-range score.")
    submission.to_csv(SUBMISSION_PATH, index=False)


def build_service() -> tuple[ReturnsRiskService, dict[str, Any]]:
    customers, products = load_reference_data()
    raw_train = load_orders(TRAIN_PATH)
    training = deduplicate_training_data(raw_train)
    metrics = evaluate_holdout(training, customers, products)
    model = fit_model(training, customers, products)
    test_orders = load_orders(TEST_PATH)
    write_predictions(test_orders, customers, products, model)
    return ReturnsRiskService(model, customers, products), metrics


def print_metrics(metrics: dict[str, Any]) -> None:
    print(json.dumps(metrics, indent=2))


def create_handler(service: ReturnsRiskService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            if urlparse(self.path).path not in {"/", "/index.html"}:
                self._send_json(404, {"error": "Not found."})
                return
            page = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/predict":
                self._send_json(404, {"error": "Not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Content-Length must be an integer."})
                return
            if length <= 0 or length > 65536:
                self._send_json(413, {"error": "Request body must be between 1 and 65536 bytes."})
                return
            try:
                payload = json.loads(self.rfile.read(length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Request body must be valid JSON."})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "Request JSON must be a single order object."})
                return
            missing = sorted(set(REQUIRED_ORDER_FIELDS) - set(payload))
            if missing:
                self._send_json(
                    400,
                    {"error": "Missing required fields: " + ", ".join(missing)},
                )
                return
            try:
                result = service.predict(payload)
            except (TypeError, ValueError, OverflowError) as error:
                self._send_json(422, {"error": str(error)})
                return
            self._send_json(200, result)

        def log_message(self, format: str, *args: Any) -> None:
            print("%s - %s" % (self.address_string(), format % args))

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Kestrel returns-risk demo service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    customers, products = load_reference_data()
    training = deduplicate_training_data(load_orders(TRAIN_PATH))
    metrics = evaluate_holdout(training, customers, products)
    print_metrics(metrics)
    if args.evaluate_only:
        return

    model = fit_model(training, customers, products)
    test_orders = load_orders(TEST_PATH)
    write_predictions(test_orders, customers, products, model)
    print(f"Wrote {len(test_orders)} scores to {SUBMISSION_PATH.name}.")

    server = ThreadingHTTPServer((args.host, args.port), create_handler(
        ReturnsRiskService(model, customers, products)
    ))
    print(f"Serving on http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping service.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
