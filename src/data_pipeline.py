"""Pipeline modular de integración multi-fuente, limpieza e ingeniería de características.

Integra órdenes ERP (`DataCoSupplyChainDataset.csv`) con logs web tokenizados
(`tokenized_access_logs.csv`) previniendo estrictamente el data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COL = "Late_delivery_risk"

# Columnas con fuga de información (conocidas solo después del envío) o PII / sin varianza
LEAKAGE_AND_DROP_COLS = [
    "Days for shipping (real)",
    "Delivery Status",
    "Order Status",
    "shipping date (DateOrders)",
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Street",
    "Customer Zipcode",
    "Order Zipcode",
    "Product Description",
    "Product Image",
    "Product Status",
]

NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Sales",
    "Order Profit Per Order",
    "Latitude",
    "Longitude",
    "order_month",
    "order_dayofweek",
    "order_day",
    "order_hour",
    "is_weekend",
    "order_hour_sin",
    "order_hour_cos",
    "order_month_sin",
    "order_month_cos",
    "order_items_count",
    "order_total_value",
    "unit_profit_margin",
    "sales_per_scheduled_day",
    "web_demand_intensity",
    "log_prod_unique_ips",
    "log_prod_avg_hour",
    "log_prod_night_ratio",
    "log_prod_url_depth",
    "log_dept_views_log1p",
    "log_cat_views_log1p",
    "prod_share_of_dept_traffic",
    "has_web_log_signal",
]

CATEGORICAL_FEATURES = [
    "Shipping Mode",
    "Type",
    "Customer Segment",
    "Market",
    "Order Region",
    "Department Name",
    "Category Name",
]


def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def aggregate_access_logs(logs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tokeniza URLs y agrega señales de demanda digital por producto, categoría y departamento."""
    logs_clean = logs.copy()
    logs_clean["product_key"] = _normalize_text(logs_clean["Product"])
    logs_clean["category_key"] = _normalize_text(logs_clean["Category"])
    logs_clean["department_key"] = _normalize_text(logs_clean["Department"])

    # Tokenización ligera de la URL (profundidad de segmentos no vacíos)
    logs_clean["url_token_depth"] = (
        logs_clean["url"].astype(str).str.strip("/").str.split("/").str.len().astype(float)
    )
    logs_clean["is_night_hit"] = ((logs_clean["Hour"] < 6) | (logs_clean["Hour"] >= 22)).astype(float)

    prod_agg = (
        logs_clean.groupby("product_key", as_index=False)
        .agg(
            log_prod_views=("ip", "count"),
            log_prod_unique_ips=("ip", "nunique"),
            log_prod_avg_hour=("Hour", "mean"),
            log_prod_night_ratio=("is_night_hit", "mean"),
            log_prod_url_depth=("url_token_depth", "mean"),
        )
    )

    dept_agg = (
        logs_clean.groupby("department_key", as_index=False)
        .agg(log_dept_views=("ip", "count"))
    )

    cat_agg = (
        logs_clean.groupby("category_key", as_index=False)
        .agg(log_cat_views=("ip", "count"))
    )

    return {"product": prod_agg, "department": dept_agg, "category": cat_agg}


def load_and_prepare_dataset(data_dir: str | Path = "data") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carga ambas fuentes, realiza el cruce multi-tabla y aplica ingeniería de características."""
    data_path = Path(data_dir)
    erp_path = data_path / "DataCoSupplyChainDataset.csv"
    logs_path = data_path / "tokenized_access_logs.csv"

    erp = pd.read_csv(erp_path, encoding="latin1")
    logs = pd.read_csv(logs_path, encoding="latin1")

    raw_stats: dict[str, Any] = {
        "erp_raw_rows": int(len(erp)),
        "erp_raw_cols": int(erp.shape[1]),
        "logs_raw_rows": int(len(logs)),
        "logs_raw_cols": int(logs.shape[1]),
        "canceled_rows_removed": int((erp["Delivery Status"] == "Shipping canceled").sum()),
    }

    # Filtrar órdenes canceladas/fraude para evaluar entregas efectivamente despachadas
    df = erp.loc[erp["Delivery Status"] != "Shipping canceled"].copy()

    # Normalización de texto en columnas categóricas y llaves de cruce
    for col in ["Shipping Mode", "Type", "Customer Segment", "Market", "Order Region", "Department Name", "Category Name", "Product Name"]:
        df[col] = df[col].astype(str).str.strip()

    df["product_key"] = _normalize_text(df["Product Name"])
    df["category_key"] = _normalize_text(df["Category Name"])
    df["department_key"] = _normalize_text(df["Department Name"])

    # Integración multi-fuente con logs de acceso tokenizados
    log_aggs = aggregate_access_logs(logs)
    df = df.merge(log_aggs["product"], on="product_key", how="left")
    df = df.merge(log_aggs["department"], on="department_key", how="left")
    df = df.merge(log_aggs["category"], on="category_key", how="left")

    raw_stats["product_log_match_rate"] = float(df["log_prod_views"].notna().mean())
    raw_stats["dept_log_match_rate"] = float(df["log_dept_views"].notna().mean())
    raw_stats["cat_log_match_rate"] = float(df["log_cat_views"].notna().mean())

    df["has_web_log_signal"] = df["log_prod_views"].notna().astype(int)
    for col in ["log_prod_views", "log_prod_unique_ips", "log_dept_views", "log_cat_views"]:
        df[col] = df[col].fillna(0.0)
    df["log_prod_avg_hour"] = df["log_prod_avg_hour"].fillna(12.0)
    df["log_prod_night_ratio"] = df["log_prod_night_ratio"].fillna(0.0)
    df["log_prod_url_depth"] = df["log_prod_url_depth"].fillna(df["log_prod_url_depth"].median())

    # Ingeniería de características temporales (fecha de creación de la orden)
    order_dt = pd.to_datetime(df["order date (DateOrders)"], format="mixed", errors="coerce")
    df["order_month"] = order_dt.dt.month.fillna(6).astype(int)
    df["order_dayofweek"] = order_dt.dt.dayofweek.fillna(2).astype(int)
    df["order_day"] = order_dt.dt.day.fillna(15).astype(int)
    df["order_hour"] = order_dt.dt.hour.fillna(12).astype(int)
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)

    df["order_hour_sin"] = np.sin(2.0 * np.pi * df["order_hour"] / 24.0)
    df["order_hour_cos"] = np.cos(2.0 * np.pi * df["order_hour"] / 24.0)
    df["order_month_sin"] = np.sin(2.0 * np.pi * df["order_month"] / 12.0)
    df["order_month_cos"] = np.cos(2.0 * np.pi * df["order_month"] / 12.0)

    # Características de canasta por Order Id (disponibles en el checkout)
    order_basket = (
        df.groupby("Order Id", as_index=False)
        .agg(order_items_count=("Order Item Id", "count"), order_total_value=("Sales", "sum"))
    )
    df = df.merge(order_basket, on="Order Id", how="left")

    # Ratios financieros y de demanda digital
    df["unit_profit_margin"] = df["Order Profit Per Order"] / (df["Sales"].abs() + 1.0)
    df["sales_per_scheduled_day"] = df["Sales"] / (df["Days for shipment (scheduled)"] + 1.0)
    df["web_demand_intensity"] = np.log1p(df["log_prod_views"])
    df["log_dept_views_log1p"] = np.log1p(df["log_dept_views"])
    df["log_cat_views_log1p"] = np.log1p(df["log_cat_views"])
    df["prod_share_of_dept_traffic"] = df["log_prod_views"] / (df["log_dept_views"] + 1.0)

    raw_stats["final_rows"] = int(len(df))
    raw_stats["positive_rate"] = float(df[TARGET_COL].mean())

    return df, raw_stats


def build_preprocessor() -> ColumnTransformer:
    """Construye el preprocesador scikit-learn sin fuga de datos entre train y test."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_single_order_features(payload: dict[str, Any]) -> pd.DataFrame:
    """Transforma un diccionario de entrada del simulador Streamlit en un DataFrame de 1 fila."""
    days_sched = float(payload["days_scheduled"])
    qty = float(payload["quantity"])
    unit_price = float(payload["unit_price"])
    discount_rate = float(payload["discount_rate"])
    sales = unit_price * qty * (1.0 - discount_rate)
    profit = sales * float(payload["profit_margin"])
    order_items_count = float(payload["order_items_count"])
    order_total_value = max(sales, sales * order_items_count * 0.85)

    month = int(payload["order_month"])
    dow = int(payload["order_dayofweek"])
    day = int(payload["order_day"])
    hour = int(payload["order_hour"])

    prod_views = float(payload["log_prod_views"])
    dept_views = max(float(payload["log_dept_views"]), prod_views)
    cat_views = max(float(payload["log_cat_views"]), prod_views)

    row = {
        "Days for shipment (scheduled)": days_sched,
        "Order Item Quantity": qty,
        "Order Item Product Price": unit_price,
        "Order Item Discount Rate": discount_rate,
        "Sales": sales,
        "Order Profit Per Order": profit,
        "Latitude": float(payload["latitude"]),
        "Longitude": float(payload["longitude"]),
        "order_month": month,
        "order_dayofweek": dow,
        "order_day": day,
        "order_hour": hour,
        "is_weekend": int(dow >= 5),
        "order_hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "order_hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "order_month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "order_month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "order_items_count": order_items_count,
        "order_total_value": order_total_value,
        "unit_profit_margin": profit / (abs(sales) + 1.0),
        "sales_per_scheduled_day": sales / (days_sched + 1.0),
        "web_demand_intensity": float(np.log1p(prod_views)),
        "log_prod_unique_ips": float(payload["log_prod_unique_ips"]),
        "log_prod_avg_hour": float(payload["log_prod_avg_hour"]),
        "log_prod_night_ratio": float(payload["log_prod_night_ratio"]),
        "log_prod_url_depth": float(payload["log_prod_url_depth"]),
        "log_dept_views_log1p": float(np.log1p(dept_views)),
        "log_cat_views_log1p": float(np.log1p(cat_views)),
        "prod_share_of_dept_traffic": prod_views / (dept_views + 1.0),
        "has_web_log_signal": int(prod_views > 0),
        "Shipping Mode": str(payload["shipping_mode"]),
        "Type": str(payload["payment_type"]),
        "Customer Segment": str(payload["customer_segment"]),
        "Market": str(payload["market"]),
        "Order Region": str(payload["order_region"]),
        "Department Name": str(payload["department_name"]),
        "Category Name": str(payload["category_name"]),
    }
    return pd.DataFrame([row])
