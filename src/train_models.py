"""Entrenamiento comparativo de los 3 modelos de Machine Learning sobre DataCo Smart Supply Chain.

Cumple las reglas metodológicas del curso (ESP325 - CUN):
- Nunca sobrescribe los datasets originales; guarda versión limpia `data/dataco_clean.csv`.
- Evalúa Accuracy, Precision, Recall (Sensibilidad), Especificidad, F1-Score, ROC-AUC y PR-AUC.
- Compara métricas de Train vs Test para demostrar ausencia de sobreentrenamiento (overfitting).
- Exporta artefactos ligeros en `models/` y una plantilla de órdenes para predicción masiva CSV/Excel en Streamlit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.data_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_preprocessor,
    load_and_prepare_dataset,
)
from src.download_data import ensure_dataco_dataset
from src.models_nn import predict_proba_mlp, save_mlp_checkpoint, train_pytorch_mlp


def _subsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)
    fpr_s, tpr_s = _subsample_curve(fpr, tpr)
    rec_s, prec_s = _subsample_curve(rec_c[::-1], prec_c[::-1])
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / max(tn + fp, 1))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr_s, "tpr": tpr_s},
        "pr_curve": {"recall": rec_s, "precision": prec_s},
    }


def evaluate_train_check(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "train_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "train_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "train_roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def extract_eda_summary(df: pd.DataFrame, raw_stats: dict[str, Any]) -> dict[str, Any]:
    """Genera resúmenes compactos del ERP y access logs para el dashboard de Streamlit."""
    by_mode = (
        df.groupby("Shipping Mode")
        .agg(orders=(TARGET_COL, "count"), late_rate=(TARGET_COL, "mean"), avg_sales=("Sales", "mean"))
        .reset_index()
        .sort_values("late_rate", ascending=False)
    )
    by_market = (
        df.groupby("Market")
        .agg(orders=(TARGET_COL, "count"), late_rate=(TARGET_COL, "mean"), total_sales=("Sales", "sum"))
        .reset_index()
        .sort_values("orders", ascending=False)
    )
    by_region = (
        df.groupby("Order Region")
        .agg(orders=(TARGET_COL, "count"), late_rate=(TARGET_COL, "mean"))
        .reset_index()
        .sort_values("late_rate", ascending=False)
        .head(12)
    )
    by_dept = (
        df.groupby("Department Name")
        .agg(
            orders=(TARGET_COL, "count"),
            late_rate=(TARGET_COL, "mean"),
            avg_web_views=("log_prod_views", "mean"),
        )
        .reset_index()
        .sort_values("orders", ascending=False)
    )
    by_month = (
        df.groupby("order_month")
        .agg(orders=(TARGET_COL, "count"), late_rate=(TARGET_COL, "mean"))
        .reset_index()
        .sort_values("order_month")
    )

    shipping_to_days = (
        df.groupby("Shipping Mode")["Days for shipment (scheduled)"]
        .median()
        .round()
        .astype(int)
        .to_dict()
    )
    dept_categories = (
        df.groupby("Department Name")["Category Name"]
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )
    market_regions = (
        df.groupby("Market")["Order Region"]
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )
    region_coords = (
        df.groupby("Order Region")[["Latitude", "Longitude"]]
        .median()
        .round(4)
        .to_dict(orient="index")
    )
    cat_defaults = (
        df.groupby("Category Name")
        .agg(
            unit_price=("Order Item Product Price", "median"),
            log_prod_views=("log_prod_views", "median"),
            log_prod_unique_ips=("log_prod_unique_ips", "median"),
            log_cat_views=("log_cat_views", "median"),
        )
        .round(2)
        .to_dict(orient="index")
    )
    dept_views_map = df.groupby("Department Name")["log_dept_views"].median().round(0).to_dict()

    # Matriz de correlación numérica clave para el EDA interactivo
    corr_cols = [
        TARGET_COL,
        "Days for shipment (scheduled)",
        "Order Item Quantity",
        "Order Item Product Price",
        "Order Item Discount Rate",
        "Sales",
        "order_hour",
        "order_items_count",
        "web_demand_intensity",
    ]
    corr_matrix = df[corr_cols].corr().round(3)

    return {
        "raw_stats": raw_stats,
        "by_shipping_mode": by_mode.round(4).to_dict(orient="records"),
        "by_market": by_market.round(4).to_dict(orient="records"),
        "by_region_top12": by_region.round(4).to_dict(orient="records"),
        "by_department": by_dept.round(4).to_dict(orient="records"),
        "by_month": by_month.round(4).to_dict(orient="records"),
        "corr_labels": corr_cols,
        "corr_values": corr_matrix.values.tolist(),
        "ui_catalogs": {
            "shipping_modes": sorted(df["Shipping Mode"].unique().tolist()),
            "shipping_to_days": shipping_to_days,
            "payment_types": sorted(df["Type"].unique().tolist()),
            "customer_segments": sorted(df["Customer Segment"].unique().tolist()),
            "markets": sorted(df["Market"].unique().tolist()),
            "market_regions": market_regions,
            "departments": sorted(df["Department Name"].unique().tolist()),
            "dept_categories": dept_categories,
            "region_coords": region_coords,
            "cat_defaults": cat_defaults,
            "dept_views_map": dept_views_map,
            "median_url_depth": round(float(df["log_prod_url_depth"].median()), 2),
            "median_avg_hour": round(float(df["log_prod_avg_hour"].median()), 2),
            "median_night_ratio": round(float(df["log_prod_night_ratio"].median()), 3),
        },
    }


def run_training_pipeline(data_dir: str | Path = "data", models_dir: str | Path = "models") -> dict[str, Any]:
    ensure_dataco_dataset(data_dir)
    data_path = Path(data_dir)
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    print("[1/5] Cargando e integrando ERP + Access Logs...")
    df, raw_stats = load_and_prepare_dataset(data_path)
    raw_stats["duplicates_exact"] = int(df.duplicated().sum())

    # Regla de Clase 3: guardar el dataset limpio con nuevo nombre (sin sobrescribir los originales)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    clean_out = data_path / "dataco_clean.csv"
    df[feature_cols + [TARGET_COL]].to_csv(clean_out, index=False)
    print(f"      Dataset limpio guardado sin sobrescribir originales: {clean_out.name} ({len(df):,} filas)")

    # Exportar muestra de 30 órdenes reales para probar Predicción Masiva (CSV/Excel) en Streamlit
    sample_batch = df[feature_cols].sample(n=30, random_state=42).reset_index(drop=True)
    sample_batch.to_csv(models_path / "sample_batch_orders.csv", index=False)

    X = df[feature_cols].copy()
    y = df[TARGET_COL].astype(int).to_numpy()

    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print("[2/5] Ajustando preprocesador (StandardScaler + OneHotEncoder) solo en Train...")
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)
    feature_names = [name.replace("num__", "").replace("cat__", "") for name in preprocessor.get_feature_names_out()]

    results: dict[str, Any] = {}

    # Modelo 1: Regresión Logística
    print("[3/5] Entrenando Modelo 1: Regresión Logística...")
    t0 = time.perf_counter()
    lr_model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    lr_model.fit(X_train, y_train)
    lr_time = time.perf_counter() - t0
    lr_prob_test = lr_model.predict_proba(X_test)[:, 1]
    lr_prob_train = lr_model.predict_proba(X_train)[:, 1]
    results["Regresión Logística"] = evaluate_predictions(y_test, lr_prob_test)
    results["Regresión Logística"].update(evaluate_train_check(y_train, lr_prob_train))
    results["Regresión Logística"]["train_seconds"] = round(lr_time, 2)
    results["Regresión Logística"]["family"] = "Clásico Lineal (Baseline)"
    print(
        f"      LR -> Test Acc={results['Regresión Logística']['accuracy']:.4f} "
        f"(Train={results['Regresión Logística']['train_accuracy']:.4f}) | "
        f"Spec={results['Regresión Logística']['specificity']:.4f} | "
        f"ROC-AUC={results['Regresión Logística']['roc_auc']:.4f}"
    )

    # Modelo 2: XGBoost
    print("[4/5] Entrenando Modelo 2: XGBoost...")
    t0 = time.perf_counter()
    neg_pos_ratio = float(np.sum(y_train == 0)) / max(float(np.sum(y_train == 1)), 1.0)
    xgb_model = XGBClassifier(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_lambda=2.0,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="logloss",
        early_stopping_rounds=25,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_time = time.perf_counter() - t0
    xgb_prob_test = xgb_model.predict_proba(X_test)[:, 1]
    xgb_prob_train = xgb_model.predict_proba(X_train)[:, 1]
    results["XGBoost"] = evaluate_predictions(y_test, xgb_prob_test)
    results["XGBoost"].update(evaluate_train_check(y_train, xgb_prob_train))
    results["XGBoost"]["train_seconds"] = round(xgb_time, 2)
    results["XGBoost"]["best_iteration"] = int(xgb_model.best_iteration)
    results["XGBoost"]["family"] = "Clásico Ensamble (Gradient Boosting)"
    print(
        f"      XGB -> Test Acc={results['XGBoost']['accuracy']:.4f} "
        f"(Train={results['XGBoost']['train_accuracy']:.4f}) | "
        f"Spec={results['XGBoost']['specificity']:.4f} | "
        f"ROC-AUC={results['XGBoost']['roc_auc']:.4f}"
    )

    # Modelo 3: Red Neuronal Profunda (PyTorch MLP)
    print("[5/5] Entrenando Modelo 3: Red Neuronal MLP (PyTorch)...")
    t0 = time.perf_counter()
    mlp_model, mlp_history = train_pytorch_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        hidden_dims=(128, 64, 32),
        dropouts=(0.30, 0.20, 0.10),
        epochs=35,
        batch_size=512,
        lr=1e-3,
        weight_decay=1e-4,
        patience=6,
        seed=42,
        verbose=True,
    )
    mlp_time = time.perf_counter() - t0
    mlp_prob_test = predict_proba_mlp(mlp_model, X_test, device="cpu")
    mlp_prob_train = predict_proba_mlp(mlp_model, X_train, device="cpu")
    results["Red Neuronal MLP (PyTorch)"] = evaluate_predictions(y_test, mlp_prob_test)
    results["Red Neuronal MLP (PyTorch)"].update(evaluate_train_check(y_train, mlp_prob_train))
    results["Red Neuronal MLP (PyTorch)"]["train_seconds"] = round(mlp_time, 2)
    results["Red Neuronal MLP (PyTorch)"]["epochs_run"] = len(mlp_history["train_loss"])
    results["Red Neuronal MLP (PyTorch)"]["family"] = "Deep Learning (PyTorch MLP)"
    print(
        f"      MLP -> Test Acc={results['Red Neuronal MLP (PyTorch)']['accuracy']:.4f} "
        f"(Train={results['Red Neuronal MLP (PyTorch)']['train_accuracy']:.4f}) | "
        f"Spec={results['Red Neuronal MLP (PyTorch)']['specificity']:.4f} | "
        f"ROC-AUC={results['Red Neuronal MLP (PyTorch)']['roc_auc']:.4f}"
    )

    xgb_imp = sorted(
        zip(feature_names, xgb_model.feature_importances_.tolist()),
        key=lambda t: t[1],
        reverse=True,
    )[:15]
    lr_coefs = sorted(
        zip(feature_names, lr_model.coef_[0].tolist()),
        key=lambda t: abs(t[1]),
        reverse=True,
    )[:15]

    eda_summary = extract_eda_summary(df, raw_stats)
    summary_payload = {
        "dataset_splits": {
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "test_rows": int(len(y_test)),
            "n_encoded_features": int(X_train.shape[1]),
            "n_raw_numeric": len(NUMERIC_FEATURES),
            "n_raw_categorical": len(CATEGORICAL_FEATURES),
        },
        "models": results,
        "mlp_history": {
            k: [round(float(v), 5) for v in vals] for k, vals in mlp_history.items()
        },
        "feature_importance": {
            "xgboost_top15": [{"feature": f, "importance": round(float(v), 5)} for f, v in xgb_imp],
            "logistic_top15": [{"feature": f, "coef": round(float(v), 5)} for f, v in lr_coefs],
        },
        "eda": eda_summary,
    }

    joblib.dump(preprocessor, models_path / "preprocessor.joblib", compress=3)
    joblib.dump(lr_model, models_path / "logistic_regression.joblib", compress=3)
    joblib.dump(xgb_model, models_path / "xgboost_model.joblib", compress=3)
    save_mlp_checkpoint(
        mlp_model,
        models_path / "pytorch_mlp.pt",
        metadata={"feature_count": int(X_train.shape[1])},
    )
    (models_path / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[OK] Artefactos guardados en: {models_path.resolve()}")
    return summary_payload


if __name__ == "__main__":
    run_training_pipeline()
