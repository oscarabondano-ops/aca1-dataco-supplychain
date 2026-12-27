"""Aplicación Interactiva Streamlit - ACA N° 1: DataCo Smart Supply Chain.

Alineada a las directrices de las sesiones ESP325 (CUN - Docente Hamilton Rivera Flor):
- Predicción individual en tiempo real + análisis What-If.
- Predicción masiva por carga de archivo CSV o Excel (st.file_uploader) con descarga de resultados.
- Comparativa rigurosa de los 3 modelos (Regresión Logística, XGBoost y Red Neuronal MLP en PyTorch),
  incluyendo Especificidad y control de sobreentrenamiento (Train vs. Test).
- Explicabilidad y Panel Analítico ERP + Access Logs con matriz de correlación.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_single_order_features,
)
from src.models_nn import load_mlp_checkpoint, predict_proba_mlp


st.set_page_config(
    page_title="DataCo Smart Supply Chain | Predictor de Retrasos ML & PyTorch",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = Path("models")
REQUIRED_BATCH_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_COLORS = {
    "Regresión Logística": "#38bdf8",
    "XGBoost": "#f59e0b",
    "Red Neuronal MLP (PyTorch)": "#a855f7",
}

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0f766e 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #f8fafc;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.72rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .badge-high {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .badge-med {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: #fef3c7;
            color: #92400e;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .badge-low {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: #dcfce7;
            color: #166534;
            font-weight: 700;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts() -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    lr_model = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    xgb_model = joblib.load(MODELS_DIR / "xgboost_model.joblib")
    mlp_model, _ = load_mlp_checkpoint(MODELS_DIR / "pytorch_mlp.pt", device="cpu")
    summary = json.loads((MODELS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    return preprocessor, lr_model, xgb_model, mlp_model, summary


def predict_all_models(
    order_df: pd.DataFrame,
    preprocessor: Any,
    lr_model: Any,
    xgb_model: Any,
    mlp_model: Any,
) -> dict[str, float]:
    X_proc = preprocessor.transform(order_df).astype(np.float32)
    return {
        "Regresión Logística": float(lr_model.predict_proba(X_proc)[0, 1]),
        "XGBoost": float(xgb_model.predict_proba(X_proc)[0, 1]),
        "Red Neuronal MLP (PyTorch)": float(predict_proba_mlp(mlp_model, X_proc, device="cpu")[0]),
    }


def predict_batch_models(
    batch_df: pd.DataFrame,
    preprocessor: Any,
    lr_model: Any,
    xgb_model: Any,
    mlp_model: Any,
    threshold: float,
) -> pd.DataFrame:
    X_proc = preprocessor.transform(batch_df[REQUIRED_BATCH_COLS]).astype(np.float32)
    p_lr = lr_model.predict_proba(X_proc)[:, 1]
    p_xgb = xgb_model.predict_proba(X_proc)[:, 1]
    p_mlp = predict_proba_mlp(mlp_model, X_proc, device="cpu")
    p_avg = (p_lr + p_xgb + p_mlp) / 3.0

    out = batch_df.copy()
    out["Prob_Regresion_Logistica"] = np.round(p_lr, 4)
    out["Prob_XGBoost"] = np.round(p_xgb, 4)
    out["Prob_PyTorch_MLP"] = np.round(p_mlp, 4)
    out["Prob_Consenso"] = np.round(p_avg, 4)
    out["Alerta_Retraso"] = np.where(p_xgb >= threshold, "ALTO RIESGO (Retraso)", "A Tiempo")
    return out


def risk_badge_html(prob: float, threshold: float) -> str:
    if prob >= max(threshold + 0.15, 0.70):
        return '<span class="badge-high">RIESGO ALTO DE RETRASO</span>'
    if prob >= threshold:
        return '<span class="badge-med">RIESGO MODERADO / ALERTA</span>'
    return '<span class="badge-low">ENTREGA A TIEMPO PROBABLE</span>'


def main() -> None:
    if not (MODELS_DIR / "evaluation_summary.json").exists():
        st.error(
            "No se encontraron los modelos entrenados en `models/`. "
            "Ejecuta primero `python -m src.train_models` o el notebook `notebooks/ACA1_DataCo_SupplyChain_ML.ipynb`."
        )
        st.stop()

    preprocessor, lr_model, xgb_model, mlp_model, summary = load_artifacts()
    raw_stats = summary["eda"]["raw_stats"]
    catalogs = summary["eda"]["ui_catalogs"]
    models_metrics = summary["models"]

    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/supply-chain.png", width=62)
        st.markdown("### ACA N° 1 – Aprendizaje Automático")
        st.caption(
            "CUN | Especialización en Inteligencia Artificial\n"
            "Autor: Oscar Javier Abondano Palacios\n"
            "Docente: Hamilton Rivera Flor"
        )
        st.divider()
        st.markdown("**Integración Multi-Fuente (ERP + Web)**")
        st.write(f"- Órdenes ERP crudas: **{raw_stats['erp_raw_rows']:,}**")
        st.write(f"- Órdenes despachadas: **{raw_stats['final_rows']:,}**")
        st.write(f"- Logs de acceso web: **{raw_stats['logs_raw_rows']:,}**")
        st.write(f"- Match Logs-Producto: **{raw_stats['product_log_match_rate']:.1%}**")
        st.divider()
        threshold = st.slider(
            "Umbral de decisión (alerta de retraso)",
            min_value=0.25,
            max_value=0.80,
            value=0.50,
            step=0.05,
            help="Reduce el umbral para priorizar Sensibilidad/Recall (capturar más retrasos antes del despacho).",
        )
        st.caption(
            "Un umbral menor detecta más entregas tardías (mayor Recall), "
            "mientras un umbral mayor protege la Especificidad y reduce falsas alarmas."
        )

    st.markdown(
        """
        <div class="hero-box">
            <h1>🚚 DataCo Smart Supply Chain — Sistema Predictivo de Retrasos Logísticos</h1>
            <p>
                Evaluación comparativa en tiempo real (individual y masiva CSV/Excel) con <strong>3 arquitecturas</strong>:
                Regresión Logística, XGBoost y Red Neuronal MLP en PyTorch, integrando órdenes ERP y logs web tokenizados.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_sim, tab_batch, tab_comp, tab_exp, tab_eda = st.tabs(
        [
            "🎯 Simulador Individual",
            "📂 Predicción Masiva (CSV/Excel)",
            "📊 Comparativa de los 3 Modelos",
            "🔍 Explicabilidad & Variables",
            "🏭 Panel Analítico ERP & Logs",
        ]
    )

    # =========================================================================
    # TAB 1: SIMULADOR INTERACTIVO INDIVIDUAL
    # =========================================================================
    with tab_sim:
        st.subheader("Simulación de Nueva Orden ERP en el Checkout")
        st.caption(
            "Configura los parámetros logísticos, comerciales y de demanda digital para estimar "
            "en vivo la probabilidad de retraso antes del despacho."
        )

        col_log, col_com, col_web = st.columns(3)

        with col_log:
            st.markdown("#### 1. Logística y Destino")
            shipping_mode = st.selectbox(
                "Modo de Envío",
                options=catalogs["shipping_modes"],
                index=catalogs["shipping_modes"].index("Standard Class")
                if "Standard Class" in catalogs["shipping_modes"]
                else 0,
            )
            default_days = int(catalogs["shipping_to_days"].get(shipping_mode, 4))
            days_scheduled = st.slider("Días programados de envío (SLA)", min_value=0, max_value=6, value=default_days)
            market = st.selectbox("Mercado destino", options=catalogs["markets"])
            regions_for_market = catalogs["market_regions"].get(market, ["Western Europe"])
            order_region = st.selectbox("Región destino", options=regions_for_market)
            coords = catalogs["region_coords"].get(order_region, {"Latitude": 34.0, "Longitude": -84.0})

            c_m, c_h = st.columns(2)
            with c_m:
                order_month = st.selectbox("Mes de orden", options=list(range(1, 13)), index=5)
            with c_h:
                order_hour = st.slider("Hora de creación", min_value=0, max_value=23, value=14)
            order_dayofweek = st.selectbox(
                "Día de la semana",
                options=[0, 1, 2, 3, 4, 5, 6],
                format_func=lambda d: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d],
                index=2,
            )

        with col_com:
            st.markdown("#### 2. Producto y Finanzas")
            department_name = st.selectbox("Departamento", options=catalogs["departments"])
            cats_for_dept = catalogs["dept_categories"].get(department_name, ["Cleats"])
            category_name = st.selectbox("Categoría de producto", options=cats_for_dept)
            cat_def = catalogs["cat_defaults"].get(
                category_name,
                {"unit_price": 120.0, "log_prod_views": 3000.0, "log_prod_unique_ips": 250.0, "log_cat_views": 12000.0},
            )
            customer_segment = st.selectbox("Segmento de cliente", options=catalogs["customer_segments"])
            payment_type = st.selectbox("Medio de pago", options=catalogs["payment_types"])

            c_q, c_p = st.columns(2)
            with c_q:
                quantity = st.number_input("Cantidad de unidades", min_value=1, max_value=10, value=2)
            with c_p:
                unit_price = st.number_input(
                    "Precio unitario (USD)",
                    min_value=5.0,
                    max_value=2000.0,
                    value=float(max(cat_def["unit_price"], 10.0)),
                    step=10.0,
                )
            discount_rate = st.slider("Tasa de descuento", min_value=0.0, max_value=0.30, value=0.07, step=0.01)
            profit_margin = st.slider("Margen estimado", min_value=-0.30, max_value=0.50, value=0.18, step=0.02)
            order_items_count = st.slider("Ítems totales en la orden", min_value=1, max_value=5, value=2)

        with col_web:
            st.markdown("#### 3. Señales de Access Logs")
            st.caption("Variables agregadas desde `tokenized_access_logs.csv`.")
            log_prod_views = st.number_input(
                "Vistas web acumuladas del producto",
                min_value=0,
                max_value=100000,
                value=int(cat_def["log_prod_views"]),
                step=250,
            )
            log_prod_unique_ips = st.number_input(
                "IPs únicas consultando el producto",
                min_value=0,
                max_value=10000,
                value=int(cat_def["log_prod_unique_ips"]),
                step=25,
            )
            log_prod_avg_hour = st.slider(
                "Hora promedio de visitas web",
                min_value=0.0,
                max_value=23.0,
                value=float(catalogs["median_avg_hour"]),
                step=0.5,
            )
            log_prod_night_ratio = st.slider(
                "Proporción de tráfico nocturno",
                min_value=0.0,
                max_value=1.0,
                value=float(catalogs["median_night_ratio"]),
                step=0.05,
            )
            st.info(
                f"Coordenadas estimadas del destino:\n"
                f"Lat: `{coords['Latitude']}` | Lon: `{coords['Longitude']}`"
            )

        payload = {
            "days_scheduled": days_scheduled,
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_rate": discount_rate,
            "profit_margin": profit_margin,
            "order_items_count": order_items_count,
            "order_month": order_month,
            "order_dayofweek": order_dayofweek,
            "order_day": 15,
            "order_hour": order_hour,
            "latitude": coords["Latitude"],
            "longitude": coords["Longitude"],
            "log_prod_views": log_prod_views,
            "log_prod_unique_ips": log_prod_unique_ips,
            "log_prod_avg_hour": log_prod_avg_hour,
            "log_prod_night_ratio": log_prod_night_ratio,
            "log_prod_url_depth": catalogs["median_url_depth"],
            "log_dept_views": catalogs["dept_views_map"].get(department_name, 50000.0),
            "log_cat_views": cat_def["log_cat_views"],
            "shipping_mode": shipping_mode,
            "payment_type": payment_type,
            "customer_segment": customer_segment,
            "market": market,
            "order_region": order_region,
            "department_name": department_name,
            "category_name": category_name,
        }

        order_df = build_single_order_features(payload)
        probs = predict_all_models(order_df, preprocessor, lr_model, xgb_model, mlp_model)
        avg_prob = float(np.mean(list(probs.values())))

        st.divider()
        st.markdown("### Predicción Simultánea de los 3 Modelos")

        cols_res = st.columns(3)
        for col, (m_name, prob) in zip(cols_res, probs.items()):
            with col:
                st.markdown(f"**{m_name}**")
                st.markdown(risk_badge_html(prob, threshold), unsafe_allow_html=True)
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=round(prob * 100, 1),
                        number={"suffix": "%", "font": {"size": 30}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": MODEL_COLORS[m_name]},
                            "steps": [
                                {"range": [0, threshold * 100], "color": "rgba(34,197,94,0.18)"},
                                {"range": [threshold * 100, 75], "color": "rgba(245,158,11,0.22)"},
                                {"range": [75, 100], "color": "rgba(239,68,68,0.25)"},
                            ],
                            "threshold": {
                                "line": {"color": "#ef4444", "width": 3},
                                "thickness": 0.75,
                                "value": threshold * 100,
                            },
                        },
                    )
                )
                fig_g.update_layout(height=210, margin=dict(l=15, r=15, t=20, b=10))
                st.plotly_chart(fig_g, use_container_width=True)

        c_rec, c_whatif = st.columns([1.1, 1.4])
        with c_rec:
            st.markdown("#### Consenso Operativo y Acción Sugerida")
            votes = sum(1 for p in probs.values() if p >= threshold)
            st.metric(
                "Probabilidad Promedio del Ensamble",
                f"{avg_prob:.1%}",
                delta=f"{votes}/3 modelos en alerta (umbral {threshold:.0%})",
                delta_color="inverse" if votes >= 2 else "normal",
            )
            if avg_prob >= max(threshold + 0.15, 0.70):
                st.error(
                    "**Acción recomendada:** Priorizar alistamiento inmediato en bodega, "
                    "notificar proactivamente al cliente o recalibrar el SLA prometido para este modo de envío."
                )
            elif avg_prob >= threshold:
                st.warning(
                    "**Acción recomendada:** Activar monitoreo preventivo de transporte y "
                    "verificar disponibilidad de inventario antes del cierre de corte horario."
                )
            else:
                st.success(
                    "**Acción recomendada:** Despacho dentro de flujo estándar; bajo riesgo de incumplimiento de SLA."
                )

        with c_whatif:
            st.markdown("#### Análisis What-If: Impacto del Modo de Envío")
            whatif_rows = []
            for mode_opt in catalogs["shipping_modes"]:
                p_alt = dict(payload)
                p_alt["shipping_mode"] = mode_opt
                p_alt["days_scheduled"] = int(catalogs["shipping_to_days"].get(mode_opt, 4))
                alt_probs = predict_all_models(
                    build_single_order_features(p_alt), preprocessor, lr_model, xgb_model, mlp_model
                )
                for m_name, val in alt_probs.items():
                    whatif_rows.append(
                        {"Modo de Envío": mode_opt, "Modelo": m_name, "Probabilidad de Retraso": val}
                    )
            fig_wi = px.bar(
                pd.DataFrame(whatif_rows),
                x="Modo de Envío",
                y="Probabilidad de Retraso",
                color="Modelo",
                barmode="group",
                color_discrete_map=MODEL_COLORS,
                text_auto=".0%",
            )
            fig_wi.add_hline(y=threshold, line_dash="dash", line_color="#ef4444", annotation_text="Umbral")
            fig_wi.update_layout(height=270, yaxis_tickformat=".0%", yaxis_range=[0, 1.05], margin=dict(t=15, b=10))
            st.plotly_chart(fig_wi, use_container_width=True)

    # =========================================================================
    # TAB 2: PREDICCIÓN MASIVA POR CARGA DE CSV / EXCEL
    # =========================================================================
    with tab_batch:
        st.subheader("Predicción Masiva de Lotes de Órdenes (CSV o Excel)")
        st.caption(
            "Carga un archivo `.csv` o `.xlsx` con múltiples órdenes ERP + Logs para evaluarlas simultáneamente "
            "con Regresión Logística, XGBoost y la Red Neuronal MLP en PyTorch."
        )

        sample_file = MODELS_DIR / "sample_batch_orders.csv"
        c_up, c_tpl = st.columns([2, 1])
        with c_tpl:
            if sample_file.exists():
                sample_bytes = sample_file.read_bytes()
                st.download_button(
                    label="📥 Descargar plantilla CSV (30 órdenes reales)",
                    data=sample_bytes,
                    file_name="plantilla_ordenes_dataco.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            use_demo = st.checkbox("Probar directamente con el lote de ejemplo (30 órdenes)", value=True)

        with c_up:
            uploaded = st.file_uploader(
                "Sube tu archivo de órdenes (.csv o .xlsx)",
                type=["csv", "xlsx"],
            )

        batch_input: pd.DataFrame | None = None
        if uploaded is not None:
            try:
                if uploaded.name.lower().endswith(".xlsx"):
                    batch_input = pd.read_excel(uploaded)
                else:
                    batch_input = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Error leyendo el archivo cargado: {exc}")
        elif use_demo and sample_file.exists():
            batch_input = pd.read_csv(sample_file)

        if batch_input is not None:
            missing_cols = [c for c in REQUIRED_BATCH_COLS if c not in batch_input.columns]
            if missing_cols:
                st.warning(
                    f"Al archivo le faltan {len(missing_cols)} columnas esperadas "
                    f"(ej. `{', '.join(missing_cols[:5])}`). Descarga la plantilla para ver el formato exacto."
                )
            else:
                scored = predict_batch_models(batch_input, preprocessor, lr_model, xgb_model, mlp_model, threshold)
                n_total = len(scored)
                n_high = int((scored["Alerta_Retraso"] != "A Tiempo").sum())
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Órdenes evaluadas", f"{n_total:,}")
                b2.metric("Alertas de retraso (XGBoost)", f"{n_high:,}", f"{n_high / max(n_total, 1):.1%} del lote")
                b3.metric("Riesgo medio XGBoost", f"{scored['Prob_XGBoost'].mean():.1%}")
                b4.metric("Riesgo medio PyTorch MLP", f"{scored['Prob_PyTorch_MLP'].mean():.1%}")

                c_b1, c_b2 = st.columns([1.15, 1.35])
                with c_b1:
                    fig_hist = px.histogram(
                        scored,
                        x="Prob_XGBoost",
                        color="Alerta_Retraso",
                        nbins=15,
                        color_discrete_map={"ALTO RIESGO (Retraso)": "#ef4444", "A Tiempo": "#10b981"},
                        title="Distribución de Riesgo en el Lote Cargado",
                    )
                    fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#f59e0b")
                    fig_hist.update_layout(height=320, xaxis_title="Probabilidad XGBoost", yaxis_title="Órdenes")
                    st.plotly_chart(fig_hist, use_container_width=True)

                with c_b2:
                    by_mode_b = (
                        scored.groupby("Shipping Mode", as_index=False)[
                            ["Prob_Regresion_Logistica", "Prob_XGBoost", "Prob_PyTorch_MLP"]
                        ]
                        .mean()
                        .melt(id_vars="Shipping Mode", var_name="Modelo", value_name="Riesgo Promedio")
                    )
                    fig_bm = px.bar(
                        by_mode_b,
                        x="Shipping Mode",
                        y="Riesgo Promedio",
                        color="Modelo",
                        barmode="group",
                        text_auto=".0%",
                        title="Riesgo Promedio del Lote por Modo de Envío",
                    )
                    fig_bm.update_layout(height=320, yaxis_tickformat=".0%", yaxis_range=[0, 1.05])
                    st.plotly_chart(fig_bm, use_container_width=True)

                cols_show = [
                    "Shipping Mode",
                    "Market",
                    "Order Region",
                    "Category Name",
                    "Sales",
                    "order_hour",
                    "Prob_Regresion_Logistica",
                    "Prob_XGBoost",
                    "Prob_PyTorch_MLP",
                    "Prob_Consenso",
                    "Alerta_Retraso",
                ]
                st.dataframe(scored[cols_show], use_container_width=True, hide_index=True)

                st.download_button(
                    label="💾 Descargar predicciones completas en CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="predicciones_dataco_3modelos.csv",
                    mime="text/csv",
                )

    # =========================================================================
    # TAB 3: COMPARATIVA DE LOS 3 MODELOS
    # =========================================================================
    with tab_comp:
        st.subheader("Evaluación Cuantitativa Rigurosa en Conjunto de Prueba (Test)")
        splits = summary["dataset_splits"]
        st.caption(
            f"Partición estratificada sin fuga de datos: Train={splits['train_rows']:,} | "
            f"Validation={splits['val_rows']:,} | Test={splits['test_rows']:,} | "
            f"Variables codificadas={splits['n_encoded_features']}"
        )

        rows_tbl = []
        for m_name, m_data in models_metrics.items():
            rows_tbl.append(
                {
                    "Modelo": m_name,
                    "Familia": m_data["family"],
                    "Accuracy": m_data["accuracy"],
                    "Precision": m_data["precision"],
                    "Recall (Sens.)": m_data["recall"],
                    "Especificidad": m_data.get("specificity", 0.0),
                    "F1-Score": m_data["f1_score"],
                    "ROC-AUC": m_data["roc_auc"],
                    "PR-AUC": m_data["pr_auc"],
                    "Train Acc": m_data.get("train_accuracy", m_data["accuracy"]),
                    "Brecha Overfit": round(m_data.get("train_accuracy", m_data["accuracy"]) - m_data["accuracy"], 4),
                    "Tiempo (s)": m_data["train_seconds"],
                }
            )
        metrics_df = pd.DataFrame(rows_tbl)
        st.dataframe(
            metrics_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall (Sens.)", "Especificidad", "F1-Score", "ROC-AUC", "PR-AUC"],
                color="#0f766e",
            ).format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall (Sens.)": "{:.4f}",
                    "Especificidad": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                    "Train Acc": "{:.4f}",
                    "Brecha Overfit": "{:+.4f}",
                    "Tiempo (s)": "{:.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        c_m1, c_m2 = st.columns([1.4, 1.0])
        with c_m1:
            melted = metrics_df.melt(
                id_vars=["Modelo"],
                value_vars=["Accuracy", "Precision", "Recall (Sens.)", "Especificidad", "F1-Score", "ROC-AUC", "PR-AUC"],
                var_name="Métrica",
                value_name="Valor",
            )
            fig_bar = px.bar(
                melted,
                x="Métrica",
                y="Valor",
                color="Modelo",
                barmode="group",
                color_discrete_map=MODEL_COLORS,
                text_auto=".3f",
                title="Comparativa Global de Desempeño Predictivo (Test Set)",
            )
            fig_bar.update_layout(yaxis_range=[0.4, 1.03], height=370)
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_m2:
            ov_rows = []
            for m_name, m_data in models_metrics.items():
                ov_rows.append({"Modelo": m_name, "Conjunto": "Train", "Accuracy": m_data.get("train_accuracy", m_data["accuracy"])})
                ov_rows.append({"Modelo": m_name, "Conjunto": "Test", "Accuracy": m_data["accuracy"]})
            fig_ov = px.bar(
                pd.DataFrame(ov_rows),
                x="Modelo",
                y="Accuracy",
                color="Conjunto",
                barmode="group",
                color_discrete_map={"Train": "#64748b", "Test": "#0f766e"},
                text_auto=".3f",
                title="Control de Overfitting: Train vs. Test",
            )
            fig_ov.update_layout(yaxis_range=[0.5, 0.90], height=370)
            st.plotly_chart(fig_ov, use_container_width=True)

        c_roc, c_pr = st.columns(2)
        with c_roc:
            fig_roc = go.Figure()
            for m_name, m_data in models_metrics.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=m_data["roc_curve"]["fpr"],
                        y=m_data["roc_curve"]["tpr"],
                        mode="lines",
                        name=f"{m_name} (AUC={m_data['roc_auc']:.4f})",
                        line=dict(width=3, color=MODEL_COLORS[m_name]),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar (0.50)", line=dict(dash="dash", color="#94a3b8"))
            )
            fig_roc.update_layout(
                title="Curvas ROC Comparativas",
                xaxis_title="Tasa de Falsos Positivos (FPR)",
                yaxis_title="Tasa de Verdaderos Positivos (TPR)",
                height=370,
                legend=dict(y=0.05, x=0.35),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with c_pr:
            fig_pr = go.Figure()
            for m_name, m_data in models_metrics.items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=m_data["pr_curve"]["recall"],
                        y=m_data["pr_curve"]["precision"],
                        mode="lines",
                        name=f"{m_name} (AP={m_data['pr_auc']:.4f})",
                        line=dict(width=3, color=MODEL_COLORS[m_name]),
                    )
                )
            fig_pr.update_layout(
                title="Curvas Precision-Recall",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=370,
                legend=dict(y=0.05, x=0.05),
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        st.markdown("#### Matrices de Confusión en Test Set (VN, FP, FN, VP)")
        cm_cols = st.columns(3)
        for col, (m_name, m_data) in zip(cm_cols, models_metrics.items()):
            with col:
                cm = np.array(m_data["confusion_matrix"])
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Pred: A tiempo", "Pred: Retraso"],
                    y=["Real: A tiempo", "Real: Retraso"],
                    color_continuous_scale="Teal",
                    title=m_name,
                )
                fig_cm.update_layout(height=300, coloraxis_showscale=False, margin=dict(t=40, b=10))
                st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("#### Evolución del Entrenamiento — Red Neuronal MLP (PyTorch)")
        hist = summary["mlp_history"]
        epochs_x = list(range(1, len(hist["train_loss"]) + 1))
        c_loss, c_acc = st.columns(2)
        with c_loss:
            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(x=epochs_x, y=hist["train_loss"], mode="lines+markers", name="Train Loss"))
            fig_l.add_trace(go.Scatter(x=epochs_x, y=hist["val_loss"], mode="lines+markers", name="Val Loss"))
            fig_l.update_layout(title="Pérdida (BCEWithLogitsLoss) por Época", xaxis_title="Época", yaxis_title="Loss", height=300)
            st.plotly_chart(fig_l, use_container_width=True)
        with c_acc:
            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(x=epochs_x, y=hist["train_acc"], mode="lines+markers", name="Train Accuracy"))
            fig_a.add_trace(go.Scatter(x=epochs_x, y=hist["val_acc"], mode="lines+markers", name="Val Accuracy"))
            fig_a.update_layout(title="Exactitud (Accuracy) por Época", xaxis_title="Época", yaxis_title="Accuracy", height=300)
            st.plotly_chart(fig_a, use_container_width=True)

    # =========================================================================
    # TAB 4: EXPLICABILIDAD Y FACTORES DE RIESGO
    # =========================================================================
    with tab_exp:
        st.subheader("Interpretabilidad del Modelo y Palancas de Negocio")
        c_xgb, c_lr = st.columns(2)
        with c_xgb:
            xgb_df = pd.DataFrame(summary["feature_importance"]["xgboost_top15"]).sort_values("importance")
            fig_xi = px.bar(
                xgb_df,
                x="importance",
                y="feature",
                orientation="h",
                color_discrete_sequence=["#f59e0b"],
                title="Top 15 Variables más Importantes (XGBoost)",
            )
            fig_xi.update_layout(height=470, yaxis_title="", xaxis_title="Importancia relativa")
            st.plotly_chart(fig_xi, use_container_width=True)

        with c_lr:
            lr_df = pd.DataFrame(summary["feature_importance"]["logistic_top15"])
            lr_df["Dirección"] = np.where(lr_df["coef"] >= 0, "Aumenta riesgo", "Reduce riesgo")
            lr_df = lr_df.sort_values("coef")
            fig_li = px.bar(
                lr_df,
                x="coef",
                y="feature",
                color="Dirección",
                orientation="h",
                color_discrete_map={"Aumenta riesgo": "#ef4444", "Reduce riesgo": "#0d9488"},
                title="Top 15 Coeficientes Estandarizados (Regresión Logística)",
            )
            fig_li.update_layout(height=470, yaxis_title="", xaxis_title="Coeficiente Log-Odds")
            st.plotly_chart(fig_li, use_container_width=True)

        st.info(
            "**Hallazgo clave de negocio:** El principal determinante del riesgo de incumplimiento es la brecha "
            "entre la promesa comercial del modo de envío (`First Class` con 1 día programado presenta >95% de retrasos "
            "y `Second Class` con 2 días supera el 76%) y la hora de corte operativa en envíos `Same Day`. "
            "XGBoost y PyTorch MLP capturan estas interacciones no lineales mientras mantienen Especificidad >90%."
        )

    # =========================================================================
    # TAB 5: PANEL ANALÍTICO ERP & LOGS (EDA + CORRELACIÓN)
    # =========================================================================
    with tab_eda:
        st.subheader("Exploración Integrada: Órdenes ERP + Logs de Navegación Web")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Órdenes ERP analizadas", f"{raw_stats['final_rows']:,}", help="Excluye 7,754 órdenes canceladas/fraude")
        k2.metric("Registros Web Logs", f"{raw_stats['logs_raw_rows']:,}")
        k3.metric("Tasa global de retraso", f"{raw_stats['positive_rate']:.1%}")
        k4.metric("Cruce Logs-Producto", f"{raw_stats['product_log_match_rate']:.1%}")

        c_e1, c_e2 = st.columns(2)
        with c_e1:
            df_mode = pd.DataFrame(summary["eda"]["by_shipping_mode"])
            fig_m = px.bar(
                df_mode,
                x="Shipping Mode",
                y="late_rate",
                color="late_rate",
                text_auto=".1%",
                color_continuous_scale="YlOrRd",
                title="Tasa de Retraso por Modo de Envío",
            )
            fig_m.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.05], height=350, coloraxis_showscale=False)
            st.plotly_chart(fig_m, use_container_width=True)

        with c_e2:
            df_mkt = pd.DataFrame(summary["eda"]["by_market"])
            fig_mk = px.bar(
                df_mkt,
                x="Market",
                y="orders",
                color="late_rate",
                text_auto=True,
                color_continuous_scale="Tealgrn",
                title="Volumen de Órdenes y Tasa de Retraso por Mercado",
            )
            fig_mk.update_layout(height=350)
            st.plotly_chart(fig_mk, use_container_width=True)

        c_e3, c_e4 = st.columns(2)
        with c_e3:
            df_reg = pd.DataFrame(summary["eda"]["by_region_top12"]).sort_values("late_rate")
            fig_rg = px.bar(
                df_reg,
                x="late_rate",
                y="Order Region",
                orientation="h",
                text_auto=".1%",
                color="late_rate",
                color_continuous_scale="Sunsetdark",
                title="Top 12 Regiones con Mayor Tasa de Retraso",
            )
            fig_rg.update_layout(xaxis_tickformat=".0%", height=380, coloraxis_showscale=False)
            st.plotly_chart(fig_rg, use_container_width=True)

        with c_e4:
            df_dept = pd.DataFrame(summary["eda"]["by_department"])
            fig_dp = px.scatter(
                df_dept,
                x="avg_web_views",
                y="late_rate",
                size="orders",
                color="Department Name",
                hover_name="Department Name",
                title="Cruce Multi-Fuente: Tráfico Web Promedio vs Tasa de Retraso por Departamento",
            )
            fig_dp.update_layout(
                xaxis_title="Vistas web promedio por producto (Access Logs)",
                yaxis_title="Tasa de retraso ERP",
                yaxis_tickformat=".0%",
                height=380,
            )
            st.plotly_chart(fig_dp, use_container_width=True)

        if "corr_labels" in summary["eda"]:
            st.markdown("#### Matriz de Correlación de Variables Numéricas Clave")
            fig_corr = px.imshow(
                summary["eda"]["corr_values"],
                x=summary["eda"]["corr_labels"],
                y=summary["eda"]["corr_labels"],
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
            )
            fig_corr.update_layout(height=420)
            st.plotly_chart(fig_corr, use_container_width=True)


if __name__ == "__main__":
    main()
