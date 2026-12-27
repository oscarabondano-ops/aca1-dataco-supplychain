# Proyecto Integrador — ACA N° 1: DataCo Smart Supply Chain (ML Clásico + PyTorch + Streamlit)

**Corporación Unificada Nacional de Educación Superior (CUN)**  
Especialización en Inteligencia Artificial | Asignatura: ESP325 — Aprendizaje Automático  
**Docente:** Hamilton Rivera Flor | **Autor:** Oscar Javier Abondano Palacios

---

## Descripción del Proyecto
Solución integral de analítica predictiva para el pilar **ERP & Cadena de Suministro (SCM)** alineada a todas las directrices metodológicas de las sesiones del curso:
- **Integración Multi-Fuente:**
  - Órdenes ERP (`DataCoSupplyChainDataset.csv`: 180,519 órdenes crudas; 172,765 efectivamente despachadas).
  - Logs de navegación web tokenizados (`tokenized_access_logs.csv`: 469,977 registros agregados por producto, categoría y departamento — 93.1% y 97.4% de cruce tras normalización).
- **Conservación de Originales:** Nunca sobrescribe los datasets originales; exporta la versión limpia independiente en `data/dataco_clean.csv`.
- **Cero *Data Leakage* & Control de Overfitting:** Elimina columnas post-despacho, ajusta el `ColumnTransformer` (130 variables) solo sobre *Train* (70/15/15 estratificado) y audita *Train vs. Test*.
- **3 Algoritmos Comparados:**
  1. **Regresión Logística** (Clásico Lineal — *baseline* interpretable).
  2. **XGBoost** (Clásico Ensamble — *Gradient Boosting* líder tabular).
  3. **Red Neuronal Profunda MLP en PyTorch** (`130 → 128 → 64 → 32 → 1` con `BatchNorm1d`, `Dropout`, `AdamW` y *Early Stopping*).
- **Métricas Completas:** Accuracy, Precisión, Sensibilidad (Recall), **Especificidad**, F1-Score, ROC-AUC, PR-AUC y Matrices de Confusión.

---

## Estructura del Repositorio
```text
ACA APRENDIZAJE/
├── data/                                   # CSV originales intactos + dataco_clean.csv (ignorados en Git)
├── models/                                 # Modelos entrenados (1.15 MB), métricas y plantilla CSV masiva
├── notebooks/
│   └── ACA1_DataCo_SupplyChain_ML.ipynb    # Notebook autocontenido (VS Code y Google Colab)
├── poster/
│   └── poster_aca1_dataco.html             # Póster Infográfico Académico (exportar a PDF para C Digital)
├── presentacion/
│   └── guia_autor_aca1.html                # Presentación interactiva de estudio (12 diapositivas)
├── src/
│   ├── download_data.py                    # Descarga reproducible con kagglehub (sin claves quemadas)
│   ├── data_pipeline.py                    # Integración ERP + Logs, limpieza e ingeniería de características
│   ├── models_nn.py                        # Arquitectura SupplyChainMLP en PyTorch
│   ├── train_models.py                     # Entrenamiento comparativo, Especificidad y exportación
│   └── build_notebook.py                   # Generador programático del notebook .ipynb
├── app.py                                  # App Streamlit (Simulador individual + Carga Masiva CSV/Excel)
├── guion_video.md                          # Guion de sustentación (4 min: Póster + App Streamlit)
└── requirements.txt                        # Dependencias exactas (local, Colab y Streamlit Cloud)
```

---

## Ejecución y Despliegue

### 1. En VS Code (Local)
```bash
pip install -r requirements.txt
python -m src.train_models          # Descarga datos, guarda dataco_clean.csv y entrena los 3 modelos
streamlit run app.py                # Abre la app interactiva (5 pestañas) en http://localhost:8501
```

### 2. En Google Colaboratory (Colab)
1. Abre `notebooks/ACA1_DataCo_SupplyChain_ML.ipynb` en Google Colab.
2. *(Opcional)* Activa GPU T4 en **Entorno de ejecución → Cambiar tipo de entorno**.
3. Ejecuta **Ejecutar todas**: descarga automáticamente los datos sin credenciales manuales y reproduce todo el análisis.

### 3. Despliegue en Streamlit Community Cloud y Entrega en C Digital
1. Sube este repositorio a **GitHub** (los modelos en `models/` pesan ~1.15 MB; `.gitignore` protege `.env`, secretos y CSVs crudos pesados).
2. En [share.streamlit.io](https://share.streamlit.io/), despliega apuntando a `app.py`.
3. Pega tus enlaces **públicos** (Colab, GitHub, Streamlit Cloud y YouTube) en `poster/poster_aca1_dataco.html`, exporta a **PDF** (`Ctrl+P` horizontal con *Gráficos de fondo*) y sube **únicamente ese PDF** en C Digital (Sesión 4, previa inscripción en un grupo aunque trabajes individual).
