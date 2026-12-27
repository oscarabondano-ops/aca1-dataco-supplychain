# Guion de Sustentación en Video (3 a 5 minutos) — ACA N° 1

> **Reglas confirmadas en las Clases 3 y 5 del docente Hamilton Rivera Flor:**
> - **Duración estricta:** **3 a 5 minutos máximo** (este guion está cronometrado a **4:00 min exactos**).
> - **Qué mostrar en pantalla:** Recorrer **el Póster Infográfico PDF** y hacer la **demostración en vivo de la App en Streamlit** *(NO recorrer el código línea por línea, NO crear diapositivas aparte)*.
> - **Voz real:** Grabar con tu propia voz (NO usar avatar ni voz generada por IA) para evidenciar dominio real del proyecto.
> - **Visibilidad:** Publicar en **YouTube en modo Público** y pegar el enlace dentro del Póster PDF antes de subirlo a C Digital.

---

## Minuto 0:00 – 0:45 | Presentación y Problema Empresarial (45 s)
*En pantalla: Póster Infográfico PDF abierto en pantalla completa (secciones 1 y 2).*

> "Hola, soy **Oscar Javier Abondano Palacios**, estudiante de la Especialización en Inteligencia Artificial de la CUN. En este ACA número 1 desarrollé una solución integral de Machine Learning y Deep Learning para el pilar **ERP y Cadena de Suministro**, trabajando con el ecosistema real de **DataCo Smart Supply Chain**.
>
> El problema empresarial es claro: más del **57% de las órdenes despachadas** llegan con retraso —superando el **95% en First Class** y el **76% en Second Class**—. El objetivo del proyecto fue predecir el riesgo de retraso **al momento exacto de crear la orden** para permitir decisiones preventivas antes del despacho."

---

## Minuto 0:45 – 1:40 | Datos Multi-Fuente, Limpieza y 3 Modelos (55 s)
*En pantalla: Zoom en las secciones 2, 3, 4 y 5 del Póster PDF.*

> "Como muestra el póster, integramos **dos fuentes reales**: **180,519 órdenes transaccionales ERP** y **469,977 logs de navegación web tokenizados**. Filtramos 7,754 órdenes canceladas o fraude para trabajar sobre **172,765 envíos efectivos**, conservamos intactos los archivos originales guardando aparte el dataset limpio (`dataco_clean.csv`) y, tras normalizar los textos, logramos un cruce del **93.1% por producto** y **97.4% por departamento**.
>
> Un punto clave fue **prevenir el data leakage**: eliminamos variables posteriores al despacho como días reales de envío o estado final de entrega, y ajustamos el escalado y codificación (`130` variables) únicamente sobre el conjunto de entrenamiento con partición estratificada 70 / 15 / 15.
>
> Entrenamos y comparamos **tres modelos** sobre **25,915 órdenes de prueba**:
> 1. **Regresión Logística** como línea base interpretable (`Accuracy 70.1%`, `ROC-AUC 0.7500`, `Especificidad 91.0%`).
> 2. **Red Neuronal Profunda MLP en PyTorch** (`130→128→64→32→1` con BatchNorm, Dropout y Early Stopping), que subió a `ROC-AUC 0.8078` y obtuvo la mayor **Precisión (90.55%)** y **Especificidad (91.8%)**.
> 3. **XGBoost**, el modelo líder con `Accuracy 74.9%`, `F1-Score 0.7426`, `ROC-AUC 0.8689` y `PR-AUC 0.9104`, demostrando buena generalización en la comparativa *Train vs. Test*."

---

## Minuto 1:40 – 3:40 | Demostración en Vivo de la App en Streamlit (2:00 min)
*En pantalla: Cambiar a la pestaña del navegador con la App desplegada en Streamlit Community Cloud.*

> "Ahora pasamos al aplicativo interactivo desplegado en **Streamlit**, conectado en tiempo real a los tres modelos entrenados:
>
> 1. **Simulador Individual (Pestaña 1):** Aquí un analista logístico configura una nueva orden —modo de envío, mercado, región, categoría, precio, hora y demanda web— y ve al instante la probabilidad de retraso en los **tres modelos simultáneamente** junto con la recomendación operativa.
>    - *(Cambiar en vivo el modo de envío a `Same Day` con hora `14:00`)*: Fíjense en este hallazgo clave: en envíos *Same Day* después del mediodía, **XGBoost (99.6%)** y **PyTorch MLP (99.9%)** capturan la hora de corte real de bodega, mientras la Regresión Logística subestima el riesgo (29.4%). Además, el gráfico **What-If** compara los cuatro modos de envío al tiempo y el **slider de umbral** en la barra lateral permite priorizar mayor Sensibilidad (Recall) según la capacidad operativa.
> 2. **Predicción Masiva CSV/Excel (Pestaña 2):** También incluimos carga por lotes: podemos probar con una plantilla de 30 órdenes reales o subir cualquier archivo `.csv` o `.xlsx`, obtener alertas instantáneas para todo el lote y descargar los resultados en CSV.
> 3. **Comparativa, Explicabilidad y Panel ERP (Pestañas 3, 4 y 5):** El equipo directivo puede auditar todas las métricas —incluyendo Especificidad y el control de *overfitting* Train vs. Test—, curvas ROC y Precision-Recall, matrices de confusión, curvas de aprendizaje de PyTorch, importancia de variables y el mapa de correlación ERP + Logs."

---

## Minuto 3:40 – 4:05 | Conclusiones y Cierre (25 s)
*En pantalla: Volver brevemente a la vista completa del Póster PDF mostrando la banda inferior con los enlaces públicos.*

> "En conclusión, combinar datos ERP y logs web con modelos no lineales y desplegarlo en Streamlit permite pasar de una logística reactiva a una preventiva, con un potencial de reducción de costos por retrasos cercano al **26%**. En la parte inferior del póster quedan los enlaces públicos al notebook en Google Colab, al repositorio en GitHub y al aplicativo en Streamlit. Muchas gracias."
