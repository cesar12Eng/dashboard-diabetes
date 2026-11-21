# Readmisión hospitalaria en pacientes diabéticos: machine learning y dashboard web

> **EN:** End-to-end data science project on 101,766 hospital encounters: data cleaning, classification and regression models with scikit-learn, and an interactive Dash dashboard deployed on Render that includes a choropleth map of Panama.

**Demo en vivo:** https://dashboard-diabetes-g9ov.onrender.com
(plan gratuito de Render: si nadie lo ha visitado en un rato, la primera carga tarda cerca de un minuto)

![Dashboard en vivo](figuras/captura_dashboard.png)

- **Notebook con todo el análisis:** [notebook/Semestral_Analisis.ipynb](notebook/Semestral_Analisis.ipynb)
- **Artículo en formato IEEE:** [informe/Articulo_IEEE_Readmision_Diabetes.pdf](informe/Articulo_IEEE_Readmision_Diabetes.pdf)

## Pregunta de investigación

¿Qué factores clínicos y demográficos permiten predecir la readmisión temprana (menos de 30 días) de pacientes diabéticos, y se puede anticipar cuántos días durará su estancia en el hospital?

## Qué hice

1. **Ingeniería de datos.** Cargué el dataset *Diabetes 130-US Hospitals* (UCI #296) y convertí a nulos los faltantes codificados como `?`. Analicé los valores faltantes con `missingno` y UpSetPlot. Eliminé 5 variables casi vacías (por ejemplo, `weight`, con 96.9 % de faltantes) e imputé `race` y `diag_1` con la moda. El resultado es un dataset íntegro de 101,766 × 43.
2. **Análisis exploratorio.** Revisé distribuciones y cruces por categoría, y calculé correlaciones de Pearson (variables numéricas) y la V de Cramér (variables categóricas).
3. **Modelos.**
   - **Clasificación** de la readmisión en menos de 30 días: Random Forest con `class_weight='balanced'` contra KNN.
   - **Regresión** de los días de estancia: Random Forest Regressor contra una red neuronal MLP.
4. **Dashboard (Dash + Plotly).** Tiene 4 gráficas de análisis con controles interactivos y un formulario que predice la estancia con el mejor modelo, guardado con `joblib`. También incluye un mapa coroplético de los 76 distritos de Panamá con datos del Censo 2023 del INEC. Está publicado en Render con `gunicorn`.

## Resultados

| Tarea | Modelo | Entrenamiento | Prueba |
|---|---|---|---|
| Clasificación (readmisión < 30 días) | Random Forest balanceado | Accuracy 0.857 | **Accuracy 0.778** |
| | KNN (k = 15) | Accuracy 0.889 | Accuracy 0.887 |
| Regresión (días de estancia) | Random Forest Regressor | R² 0.704 | R² 0.319 |
| | MLP Regressor | R² 0.375 | **R² 0.326** |

**Cómo leer estos números.**

- **Clasificación.** La clase "< 30 días" es solo cerca del 11 % de los datos. Por eso un accuracy alto puede engañar: KNN llega a 0.887 casi sin detectar readmisiones. El Random Forest balanceado baja el accuracy, pero detecta más readmisiones reales, y ese es el error más costoso en la práctica.
- **Regresión.** El Random Forest sobreajusta (pasa de 0.70 a 0.32). El MLP generaliza mejor, así que es el modelo que usa el dashboard.

![Matrices de confusión del Random Forest](figuras/rf_matrices_confusion.png)

## Tecnologías

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · missingno · UpSetPlot · Dash · Plotly · GeoPandas · joblib · gunicorn · Render

## Estructura

```
app.py              aplicación Dash (gunicorn usa app:server)
data/               datos limpios, modelo serializado (.joblib) y GeoJSON de distritos
notebook/           análisis completo, entrenamiento de modelos y dataset original
figuras/            gráficas generadas en el notebook
informe/            artículo en formato IEEE
requirements.txt    dependencias
Procfile            comando de arranque para el despliegue
```

## Ejecutar en tu computadora

```bash
pip install -r requirements.txt
python app.py          # abrir http://127.0.0.1:8050
```

## Fuentes de datos

- UCI Machine Learning Repository #296: *Diabetes 130-US Hospitals for Years 1999–2008* (CC BY 4.0). Strack et al., 2014.
- geoBoundaries: límites distritales de Panamá, ADM2 (CC BY 4.0).
- INEC Panamá: XII Censo Nacional de Población y VIII de Vivienda 2023, cuadro 4.

## Autor

**César De La Rosa.** Proyecto final individual del curso *Análisis de Datos y Toma de Decisiones en Computación*, Universidad Tecnológica de Panamá (FISC), I semestre de 2026.
