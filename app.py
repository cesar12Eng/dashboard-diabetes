# -*- coding: utf-8 -*-
"""
Dashboard - Proyecto Final: Análisis de Datos y Toma de Decisiones en Computación
Dataset: Diabetes 130-US Hospitals (UCI ML Repository, ID 296)
Mapa: distritos de Panamá (geoBoundaries ADM2) + Censo 2023 (INEC, Cuadro 4)
Autor: Cesar De La Rosa - UTP FISC
"""
import json
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State

# ------------------------------------------------------------------ datos
df = pd.read_csv('data/datos_dashboard.csv', keep_default_na=False, na_values=[])

modelo = joblib.load('data/modelo_regresion_mejor.joblib')
info_modelo = json.load(open('data/columnas_modelo.json'))
COLS_MODELO = info_modelo['columnas']
NOMBRE_MODELO = info_modelo['modelo']

# Mapa: GeoPandas (requisito del proyecto) para leer y unir los datos
gdf = gpd.GeoDataFrame.from_features(
    json.load(open('data/distritos_panama.geojson'))['features'], crs='EPSG:4326')
geojson_distritos = json.loads(gdf.to_json())

EDADES = ['[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)',
          '[50-60)', '[60-70)', '[70-80)', '[80-90)', '[90-100)']
EDAD_ORDINAL = {e: i * 10 + 5 for i, e in enumerate(EDADES)}
NUM_COLS = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
            'num_medications', 'number_outpatient', 'number_emergency',
            'number_inpatient', 'number_diagnoses']
VARS_CRUCE = {'age': 'Grupo de edad', 'race': 'Raza', 'gender': 'Género',
              'admission_type_id': 'Tipo de admisión', 'insulin': 'Insulina',
              'A1Cresult': 'Resultado HbA1c'}

# ------------------------------------------------------------------ app
app = Dash(__name__, title='Dashboard Diabetes 130 - UTP')
server = app.server  # para gunicorn

def seccion(titulo, hijos):
    return html.Div([html.H2(titulo)] + hijos,
                    style={'background': 'white', 'padding': '18px',
                           'borderRadius': '10px', 'marginBottom': '20px',
                           'boxShadow': '0 1px 4px rgba(0,0,0,0.12)'})

app.layout = html.Div(style={'fontFamily': 'Segoe UI, sans-serif',
                             'background': '#eef2f5', 'padding': '20px'}, children=[
    html.H1('Readmisión hospitalaria en pacientes diabéticos',
            style={'marginBottom': '2px'}),
    html.P('Dataset: Diabetes 130-US Hospitals (UCI #296) · 101,766 encuentros · '
           'Proyecto Final — Análisis de Datos y Toma de Decisiones en Computación, UTP-FISC.'),

    # ---------------- Sección 1: análisis exploratorio (4 gráficas + 2 controles)
    seccion('Análisis del dataset', [
        html.Div([
            html.Div([
                html.Label('Variable a cruzar con la readmisión:'),
                dcc.Dropdown(id='var-cruce',
                             options=[{'label': v, 'value': k} for k, v in VARS_CRUCE.items()],
                             value='age', clearable=False),
            ], style={'width': '40%', 'display': 'inline-block', 'marginRight': '30px'}),
            html.Div([
                html.Label('Filtrar por género:'),
                dcc.RadioItems(id='filtro-genero',
                               options=[{'label': 'Todos', 'value': 'Todos'},
                                        {'label': 'Femenino', 'value': 'Female'},
                                        {'label': 'Masculino', 'value': 'Male'}],
                               value='Todos', inline=True),
            ], style={'display': 'inline-block', 'verticalAlign': 'top'}),
        ]),
        html.Div([
            dcc.Graph(id='g-barras', style={'width': '49%', 'display': 'inline-block'}),
            dcc.Graph(id='g-hist', style={'width': '49%', 'display': 'inline-block'}),
        ]),
        html.Div([
            dcc.Graph(id='g-box', style={'width': '49%', 'display': 'inline-block'}),
            dcc.Graph(id='g-corr', style={'width': '49%', 'display': 'inline-block'}),
        ]),
    ]),

    # ---------------- Sección 2: predictor
    seccion(f'Predicción de días de estancia hospitalaria — modelo {NOMBRE_MODELO} '
            f'(R² prueba = 0.326)', [
        html.P('Ingrese la instancia a predecir. El modelo estima los días de '
               'hospitalización a partir del perfil clínico del ingreso.'),
        html.Div([
            html.Div([html.Label('Grupo de edad'),
                      dcc.Dropdown(id='p-edad', options=EDADES, value='[60-70)',
                                   clearable=False)],
                     style={'width': '18%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('Género'),
                      dcc.Dropdown(id='p-genero', options=['Female', 'Male'],
                                   value='Female', clearable=False)],
                     style={'width': '15%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('Raza'),
                      dcc.Dropdown(id='p-raza',
                                   options=sorted(df.race.unique()),
                                   value='Caucasian', clearable=False)],
                     style={'width': '18%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('Tipo de admisión'),
                      dcc.Dropdown(id='p-admision',
                                   options=[{'label': 'Emergencia', 'value': 1},
                                            {'label': 'Urgente', 'value': 2},
                                            {'label': 'Electiva', 'value': 3}],
                                   value=1, clearable=False)],
                     style={'width': '18%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('¿Usa insulina?'),
                      dcc.Dropdown(id='p-insulina',
                                   options=['No', 'Steady', 'Up', 'Down'],
                                   value='No', clearable=False)],
                     style={'width': '15%', 'display': 'inline-block', 'margin': '6px'}),
        ]),
        html.Div([
            html.Div([html.Label('N° de análisis de laboratorio'),
                      dcc.Slider(0, 120, 10, value=44, id='p-lab',
                                 tooltip={'always_visible': True})],
                     style={'width': '30%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('N° de medicamentos'),
                      dcc.Slider(1, 60, 5, value=16, id='p-meds',
                                 tooltip={'always_visible': True})],
                     style={'width': '30%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('Hospitalizaciones previas (último año)'),
                      dcc.Slider(0, 10, 1, value=0, id='p-prev',
                                 tooltip={'always_visible': True})],
                     style={'width': '30%', 'display': 'inline-block', 'margin': '6px'}),
        ]),
        html.Div([
            html.Div([html.Label('N° de diagnósticos'),
                      dcc.Slider(1, 16, 1, value=8, id='p-diag',
                                 tooltip={'always_visible': True})],
                     style={'width': '30%', 'display': 'inline-block', 'margin': '6px'}),
            html.Div([html.Label('N° de procedimientos'),
                      dcc.Slider(0, 6, 1, value=1, id='p-proc',
                                 tooltip={'always_visible': True})],
                     style={'width': '30%', 'display': 'inline-block', 'margin': '6px'}),
            html.Button('Predecir estancia', id='btn-predecir', n_clicks=0,
                        style={'margin': '25px', 'padding': '10px 24px',
                               'background': '#2c5f7c', 'color': 'white',
                               'border': 'none', 'borderRadius': '6px',
                               'fontSize': '16px', 'cursor': 'pointer'}),
        ]),
        html.Div(id='salida-prediccion',
                 style={'fontSize': '22px', 'fontWeight': 'bold', 'color': '#2c5f7c',
                        'padding': '10px'}),
    ]),

    # ---------------- Sección 3: mapa interactivo de Panamá
    seccion('Mapa interactivo — distritos de Panamá (Censo 2023, INEC)', [
        html.P('Variable sociodemográfica del XII Censo Nacional de Población 2023 '
               '(INEC, Cuadro 4) sobre los límites de distrito de geoBoundaries. '
               'Los distritos creados después de 2012 se agregan a su distrito de origen.'),
        dcc.RadioItems(id='var-mapa',
                       options=[{'label': 'Densidad de población (hab/km²)',
                                 'value': 'densidad_2023'},
                                {'label': 'Población total 2023',
                                 'value': 'poblacion_2023'}],
                       value='densidad_2023', inline=True),
        html.Div([
            dcc.Graph(id='g-mapa', style={'width': '58%', 'display': 'inline-block'}),
            dcc.Graph(id='g-mapa-resumen', style={'width': '41%', 'display': 'inline-block'}),
        ]),
    ]),

    html.P('Fuentes: UCI ML Repository (CC BY 4.0) · geoBoundaries (CC BY 4.0) · '
           'INEC Panamá, Censos 2023. Modelo entrenado en el notebook del proyecto.',
           style={'color': '#666', 'fontSize': '12px'}),
])

# ------------------------------------------------------------------ callbacks
def _filtrar(genero):
    return df if genero == 'Todos' else df[df.gender == genero]

@app.callback(
    Output('g-barras', 'figure'), Output('g-hist', 'figure'),
    Output('g-box', 'figure'), Output('g-corr', 'figure'),
    Input('var-cruce', 'value'), Input('filtro-genero', 'value'))
def actualizar_graficas(var, genero):
    d = _filtrar(genero)

    cruz = d.groupby([var, 'readmitted']).size().reset_index(name='casos')
    f1 = px.bar(cruz, x=var, y='casos', color='readmitted', barmode='group',
                title=f'Readmisión según {VARS_CRUCE[var].lower()}',
                labels={'casos': 'Encuentros', 'readmitted': 'Readmisión'})

    f2 = px.histogram(d, x='time_in_hospital', color='readmitted', barmode='overlay',
                      nbins=14, title='Distribución de días de hospitalización',
                      labels={'time_in_hospital': 'Días de hospitalización'})

    f3 = px.box(d, x='readmitted', y='num_medications',
                title='Medicamentos administrados según readmisión',
                labels={'num_medications': 'N° de medicamentos',
                        'readmitted': 'Readmisión'})

    corr = d[NUM_COLS].corr().round(2)
    f4 = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r',
                   zmin=-1, zmax=1, title='Correlación de Pearson (numéricas)')
    for f in (f1, f2, f3, f4):
        f.update_layout(margin=dict(l=40, r=20, t=50, b=40), height=380)
    return f1, f2, f3, f4

@app.callback(
    Output('salida-prediccion', 'children'),
    Input('btn-predecir', 'n_clicks'),
    State('p-edad', 'value'), State('p-genero', 'value'), State('p-raza', 'value'),
    State('p-admision', 'value'), State('p-insulina', 'value'), State('p-lab', 'value'),
    State('p-meds', 'value'), State('p-prev', 'value'), State('p-diag', 'value'),
    State('p-proc', 'value'))
def predecir(n, edad, genero, raza, admision, insulina, labs, meds, prev, diag, proc):
    if not n:
        return ''
    x = pd.DataFrame([np.zeros(len(COLS_MODELO))], columns=COLS_MODELO)
    x['edad_ordinal'] = EDAD_ORDINAL[edad]
    x['num_lab_procedures'] = labs
    x['num_procedures'] = proc
    x['num_medications'] = meds
    x['number_inpatient'] = prev
    x['number_diagnoses'] = diag
    for col in (f'race_{raza}', f'gender_{genero}', f'admission_type_id_{admision}',
                f'insulin_{insulina}', 'diabetesMed_Yes'):
        if col in x.columns:
            x[col] = 1
    dias = float(modelo.predict(x)[0])
    return (f'Estancia estimada: {dias:.1f} días '
            f'({NOMBRE_MODELO}, entrenado con 25,000 registros)')

@app.callback(
    Output('g-mapa', 'figure'), Output('g-mapa-resumen', 'figure'),
    Input('var-mapa', 'value'))
def actualizar_mapa(var):
    etiqueta = ('Densidad (hab/km²)' if var == 'densidad_2023' else 'Población 2023')
    fm = px.choropleth(
        gdf, geojson=geojson_distritos, locations=gdf.index,
        color=np.log10(gdf[var] + 1), hover_name='distrito',
        hover_data={'provincia': True, 'poblacion_2023': ':,',
                    'densidad_2023': ':.1f', 'superficie_km2': ':.1f'},
        color_continuous_scale='YlGnBu',
        title=f'{etiqueta} por distrito')
    fm.update_geos(fitbounds='locations', visible=False)
    fm.update_layout(margin=dict(l=0, r=0, t=50, b=0), height=480,
                     coloraxis_colorbar=dict(title=f'log10 {etiqueta}'))

    top = gdf.nlargest(10, var).sort_values(var)
    fr = px.bar(top, x=var, y='distrito', orientation='h',
                title=f'Top 10 distritos — {etiqueta}',
                labels={var: etiqueta, 'distrito': ''},
                text=top[var].map('{:,.0f}'.format))
    fr.update_layout(margin=dict(l=10, r=20, t=50, b=40), height=480)
    return fm, fr

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8050, debug=False)
