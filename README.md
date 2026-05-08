# Practica 2 - Modelado, calibracion e incertidumbre

Repositorio de modelado para la Practica 2 de deteccion de impago. El flujo parte de los artefactos ya fitteados de la Practica 1, optimiza modelos, diagnostica/calibra probabilidades, mide incertidumbre y guarda un modelo final para ser consumido por una API.

## Estructura final

```text
repo1_modelado/
|-- .venv/                         # entorno local conservado
|-- data/
|   |-- df_train_small.csv
|   `-- df_test_small.csv
|-- src/
|   |-- filtering/
|   |   |-- base_filtering.py
|   |   `-- practica1_filtering.py
|   |-- modeling/
|   |   `-- practica2_model.py
|   `-- preprocessing/
|       |-- base_preprocessing.py
|       `-- practica1_preprocessing.py
|-- artifacts/
|   `-- practica2_model.pkl        # se genera al ejecutar el notebook
|-- filter.pkl
|-- preprocessor.pkl
|-- practica2_notebook.ipynb
|-- requirements.txt
`-- README.md
```

## Proposito

Construir el flujo de Repo 1 para la practica:

- cargar los artefactos ya entrenados de preprocesamiento y filtrado;
- optimizar modelos con Optuna;
- evaluar discriminacion y calibracion;
- calibrar probabilidades si procede;
- medir incertidumbre mediante intervalos de probabilidad;
- guardar un artefacto final para la API del Repo 2.

## Archivos principales

- `practica2_notebook.ipynb`: notebook principal de la practica.
- `preprocessor.pkl`: preprocesador ya fitteado sobre train. Se carga con `joblib.load(...)` y se usa con `transform`.
- `filter.pkl`: filtro de variables ya fitteado sobre train. Se carga con `joblib.load(...)` y se usa con `transform`.
- `data/df_train_small.csv` y `data/df_test_small.csv`: datasets usados por el notebook.
- `src/preprocessing` y `src/filtering`: clases necesarias para deserializar y ejecutar los `.pkl`.
- `src/modeling/practica2_model.py`: clase del artefacto final, con `predict`, `predict_proba`, `predict_interval`, `decision` y `predict_service`.

## Instalacion

Si ya existe `.venv`, se puede reutilizar:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

Para crear un entorno nuevo:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Para trabajar con Jupyter:

```bash
pip install notebook ipykernel
python -m ipykernel install --user --name practica2
```

## Uso del notebook

1. Abrir `practica2_notebook.ipynb`.
2. Ejecutar todas las celdas en orden.
3. El notebook carga directamente:

```python
preprocessor = joblib.load("preprocessor.pkl")
feature_filter = joblib.load("filter.pkl")
```

4. No se vuelve a fittear ni el preprocesador ni el filtro.
5. El flujo aplicado es:

```text
df_raw -> preprocessor.transform(...) -> filter.transform(...) -> modelo final
```

6. Se optimizan dos modelos con Optuna + TPE usando `Log Loss`.
7. Se comparan variantes con y sin balanceo.
8. Se reportan las metricas exigidas: Accuracy, Precision, Recall, F1, MCC, ROC-AUC, PR-AUC, Log Loss, Brier y ECE.
9. Se diagnostica calibracion con reliability diagram y se decide si usar `sigmoid`, `isotonic` o no calibrar.
10. Se calcula incertidumbre con intervalo `[p_low, p_high]`.
11. Se aplica la politica:

```text
p_high - p_low > 0.2  -> decision = "agent"
p_high - p_low <= 0.2 -> decision = "auto"
```

12. Al final se guarda:

```text
artifacts/practica2_model.pkl
```

## Artefacto final

`artifacts/practica2_model.pkl` es un objeto fitteado que expone:

- `predict(X)`
- `predict_proba(X)`
- `predict_interval(X)`
- `decision(X)`
- `predict_service(X)`

Este artefacto es el que debe consumir el Repo 2 junto con `preprocessor.pkl` y `filter.pkl`.

## Limpieza realizada

El repositorio queda centrado en `practica2_notebook.ipynb`. Se eliminaron scripts antiguos, caches, artefactos generados obsoletos y recursos no usados por el flujo actual. Se conserva `.venv` por seguridad y se mantiene `preprocessor.pkl` con su nombre original.
