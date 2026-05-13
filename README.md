# Machine Learning World Cup Predictor

Este proyecto nació del [Oracle Hackathon 4.0](https://oracle.com) — concretamente del **Reto 5 de Machine Learning** — y acabó convirtiéndose en un predictor de resultados de partidos internacionales que ronda el **60% de accuracy** en la predicción de victoria local / empate / victoria visitante.

Para ponerlo en contexto: los benchmarks públicos más conocidos (IBM Watson para el Mundial 2018, FiveThirtyEight SPI) se mueven entre el 55% y el 58%. Así que estamos en el rango alto de lo que se ha publicado abiertamente, sin usar datos de plantilla ni cuotas de apuestas.

---

## Qué hace

Predice el resultado de un partido de fútbol internacional antes de que se juegue, usando únicamente información que existía **antes** del encuentro. Tres clases:

- **H** — gana el local
- **D** — empate
- **A** — gana el visitante

La gracia está en cómo se construyen las features. No vale mirar el historial completo de un equipo y calcular su win% con partidos de 1980 y 2024 mezclados; eso sería *data leakage* puro. En su lugar, el modelo recorre cronológicamente los ~49.000 partidos y, para cada fila, solo usa lo que sabía en ese momento exacto.

---

## De dónde salen los datos

- **Oracle Autonomous Database** (`MATCH_RESULTS`, `VW_TEAM_STATISTICS`): ~49.000 partidos internacionales desde 1872, con goles, torneo, sede, etc.
- **Ranking FIFA histórico** (dataset público, Dic 1992 – Sep 2024): 67.000 entradas mensuales que se integran con `merge_asof` para evitar filtrar información del futuro.

Los scripts de experimentación (`exp_fase_a.py`, `exp_fase_b.py`, `exp_fase_c.py`) muestran la evolución del pipeline: desde features internas básicas hasta el ensemble final con XGBoost y LightGBM.

---

## Feature engineering (lo que realmente mueve la aguja)

El modelo no usa estadísticas de jugadores ni alineaciones. Se queda con señales derivadas del propio historial de resultados, pero calculadas con cuidado temporal:

- **ELO pre-partido** con ajuste por margen de goles (`log(1 + diff)`). También ELO separado para local y visitante.
- **Forma reciente** (últimos 20 partidos) con media exponencial ponderada (`decay = 0.85`).
- **Pythagorean expectation** (Bill James adaptado a fútbol): estima la fuerza real de un equipo por su ratio GF/GC.
- **Goles ajustados por calidad del rival**: marcar 3 a Brasil pesa más que 3 a San Marino.
- **Head-to-head** (últimos 10 enfrentamientos directos).
- **Fatiga / descanso**: días desde el último partido de cada selección.
- **Ranking FIFA**: puntos y posición publicados **antes** de la fecha del partido.
- **Contexto del partido**: cancha neutral, amistoso vs. competición oficial, peso del torneo (Mundial = 3, eliminatoria = 2, etc.).

En total salen **~47 features**. Las más importantes según Random Forest suelen ser `delta_elo`, `delta_fifa_pts` y `delta_form_gd`.

---

## Cómo se entrena (y por qué no se colapsa en overfitting)

El fútbol es un problema temporal: los datos de 2024 no sirven para entrenar un modelo que luego prediga 2010. Por eso:

1. **Split temporal 80/20** — no aleatorio. Los partidos antiguos entrenan, los recientes testean. Eso simula la vida real: no sabes el futuro cuando predices.
2. **TimeSeriesSplit CV (5 folds)** — en el tuning de hiperparámetros cada fold respeta la cronología; nunca se mezcla pasado y futuro dentro del mismo fold.
3. **Gap train-test controlado**. Si la accuracy en train se dispara respecto a test, el modelo está memorizando. Aquí el gap se mantiene por debajo de ~10 puntos porcentuales, lo que indica generalización real.
4. **Ensemble de modelos diversos**: Random Forest (bagging), HistGradientBoosting (boosting con regularización L2) y XGBoost. El VotingClassifier (soft voting) promedia probabilidades y reduce varianza respecto a cualquiera de ellos por separado.

---

## Resultados

| Modelo | Accuracy test |
|---|---|
| Baseline (siempre local) | ~47.6% |
| IBM Watson (Mundial 2018) | ~55% |
| FiveThirtyEight SPI | ~57% |
| **Nuestro ensemble (RF + GBM + XGB)** | **~60%** |
| SOTA académico (con plantilla + odds) | 58–62% |

El punto débil universal: los **empates**. Son la clase más difícil porque dependen de factores situacionales (táctica del día, motivación, clima) que no se capturan con estadísticas históricas agregadas. Aunque usamos `class_weight='balanced'` para que el modelo no los ignore, la precisión en empates sigue siendo la más baja de las tres clases.

---

## Estructura del repo

```
├── Reto5_WorldCup_ML.ipynb      # Notebook principal (con outputs)
├── Reto5_ML_Notebook.py         # Versión .py del notebook (ejecutable)
├── run_and_package.py           # Script para ejecutar en local y generar el .ipynb
├── reto5_voting_model.joblib    # Modelo entrenado + metadata
├── exp_fase_a.py                # Fase A: features internas (ELO, forma, H2H)
├── exp_fase_b.py                # Fase B: + ranking FIFA externo (merge_asof)
├── exp_fase_c.py                # Fase C: XGBoost, LightGBM, stacking
├── exp_fase_c_fast.py           # Fase C rápida: solo XGB + LGBM
├── exp_fase_c_serial.py         # Fase C serial (sin CV paralela)
├── exp_voting_xgb.py            # Pruebas de Voting con distintos pesos
├── exp_xgb_final.py             # Evaluación final de XGBoost + TSCV
├── datasets/                    # Datasets públicos (results.csv, etc.)
├── 01_distribucion_resultados.png
├── 02_top_equipos.png
├── 03_elo_final.png
├── 04_confusion_matrix.png
├── 05_feature_importance.png
├── 06_benchmarks.png
├── 06_roc_curves.png
└── Captura*.png                 # Screenshots de la app APEX integrada (Reto 6)
```

---

## Cómo usar el modelo guardado

```python
import joblib

payload = joblib.load('reto5_voting_model.joblib')
model = payload['model']
feat_cols = payload['feat_cols']
classes = payload['classes']        # ['A', 'D', 'H']
print(f"Accuracy test: {payload['test_accuracy']:.4f}")
```

El `payload` incluye además la fecha de corte del split temporal, el número de features, la macro-AUC y el resultado de la TimeSeriesSplit CV.

---

## Dependencias

```
oracledb
pandas
numpy
scikit-learn
xgboost
lightgbm
matplotlib
seaborn
joblib
```

---

## Nota sobre credenciales

El notebook original se conecta a una **Oracle Autonomous Database** mediante wallet + credenciales interactivas (`getpass`). Para ejecutarlo en local sin intervención, `run_and_package.py` genera una versión temporal con paths y passwords hardcodeados, ejecuta el notebook, y restaura la versión segura para entrega. **Los wallets y credenciales no están incluidos en este repo** por obvias razones.

---

## Sobre este proyecto

Fue parte del Oracle Hackathon 4.0, donde pasamos por varios retos consecutivos: base de datos autónoma, APEX, ML y GenAI. Este repo concentra el trabajo del **Reto 5 (ML)** y parte del **Reto 6 (integración APEX + SelectAI)**. Si algo de aquí te sirve para tu propio predictor deportivo, adelante; solo ten cuidado con el *data leakage* temporal. Es más fácil de introducir de lo que parece, y arruina cualquier benchmark.

Si encuentras algún bug o se te ocurre una feature que mejore la accuracy en empates, abre un issue. Los empates siguen siendo el caballo de batalla.
