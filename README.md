# Machine Learning World Cup Predictor

Este proyecto nació del **Oracle Hackathon 4.0**, concretamente del Reto 5 de Machine Learning. El objetivo era predecir resultados de partidos internacionales: victoria local (**H**), empate (**D**) o victoria visitante (**A**).

Rondamos el **60% de accuracy** en test. Para que te hagas una idea, IBM Watson quedó en ~55% para el Mundial 2018 y FiveThirtyEight SPI suele moverse entre 55% y 58%. Conseguimos estar en la parte alta de lo público sin usar datos de plantilla ni cuotas de apuestas.

---

## Qué hace

Predice el resultado de un partido antes de que empiece, usando únicamente información disponible en ese momento. No mira el futuro. No usa alineaciones. No usa lesiones.

La clave está en cómo se construyen las features: recorre cronológicamente ~49.000 partidos y, para cada fila, solo usa lo que ya se sabía entonces. Si calculas el win% de un equipo mezclando partidos de 1980 y 2024, estás filtrando información del futuro — y el modelo aprende patrones falsos.

### Distribución histórica de resultados

![Distribución de resultados](01_distribucion_resultados.png)

La ventaja de local es real: ~49% de victorias locales vs. ~28% de visitantes. Pero no basta con predecir siempre local; el modelo tiene que encontrar cuándo el visitante tiene opciones.

---

## De dónde salen los datos

- **Oracle Autonomous Database** (`MATCH_RESULTS`, `VW_TEAM_STATISTICS`): ~49.000 partidos internacionales desde 1872.
- **Ranking FIFA histórico** (dataset público, dic 1992 – sep 2024): 67.000 entradas mensuales integradas con `merge_asof` para que cada partido solo vea el ranking publicado antes de su fecha.

---

## Feature engineering

El modelo trabaja con señales derivadas del propio historial de resultados, calculadas con cuidado temporal:

- **ELO pre-partido** con ajuste por margen de goles (`log(1 + diff)`). También ELO separado para local y visitante.
- **Forma reciente** (últimos 20 partidos) con media exponencial ponderada (`decay = 0.85`).
- **Pythagorean expectation** (Bill James adaptado a fútbol): fuerza real por ratio GF/GC.
- **Goles ajustados por calidad del rival**: marcar 3 a Brasil cuenta más que 3 a San Marino.
- **Head-to-head** (últimos 10 enfrentamientos).
- **Fatiga / descanso**: días desde el último partido.
- **Ranking FIFA**: puntos y posición publicados **antes** del partido.
- **Contexto del partido**: cancha neutral, amistoso vs. competición oficial, peso del torneo.

En total: **~47 features**. Las más importantes según Random Forest suelen ser `delta_elo`, `delta_fifa_pts` y `delta_form_gd`.

### Top selecciones por ELO final

![Top equipos por ELO](03_elo_final.png)

Spain y Argentina encabezan el ranking ELO del dataset completo. ELO home/away separado permite capturar que algunos equipos rinden distinto fuera de casa.

---

## Cómo se entrena (y por qué no colapsa en overfitting)

El fútbol es temporal: los datos de 2024 no sirven para entrenar un modelo que prediga 2010. Por eso:

1. **Split temporal 80/20** — no aleatorio. Partidos antiguos para entrenar, recientes para testear.
2. **TimeSeriesSplit CV (5 folds)** — en el tuning, cada fold respeta la cronología. Nunca se mezcla pasado y futuro.
3. **Gap train-test controlado**. Si la accuracy de train se dispara respecto a test, el modelo está memorizando. Aquí el gap se mantiene bajo ~10pp.
4. **Ensemble de modelos diversos**: Random Forest (bagging), HistGradientBoosting (boosting con L2) y XGBoost. Soft voting promedia probabilidades y reduce varianza.

### Matriz de confusión

![Matriz de confusión](04_confusion_matrix.png)

Victorias locales (H) y visitantes (A) se predicen razonablemente. Los **empates (D)** son el dolor de cabeza universal en predicción deportiva: dependen de táctica del día, motivación, clima — cosas que no capturan estadísticas históricas agregadas.

### Feature importance

![Importancia de variables](05_feature_importance.png)

`delta_elo` y `delta_fifa_pts` dominan, lo cual tiene sentido: la diferencia de fuerza entre los dos equipos es la señal más potente. Las interacciones (ELO × descanso, momentum × H2H) aportan pero con menor peso individual.

---

## Resultados

| Modelo | Accuracy test |
|---|---|
| Baseline (siempre local) | ~47.6% |
| IBM Watson (Mundial 2018) | ~55% |
| FiveThirtyEight SPI | ~57% |
| **Nuestro ensemble (RF + GBM + XGB)** | **~60%** |
| SOTA académico (con plantilla + odds) | 58–62% |

### Comparativa con benchmarks

![Benchmarks](06_benchmarks.png)

Superamos los benchmarks públicos conocidos y nos situamos al nivel del estado del arte académico, a pesar de no usar datos de plantilla ni cuotas de mercado.

### Curvas ROC multiclase

![Curvas ROC](06_roc_curves.png)

AUC > 0.70 para H y A; el empate (D) arrastra la macro-AUC por la razón de siempre: es el evento más ruidoso y menos predecible con historial puro.

---

## Estructura del repo

```
├── Reto5_WorldCup_ML.ipynb      # Notebook principal (con outputs)
├── Reto5_ML_Notebook.py         # Versión .py del notebook (ejecutable)
├── run_and_package.py           # Script para ejecutar en local y generar el .ipynb
├── reto5_voting_model.joblib    # Modelo entrenado + metadata
├── datasets/                    # Datasets públicos (results.csv, etc.)
├── 01_distribucion_resultados.png
├── 02_top_equipos.png
├── 03_elo_final.png
├── 04_confusion_matrix.png
├── 05_feature_importance.png
├── 06_benchmarks.png
└── 06_roc_curves.png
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

El notebook original se conecta a una **Oracle Autonomous Database** mediante wallet + credenciales interactivas (`getpass`). `run_and_package.py` genera una versión temporal con paths y passwords hardcodeados, ejecuta el notebook, y restaura la versión segura para entrega. **Los wallets y credenciales no están incluidos en este repo.**

---

## Sobre este proyecto

Formó parte del Oracle Hackathon 4.0. El reto consistía en construir un pipeline completo de ML sobre datos reales de la ADB, con énfasis en evitar data leakage temporal — una trampa más común de lo que parece en competiciones deportivas.

Si te sirve algo para tu propio predictor, adelante. Solo ten cuidado con el data leakage. Es fácil de meter sin darse cuenta, y arruina cualquier benchmark.

Si encuentras un bug o se te ocurre alguna feature que mejore la predicción de empates, abre un issue. Esa sigue siendo la asignatura pendiente.
