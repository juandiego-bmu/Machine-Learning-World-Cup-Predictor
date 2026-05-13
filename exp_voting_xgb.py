"""Prueba Voting RF+XGB y triple ensemble."""
import warnings, pickle, time
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

df_ml = pickle.load(open('/tmp/reto5_fase_c_features.pkl', 'rb'))
feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'HOME_TEAM', 'AWAY_TEAM', 'result')]
d = df_ml[df_ml['DATE_RW'] >= '1993-01-01'].sort_values('DATE_RW').reset_index(drop=True)
cutoff = int(len(d) * 0.80)
X_train = d.iloc[:cutoff][feat_cols]; y_train_raw = d.iloc[:cutoff]['result']
X_test = d.iloc[cutoff:][feat_cols]; y_test_raw = d.iloc[cutoff:]['result']
X_all = d[feat_cols]; y_all_raw = d['result']

le = LabelEncoder(); le.fit(['A', 'D', 'H'])
# XGB y Voting con XGB necesitan labels encoded para que compartan el mismo espacio
y_train = le.transform(y_train_raw); y_test = le.transform(y_test_raw); y_all = le.transform(y_all_raw)
print(f"Train {len(X_train):,} | Test {len(X_test):,}", flush=True)


def tscv_serial(m, X, y):
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    for tr_idx, te_idx in tscv.split(X):
        m.fit(X.iloc[tr_idx], y[tr_idx])
        scores.append(accuracy_score(y[te_idx], m.predict(X.iloc[te_idx])))
    return np.mean(scores), np.std(scores)


def evaluate(factory, name):
    t0 = time.time()
    m = factory()
    m.fit(X_train, y_train)
    te = accuracy_score(y_test, m.predict(X_test))
    tr = accuracy_score(y_train, m.predict(X_train))
    cv_mean, cv_std = tscv_serial(factory(), X_all, y_all)
    print(f"  {name:40s}  test={te:.4f}  train={tr:.4f}  gap={tr-te:.3f}  "
          f"tscv={cv_mean:.4f}+/-{cv_std:.3f}  ({time.time()-t0:.0f}s)", flush=True)


rf_kw = dict(n_estimators=500, max_depth=12, min_samples_leaf=15,
             class_weight='balanced_subsample', random_state=42, n_jobs=4)
gbm_kw = dict(max_iter=400, max_depth=5, learning_rate=0.04,
              l2_regularization=0.1, class_weight='balanced', random_state=42)
xgb_kw = dict(n_estimators=400, max_depth=5, learning_rate=0.04,
              reg_lambda=1.0, reg_alpha=0.1, subsample=0.85, colsample_bytree=0.85,
              tree_method='hist', random_state=42, n_jobs=4, eval_metric='mlogloss')

print("\n=== Individuales ===", flush=True)
evaluate(lambda: XGBClassifier(**xgb_kw), 'XGBoost solo')

print("\n=== Voting ensembles (con XGBoost) ===", flush=True)
evaluate(lambda: VotingClassifier([
    ('rf', RandomForestClassifier(**rf_kw)),
    ('xgb', XGBClassifier(**xgb_kw)),
], voting='soft', n_jobs=1), 'Voting RF + XGB')

evaluate(lambda: VotingClassifier([
    ('rf', RandomForestClassifier(**rf_kw)),
    ('gbm', HistGradientBoostingClassifier(**gbm_kw)),
    ('xgb', XGBClassifier(**xgb_kw)),
], voting='soft', n_jobs=1), 'Voting RF + GBM + XGB')

evaluate(lambda: VotingClassifier([
    ('gbm', HistGradientBoostingClassifier(**gbm_kw)),
    ('xgb', XGBClassifier(**xgb_kw)),
], voting='soft', n_jobs=1), 'Voting GBM + XGB')

# Con pesos favoreciendo a XGB
print("\n=== Weighted Voting (peso extra a XGB) ===", flush=True)
evaluate(lambda: VotingClassifier([
    ('rf', RandomForestClassifier(**rf_kw)),
    ('xgb', XGBClassifier(**xgb_kw)),
], voting='soft', weights=[1, 2], n_jobs=1), 'Voting RF + 2xXGB')
