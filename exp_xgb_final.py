"""Verifica XGBoost con TSCV serial + Voting RF+XGB."""
import warnings, pickle, time
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

df_ml = pickle.load(open('/tmp/reto5_fase_c_features.pkl', 'rb'))
feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'HOME_TEAM', 'AWAY_TEAM', 'result')]
d = df_ml[df_ml['DATE_RW'] >= '1993-01-01'].sort_values('DATE_RW').reset_index(drop=True)
cutoff = int(len(d) * 0.80)
X_train = d.iloc[:cutoff][feat_cols]; y_train = d.iloc[:cutoff]['result']
X_test = d.iloc[cutoff:][feat_cols]; y_test = d.iloc[cutoff:]['result']
X_all = d[feat_cols]; y_all = d['result']
print(f"Train {len(X_train):,} | Test {len(X_test):,}", flush=True)

le = LabelEncoder(); le.fit(['A', 'D', 'H'])
y_train_le = le.transform(y_train); y_test_le = le.transform(y_test); y_all_le = le.transform(y_all)


def tscv_serial(m, X, y, encode=False):
    """CV serial (fold por fold) para evitar procesos zombies."""
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    y_ = y if not encode else le.transform(y)
    for fold, (tr_idx, te_idx) in enumerate(tscv.split(X)):
        m.fit(X.iloc[tr_idx], y_[tr_idx] if encode else y.iloc[tr_idx])
        pred = m.predict(X.iloc[te_idx])
        score = accuracy_score(y_[te_idx] if encode else y.iloc[te_idx], pred)
        scores.append(score)
    return np.mean(scores), np.std(scores)


def evaluate(model_factory, name, encode=False):
    t0 = time.time()
    # Fit on train, eval test
    m = model_factory()
    y_tr, y_te = (y_train_le, y_test_le) if encode else (y_train, y_test)
    m.fit(X_train, y_tr)
    te = accuracy_score(y_te, m.predict(X_test))
    tr = accuracy_score(y_tr, m.predict(X_train))
    # TSCV
    m2 = model_factory()
    cv_mean, cv_std = tscv_serial(m2, X_all, y_all, encode=encode)
    print(f"  {name:40s}  test={te:.4f}  train={tr:.4f}  gap={tr-te:.3f}  "
          f"tscv={cv_mean:.4f}+/-{cv_std:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return te, cv_mean


def xgb_factory():
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.04,
                         reg_lambda=1.0, reg_alpha=0.1, subsample=0.85, colsample_bytree=0.85,
                         tree_method='hist', random_state=42, n_jobs=4, eval_metric='mlogloss')


def rf_factory():
    return RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_leaf=15,
                                  class_weight='balanced_subsample', random_state=42, n_jobs=4)


def gbm_factory():
    return HistGradientBoostingClassifier(max_iter=400, max_depth=5, learning_rate=0.04,
                                           l2_regularization=0.1, class_weight='balanced',
                                           random_state=42)


def voting_rf_gbm():
    return VotingClassifier([('rf', rf_factory()), ('gbm', gbm_factory())],
                            voting='soft', n_jobs=1)


print("\n=== Comparacion ===", flush=True)
evaluate(rf_factory, 'RandomForest (ref)')
evaluate(voting_rf_gbm, 'Voting RF+GBM (actual baseline)')
evaluate(xgb_factory, 'XGBoost', encode=True)
