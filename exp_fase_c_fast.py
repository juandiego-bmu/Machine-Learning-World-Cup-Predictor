"""Phase C rapido: solo XGBoost, LightGBM y Voting 3-way."""
import warnings, pickle, os
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

CACHE = '/tmp/reto5_fase_c_features.pkl'

if not os.path.exists(CACHE):
    raise RuntimeError("Ejecuta primero exp_fase_c.py para construir features")

df_ml = pickle.load(open(CACHE, 'rb'))
feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'HOME_TEAM', 'AWAY_TEAM', 'result')]
d = df_ml[df_ml['DATE_RW'] >= '1993-01-01'].sort_values('DATE_RW').reset_index(drop=True)
cutoff = int(len(d) * 0.80)
X_train = d.iloc[:cutoff][feat_cols]; y_train = d.iloc[:cutoff]['result']
X_test = d.iloc[cutoff:][feat_cols]; y_test = d.iloc[cutoff:]['result']
X_all = d[feat_cols]; y_all = d['result']
print(f"Train {len(X_train):,} | Test {len(X_test):,}", flush=True)

le = LabelEncoder(); le.fit(['A', 'D', 'H'])
y_train_le = le.transform(y_train); y_test_le = le.transform(y_test); y_all_le = le.transform(y_all)

def ev(m, name, encode=False):
    y_tr, y_te, y_al = (y_train_le, y_test_le, y_all_le) if encode else (y_train, y_test, y_all)
    m.fit(X_train, y_tr)
    te = accuracy_score(y_te, m.predict(X_test))
    tr = accuracy_score(y_tr, m.predict(X_train))
    tscv = TimeSeriesSplit(n_splits=5)
    cv = cross_val_score(m, X_all, y_al, cv=tscv, scoring='accuracy', n_jobs=-1).mean()
    print(f"  {name:35s}  test={te:.4f}  train={tr:.4f}  gap={tr-te:.3f}  tscv={cv:.4f}", flush=True)
    return te, cv

rf = RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_leaf=15,
                            class_weight='balanced_subsample', random_state=42, n_jobs=-1)
gbm = HistGradientBoostingClassifier(max_iter=400, max_depth=5, learning_rate=0.04,
                                      l2_regularization=0.1, class_weight='balanced', random_state=42)
xgb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.04,
                    reg_lambda=1.0, reg_alpha=0.1, subsample=0.85, colsample_bytree=0.85,
                    tree_method='hist', random_state=42, n_jobs=-1, eval_metric='mlogloss')
lgb = LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.04,
                     reg_lambda=0.1, reg_alpha=0.05, subsample=0.85, colsample_bytree=0.85,
                     class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)

print("\n=== Modelos individuales ===", flush=True)
ev(rf, 'RandomForest')
ev(gbm, 'HistGBM')
ev(xgb, 'XGBoost', encode=True)
ev(lgb, 'LightGBM')

print("\n=== Ensembles ===", flush=True)
ev(VotingClassifier([('rf', rf), ('gbm', gbm)], voting='soft'), 'Voting RF+GBM (baseline actual)')
ev(VotingClassifier([('rf', rf), ('gbm', gbm), ('lgb', lgb)], voting='soft'), 'Voting RF+GBM+LGBM')
ev(VotingClassifier([('rf', rf), ('lgb', lgb)], voting='soft'), 'Voting RF+LGBM')
