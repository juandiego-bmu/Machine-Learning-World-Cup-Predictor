"""Fase C: XGBoost + LightGBM + Stacking."""
import warnings, pickle, os
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder

CACHE = '/tmp/reto5_fase_c_features.pkl'

def build_features():
    """Corre el pipeline completo hasta obtener df_ml con 40 features."""
    from exp_fase_b import main as fase_b_main
    # Reutilizamos la construccion; capturamos df_ml via monkey-patching
    from exp_fase_a import load, temporal_walk_v2
    import exp_fase_b as fb
    df = load()
    df_ml = fb.main.__globals__  # not ideal
    # Simpler: re-importar y llamar al pipeline equivalente inline
    from exp_fase_b import load_fifa, asof_join
    # Construir df_ml con v3 (que preserva HOME_TEAM/AWAY_TEAM)
    src = open('/home/judini/Descargas/Reto Oracle/exp_fase_b.py').read()
    # Ejecutar hasta la evaluacion, pero devolver df_ml
    # Mas facil: copiar el temporal_walk_v3 aqui
    from collections import defaultdict, deque
    K = 32
    elo = defaultdict(lambda: 1500.0)
    elo_home = defaultdict(lambda: 1500.0)
    elo_away = defaultdict(lambda: 1500.0)
    history = defaultdict(lambda: deque(maxlen=20))
    h2h_map = defaultdict(lambda: deque(maxlen=10))
    last_date = {}
    def expw(vals, decay=0.85):
        if not vals: return 0.0
        w = np.array([decay ** (len(vals) - 1 - i) for i in range(len(vals))])
        return float(np.average(vals, weights=w))
    def pyth(gs, gc, exp=1.83):
        if gs + gc < 0.01: return 0.5
        return (gs**exp)/(gs**exp + gc**exp)

    df = df.sort_values('DATE_RW').reset_index(drop=True)
    rows = []
    for _, m in df.iterrows():
        home, away = m['HOME_TEAM'], m['AWAY_TEAM']
        hs, as_ = int(m['HOME_SCORE']), int(m['AWAY_SCORE'])
        date = m['DATE_RW']
        is_neutral = bool(m.get('NEUTRAL', 0))
        h_elo_pre = elo[home]; a_elo_pre = elo[away]
        h_elo_h = elo_home[home]; a_elo_a = elo_away[away]
        h_hist = list(history[home]); a_hist = list(history[away])
        h2h_prev = list(h2h_map[tuple(sorted([home, away]))])
        h_rest = min((date - last_date[home]).days if home in last_date else 365, 365)
        a_rest = min((date - last_date[away]).days if away in last_date else 365, 365)

        if hs > as_: result, hp, ap = 'H', 1.0, 0.0
        elif hs < as_: result, hp, ap = 'A', 0.0, 1.0
        else: result, hp, ap = 'D', 0.5, 0.5

        if len(h_hist) >= 5 and len(a_hist) >= 5:
            h_form_wins = expw([r['won'] for r in h_hist]); a_form_wins = expw([r['won'] for r in a_hist])
            h_gs = expw([r['gs'] for r in h_hist]); h_gc = expw([r['gc'] for r in h_hist])
            a_gs = expw([r['gs'] for r in a_hist]); a_gc = expw([r['gc'] for r in a_hist])
            h_pyth = pyth(h_gs, h_gc); a_pyth = pyth(a_gs, a_gc)
            h_adj_gs = np.mean([r['gs'] * (r['opp_elo']/1500.0) for r in h_hist])
            h_adj_gc = np.mean([r['gc'] * (r['opp_elo']/1500.0) for r in h_hist])
            a_adj_gs = np.mean([r['gs'] * (r['opp_elo']/1500.0) for r in a_hist])
            a_adj_gc = np.mean([r['gc'] * (r['opp_elo']/1500.0) for r in a_hist])
            h_mom = h_hist[-1]['elo_after'] - h_hist[0]['elo_after']
            a_mom = a_hist[-1]['elo_after'] - a_hist[0]['elo_after']
            if h2h_prev:
                n = len(h2h_prev)
                h2h_h = sum(1 for r in h2h_prev if r['winner'] == home)/n
                h2h_a = sum(1 for r in h2h_prev if r['winner'] == away)/n
                h2h_d = sum(1 for r in h2h_prev if r['winner'] is None)/n
            else:
                h2h_h = h2h_d = h2h_a = 0.333
            tname = str(m.get('TOURNAMENT', '')).lower()
            is_friendly = 1 if 'friendly' in tname else 0
            if 'world cup' in tname and 'qualification' not in tname: tw = 3
            elif 'qualification' in tname or any(t in tname for t in ['euro','copa america','nations league']): tw = 2
            elif is_friendly: tw = 0
            else: tw = 1
            rows.append({
                'DATE_RW': date, 'HOME_TEAM': home, 'AWAY_TEAM': away,
                'h_elo': h_elo_pre, 'a_elo': a_elo_pre, 'delta_elo': h_elo_pre - a_elo_pre,
                'h_elo_home': h_elo_h, 'a_elo_away': a_elo_a, 'delta_elo_specific': h_elo_h - a_elo_a,
                'h_form_wins': h_form_wins, 'a_form_wins': a_form_wins,
                'h_form_gs': h_gs, 'h_form_gc': h_gc, 'a_form_gs': a_gs, 'a_form_gc': a_gc,
                'delta_form_wins': h_form_wins - a_form_wins,
                'delta_form_gd': (h_gs - h_gc) - (a_gs - a_gc),
                'h_pyth': h_pyth, 'a_pyth': a_pyth, 'delta_pyth': h_pyth - a_pyth,
                'h_adj_gd': h_adj_gs - h_adj_gc, 'a_adj_gd': a_adj_gs - a_adj_gc,
                'delta_adj_gd': (h_adj_gs - h_adj_gc) - (a_adj_gs - a_adj_gc),
                'h_elo_momentum': h_mom, 'a_elo_momentum': a_mom, 'delta_momentum': h_mom - a_mom,
                'h_rest_days': h_rest, 'a_rest_days': a_rest, 'delta_rest': h_rest - a_rest,
                'h2h_h_pct': h2h_h, 'h2h_d_pct': h2h_d, 'h2h_a_pct': h2h_a,
                'is_neutral': int(is_neutral), 'is_friendly': is_friendly, 'tournament_weight': tw,
                'elo_x_rest': (h_elo_pre - a_elo_pre) * (h_rest - a_rest) / 100,
                'momentum_x_h2h': (h_mom - a_mom) * (h2h_h - h2h_a),
                'result': result,
            })
        margin = abs(hs - as_)
        mm = np.log1p(margin) if margin > 0 else 1.0
        h_exp = 1 / (1 + 10 ** ((a_elo_pre - h_elo_pre) / 400))
        a_exp = 1 - h_exp
        elo[home] = h_elo_pre + K * mm * (hp - h_exp)
        elo[away] = a_elo_pre + K * mm * (ap - a_exp)
        if not is_neutral:
            elo_home[home] = h_elo_h + K * mm * (hp - h_exp)
            elo_away[away] = a_elo_a + K * mm * (ap - a_exp)
        history[home].append({'won': result=='H', 'gs': hs, 'gc': as_, 'elo_after': elo[home], 'opp_elo': a_elo_pre})
        history[away].append({'won': result=='A', 'gs': as_, 'gc': hs, 'elo_after': elo[away], 'opp_elo': h_elo_pre})
        winner = home if result=='H' else (away if result=='A' else None)
        h2h_map[tuple(sorted([home, away]))].append({'winner': winner})
        last_date[home] = date; last_date[away] = date

    df_ml = pd.DataFrame(rows).sort_values('DATE_RW').reset_index(drop=True)
    fifa = load_fifa()
    name_map = {
        'IR Iran': 'Iran', 'Korea Republic': 'South Korea', 'Korea DPR': 'North Korea',
        'USA': 'United States', 'Congo DR': 'DR Congo', "Cote d'Ivoire": 'Ivory Coast',
        'Czechia': 'Czech Republic', 'Cape Verde Islands': 'Cape Verde', 'China PR': 'China',
        'Kyrgyz Republic': 'Kyrgyzstan', 'FYR Macedonia': 'North Macedonia',
    }
    fifa['fifa_team'] = fifa['fifa_team'].replace(name_map)
    h_f = asof_join(df_ml, fifa, 'HOME_TEAM', 'h')
    a_f = asof_join(df_ml, fifa, 'AWAY_TEAM', 'a')
    df_ml['h_fifa_pts'] = h_f['h_fifa_pts'].values
    df_ml['h_fifa_rank'] = h_f['h_fifa_rank'].values
    df_ml['a_fifa_pts'] = a_f['a_fifa_pts'].values
    df_ml['a_fifa_rank'] = a_f['a_fifa_rank'].values
    df_ml['delta_fifa_pts'] = df_ml['h_fifa_pts'] - df_ml['a_fifa_pts']
    df_ml['delta_fifa_rank'] = df_ml['a_fifa_rank'] - df_ml['h_fifa_rank']
    for col in ['h_fifa_pts', 'a_fifa_pts', 'delta_fifa_pts', 'h_fifa_rank', 'a_fifa_rank', 'delta_fifa_rank']:
        df_ml[col] = df_ml[col].fillna(df_ml[col].median())
    return df_ml


def main():
    if os.path.exists(CACHE):
        df_ml = pickle.load(open(CACHE, 'rb'))
        print("Features cargadas de cache.")
    else:
        print("Construyendo features...")
        df_ml = build_features()
        pickle.dump(df_ml, open(CACHE, 'wb'))

    feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'HOME_TEAM', 'AWAY_TEAM', 'result')]
    d = df_ml[df_ml['DATE_RW'] >= '1993-01-01'].sort_values('DATE_RW').reset_index(drop=True)
    cutoff = int(len(d) * 0.80)
    X_train = d.iloc[:cutoff][feat_cols]; y_train = d.iloc[:cutoff]['result']
    X_test = d.iloc[cutoff:][feat_cols]; y_test = d.iloc[cutoff:]['result']
    X_all = d[feat_cols]; y_all = d['result']
    print(f"\nTrain {len(X_train):,} | Test {len(X_test):,}")

    le = LabelEncoder(); le.fit(['A', 'D', 'H'])
    y_train_le = le.transform(y_train); y_test_le = le.transform(y_test); y_all_le = le.transform(y_all)

    def ev(m, name, encode=False):
        if encode:
            m.fit(X_train, y_train_le)
            te = accuracy_score(y_test_le, m.predict(X_test))
            tr = accuracy_score(y_train_le, m.predict(X_train))
            tscv = TimeSeriesSplit(n_splits=5)
            cv = cross_val_score(m, X_all, y_all_le, cv=tscv, scoring='accuracy', n_jobs=-1).mean()
        else:
            m.fit(X_train, y_train)
            te = accuracy_score(y_test, m.predict(X_test))
            tr = accuracy_score(y_train, m.predict(X_train))
            tscv = TimeSeriesSplit(n_splits=5)
            cv = cross_val_score(m, X_all, y_all, cv=tscv, scoring='accuracy', n_jobs=-1).mean()
        print(f"  {name:45s}  test={te:.4f}  train={tr:.4f}  gap={tr-te:.3f}  tscv={cv:.4f}")
        return te, cv

    rf = RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_leaf=15,
                                class_weight='balanced_subsample', random_state=42, n_jobs=-1)
    gbm = HistGradientBoostingClassifier(max_iter=400, max_depth=5, learning_rate=0.04,
                                          l2_regularization=0.1, class_weight='balanced', random_state=42)
    xgb = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.04,
                        reg_lambda=1.0, reg_alpha=0.1, subsample=0.85, colsample_bytree=0.85,
                        tree_method='hist', random_state=42, n_jobs=-1, eval_metric='mlogloss')
    lgb = LGBMClassifier(n_estimators=500, max_depth=-1, num_leaves=31, learning_rate=0.04,
                         reg_lambda=0.1, reg_alpha=0.05, subsample=0.85, colsample_bytree=0.85,
                         class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)

    ev(rf, 'RF')
    ev(gbm, 'HistGBM')
    ev(xgb, 'XGBoost', encode=True)
    ev(lgb, 'LightGBM')

    # Voting 4-way
    v4 = VotingClassifier([('rf', rf), ('gbm', gbm), ('lgb', lgb)], voting='soft', n_jobs=-1)
    ev(v4, 'Voting (RF+GBM+LGBM)')

    # Stacking
    stack = StackingClassifier(
        estimators=[('rf', rf), ('gbm', gbm), ('lgb', lgb)],
        final_estimator=LogisticRegression(max_iter=1000, C=0.5),
        cv=TimeSeriesSplit(n_splits=3), n_jobs=-1, stack_method='predict_proba',
    )
    ev(stack, 'Stacking (RF+GBM+LGBM -> LR)')

if __name__ == '__main__':
    main()
