"""Fase A: mejoras internas sin datos externos."""
import os, pickle
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict, deque
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')
CACHE = '/tmp/reto5_data.pkl'

def load():
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    import oracledb
    conn = oracledb.connect(
        user='WORLDCUP', password='YOUR_DB_PASSWORD',
        dsn='worldcupdb_high',
        config_dir='/path/to/wallet',
        wallet_location='/path/to/wallet',
        wallet_password='YOUR_WALLET_PASSWORD')
    df = pd.read_sql('SELECT * FROM MATCH_RESULTS', conn)
    conn.close()
    df['HOME_SCORE'] = pd.to_numeric(df['HOME_SCORE'])
    df['AWAY_SCORE'] = pd.to_numeric(df['AWAY_SCORE'])
    df['DATE_RW'] = pd.to_datetime(df['DATE_RW'])
    df['RESULT'] = np.where(df['HOME_SCORE'] > df['AWAY_SCORE'], 'H',
                            np.where(df['HOME_SCORE'] < df['AWAY_SCORE'], 'A', 'D'))
    pickle.dump(df, open(CACHE, 'wb'))
    return df

def temporal_walk_v2(df):
    """
    Mejoras sobre v1:
    - Exponential decay en forma reciente (pesa mas los ultimos 3)
    - Pythagorean expectation (esperanza de victoria por GF/GA)
    - Goles ajustados por calidad del rival (ELO del rival al marcar)
    - ELO home vs away separados (rendimiento distinto jugando en casa o fuera)
    """
    df = df.sort_values('DATE_RW').reset_index(drop=True)
    K = 32
    elo = defaultdict(lambda: 1500.0)
    elo_home = defaultdict(lambda: 1500.0)  # ELO cuando juega en casa
    elo_away = defaultdict(lambda: 1500.0)  # ELO cuando juega fuera
    history = defaultdict(lambda: deque(maxlen=20))  # mas larga para decay
    h2h_hist_map = defaultdict(lambda: deque(maxlen=10))
    last_date = {}

    def exp_weighted(values, decay=0.85):
        """Weighted average: mas peso a los mas recientes."""
        if not values:
            return 0.0
        weights = np.array([decay ** (len(values) - 1 - i) for i in range(len(values))])
        return float(np.average(values, weights=weights))

    def pythagorean(gs, gc, exp=1.83):
        """Pythagorean expected win pct (Bill James style, adaptado a futbol)."""
        if gs + gc < 0.01:
            return 0.5
        return (gs ** exp) / (gs ** exp + gc ** exp)

    rows = []
    for _, m in df.iterrows():
        home, away = m['HOME_TEAM'], m['AWAY_TEAM']
        hs, as_ = int(m['HOME_SCORE']), int(m['AWAY_SCORE'])
        date = m['DATE_RW']
        is_neutral = bool(m.get('NEUTRAL', 0))

        h_elo_pre = elo[home]
        a_elo_pre = elo[away]
        h_elo_h = elo_home[home]
        a_elo_a = elo_away[away]
        h_hist = list(history[home])
        a_hist = list(history[away])
        h2h_key = tuple(sorted([home, away]))
        h2h_prev = list(h2h_hist_map[h2h_key])

        h_rest = min((date - last_date[home]).days if home in last_date else 365, 365)
        a_rest = min((date - last_date[away]).days if away in last_date else 365, 365)

        if hs > as_:
            result, h_pts, a_pts = 'H', 1.0, 0.0
        elif hs < as_:
            result, h_pts, a_pts = 'A', 0.0, 1.0
        else:
            result, h_pts, a_pts = 'D', 0.5, 0.5

        if len(h_hist) >= 5 and len(a_hist) >= 5:
            # Exponential weighted form (mas peso a recientes)
            h_form_wins = exp_weighted([r['won'] for r in h_hist])
            a_form_wins = exp_weighted([r['won'] for r in a_hist])
            h_form_gs_ew = exp_weighted([r['gs'] for r in h_hist])
            h_form_gc_ew = exp_weighted([r['gc'] for r in h_hist])
            a_form_gs_ew = exp_weighted([r['gs'] for r in a_hist])
            a_form_gc_ew = exp_weighted([r['gc'] for r in a_hist])

            # Pythagorean expectation
            h_pyth = pythagorean(h_form_gs_ew, h_form_gc_ew)
            a_pyth = pythagorean(a_form_gs_ew, a_form_gc_ew)

            # Goles ajustados por calidad del rival (sumar el ELO del rival cuando marcaste)
            h_adj_gs = np.mean([r['gs'] * (r['opp_elo']/1500.0) for r in h_hist])
            h_adj_gc = np.mean([r['gc'] * (r['opp_elo']/1500.0) for r in h_hist])
            a_adj_gs = np.mean([r['gs'] * (r['opp_elo']/1500.0) for r in a_hist])
            a_adj_gc = np.mean([r['gc'] * (r['opp_elo']/1500.0) for r in a_hist])

            # ELO momentum
            h_elo_momentum = h_hist[-1]['elo_after'] - h_hist[0]['elo_after']
            a_elo_momentum = a_hist[-1]['elo_after'] - a_hist[0]['elo_after']

            # H2H
            if h2h_prev:
                n = len(h2h_prev)
                h2h_h_pct = sum(1 for r in h2h_prev if r['winner'] == home)/n
                h2h_a_pct = sum(1 for r in h2h_prev if r['winner'] == away)/n
                h2h_d_pct = sum(1 for r in h2h_prev if r['winner'] is None)/n
            else:
                h2h_h_pct = h2h_d_pct = h2h_a_pct = 0.333

            tname = str(m.get('TOURNAMENT', '')).lower()
            is_friendly = 1 if 'friendly' in tname else 0
            if 'world cup' in tname and 'qualification' not in tname:
                tw = 3
            elif 'qualification' in tname or any(t in tname for t in ['euro', 'copa america', 'nations league']):
                tw = 2
            elif is_friendly:
                tw = 0
            else:
                tw = 1

            rows.append({
                'DATE_RW': date,
                'h_elo': h_elo_pre, 'a_elo': a_elo_pre,
                'delta_elo': h_elo_pre - a_elo_pre,
                # Home/away specific ELO
                'h_elo_home': h_elo_h, 'a_elo_away': a_elo_a,
                'delta_elo_specific': h_elo_h - a_elo_a,
                # Exponentially weighted form
                'h_form_wins': h_form_wins, 'a_form_wins': a_form_wins,
                'h_form_gs': h_form_gs_ew, 'h_form_gc': h_form_gc_ew,
                'a_form_gs': a_form_gs_ew, 'a_form_gc': a_form_gc_ew,
                'delta_form_wins': h_form_wins - a_form_wins,
                'delta_form_gd': (h_form_gs_ew - h_form_gc_ew) - (a_form_gs_ew - a_form_gc_ew),
                # Pythagorean
                'h_pyth': h_pyth, 'a_pyth': a_pyth,
                'delta_pyth': h_pyth - a_pyth,
                # Opponent-quality-adjusted
                'h_adj_gd': h_adj_gs - h_adj_gc,
                'a_adj_gd': a_adj_gs - a_adj_gc,
                'delta_adj_gd': (h_adj_gs - h_adj_gc) - (a_adj_gs - a_adj_gc),
                # Momentum
                'h_elo_momentum': h_elo_momentum, 'a_elo_momentum': a_elo_momentum,
                'delta_momentum': h_elo_momentum - a_elo_momentum,
                # Rest
                'h_rest_days': h_rest, 'a_rest_days': a_rest,
                'delta_rest': h_rest - a_rest,
                # H2H
                'h2h_h_pct': h2h_h_pct, 'h2h_d_pct': h2h_d_pct, 'h2h_a_pct': h2h_a_pct,
                # Context
                'is_neutral': int(is_neutral),
                'is_friendly': is_friendly,
                'tournament_weight': tw,
                # Interactions
                'elo_x_rest': (h_elo_pre - a_elo_pre) * (h_rest - a_rest) / 100,
                'momentum_x_h2h': (h_elo_momentum - a_elo_momentum) * (h2h_h_pct - h2h_a_pct),
                'result': result,
            })

        # Update ELO
        margin = abs(hs - as_)
        mm = np.log1p(margin) if margin > 0 else 1.0
        # ELO global
        h_exp = 1 / (1 + 10 ** ((a_elo_pre - h_elo_pre) / 400))
        a_exp = 1 - h_exp
        elo[home] = h_elo_pre + K * mm * (h_pts - h_exp)
        elo[away] = a_elo_pre + K * mm * (a_pts - a_exp)
        # ELO home (solo actualiza al equipo que juega en casa)
        if not is_neutral:
            elo_home[home] = h_elo_h + K * mm * (h_pts - h_exp)
            elo_away[away] = a_elo_a + K * mm * (a_pts - a_exp)

        # Historial con ELO del rival (para adj_gs)
        history[home].append({'won': result == 'H', 'gs': hs, 'gc': as_,
                              'elo_after': elo[home], 'opp_elo': a_elo_pre})
        history[away].append({'won': result == 'A', 'gs': as_, 'gc': hs,
                              'elo_after': elo[away], 'opp_elo': h_elo_pre})

        winner = home if result == 'H' else (away if result == 'A' else None)
        h2h_hist_map[h2h_key].append({'winner': winner})
        last_date[home] = date
        last_date[away] = date

    return pd.DataFrame(rows)


def run():
    print("Cargando...")
    df = load()
    print(f"  {len(df):,} partidos")
    print("\nTemporal walk v2 (decay + pythagorean + opponent-adj + home/away ELO)...")
    df_ml = temporal_walk_v2(df)
    feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'result')]
    print(f"  {len(df_ml):,} rows | {len(feat_cols)} features")

    d = df_ml[df_ml['DATE_RW'] >= '1990-01-01'].sort_values('DATE_RW').reset_index(drop=True)
    cutoff = int(len(d) * 0.80)
    X_train = d.iloc[:cutoff][feat_cols]; y_train = d.iloc[:cutoff]['result']
    X_test = d.iloc[cutoff:][feat_cols]; y_test = d.iloc[cutoff:]['result']
    X_all = d[feat_cols]; y_all = d['result']
    baseline = (y_test == 'H').mean()

    print(f"\nTrain {len(X_train):,} | Test {len(X_test):,} | Baseline(H) {baseline:.4f}")

    def ev(m, name):
        m.fit(X_train, y_train)
        tr = accuracy_score(y_train, m.predict(X_train))
        te = accuracy_score(y_test, m.predict(X_test))
        tscv = TimeSeriesSplit(n_splits=5)
        cv = cross_val_score(m, X_all, y_all, cv=tscv, scoring='accuracy', n_jobs=-1).mean()
        print(f"  {name:45s}  test={te:.4f}  train={tr:.4f}  gap={tr-te:.3f}  tscv={cv:.4f}")
        return te

    rf = RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_leaf=15,
                                class_weight='balanced_subsample', random_state=42, n_jobs=-1)
    gbm = HistGradientBoostingClassifier(max_iter=400, max_depth=5, learning_rate=0.04,
                                          l2_regularization=0.1, class_weight='balanced', random_state=42)
    rf_deep = RandomForestClassifier(n_estimators=600, max_depth=15, min_samples_leaf=8,
                                     class_weight='balanced_subsample', random_state=42, n_jobs=-1)
    gbm_strong = HistGradientBoostingClassifier(max_iter=600, max_depth=7, learning_rate=0.03,
                                                  l2_regularization=0.2, class_weight='balanced', random_state=42)

    ev(rf, 'RF regular')
    ev(gbm, 'GBM regular')
    ev(rf_deep, 'RF deep')
    ev(gbm_strong, 'GBM strong')
    ev(VotingClassifier([('rf', rf), ('gbm', gbm)], voting='soft'), 'Voting regular')
    ev(VotingClassifier([('rf', rf_deep), ('gbm', gbm_strong)], voting='soft'), 'Voting strong')
    ev(VotingClassifier([('rf', rf), ('gbm', gbm), ('rf2', rf_deep)], voting='soft'), 'Voting 3-way')

if __name__ == '__main__':
    run()
