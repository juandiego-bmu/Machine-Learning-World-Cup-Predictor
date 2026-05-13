"""Fase B: features internas + FIFA ranking externo (merge as-of)."""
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

from exp_fase_a import load, temporal_walk_v2

def load_fifa():
    fifa = pd.read_csv('/tmp/fifa_ranking.csv', parse_dates=['date'])
    fifa = fifa[['team', 'total_points', 'date']].rename(columns={
        'total_points': 'fifa_pts', 'date': 'fifa_date', 'team': 'fifa_team'
    })
    fifa = fifa.dropna(subset=['fifa_pts'])
    fifa = fifa.sort_values('fifa_date').reset_index(drop=True)
    fifa['fifa_rank'] = fifa.groupby('fifa_date')['fifa_pts'].rank(method='dense', ascending=False).astype(int)
    return fifa

def asof_join(matches, fifa, team_col, suffix):
    """Merge as-of: para cada match, el ranking FIFA publicado ANTES de la fecha."""
    m = matches[['DATE_RW', team_col]].copy()
    m['_idx'] = m.index
    m = m.sort_values('DATE_RW')
    f = fifa.rename(columns={'fifa_team': team_col}).sort_values('fifa_date')

    merged = pd.merge_asof(
        m, f,
        left_on='DATE_RW', right_on='fifa_date',
        by=team_col, direction='backward'
    )
    merged = merged.rename(columns={
        'fifa_pts': f'{suffix}_fifa_pts',
        'fifa_rank': f'{suffix}_fifa_rank',
        'fifa_date': f'{suffix}_fifa_date',
    })
    return merged.set_index('_idx').sort_index()[[f'{suffix}_fifa_pts', f'{suffix}_fifa_rank']]


def main():
    print("Cargando datos...")
    df = load()
    print("Temporal walk v2...")
    df_ml = temporal_walk_v2(df)
    df_ml = df_ml.reset_index(drop=True)
    # Necesitamos HOME_TEAM/AWAY_TEAM para el merge FIFA
    # (v2 no los devolvio, hay que re-hacerlo)
    print("\n  v2 devolvio:", df_ml.columns.tolist()[:5], '...')

    # re-generar con HOME_TEAM/AWAY_TEAM — modificare temporal_walk_v2 en caliente
    # shortcut: re-correr el walk aqui incluyendo los teams
    from collections import defaultdict, deque

    def temporal_walk_v3(df):
        df = df.sort_values('DATE_RW').reset_index(drop=True)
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
                h_form_wins = expw([r['won'] for r in h_hist])
                a_form_wins = expw([r['won'] for r in a_hist])
                h_gs_ew = expw([r['gs'] for r in h_hist]); h_gc_ew = expw([r['gc'] for r in h_hist])
                a_gs_ew = expw([r['gs'] for r in a_hist]); a_gc_ew = expw([r['gc'] for r in a_hist])
                h_pyth = pyth(h_gs_ew, h_gc_ew); a_pyth = pyth(a_gs_ew, a_gc_ew)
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
                    'h_form_gs': h_gs_ew, 'h_form_gc': h_gc_ew,
                    'a_form_gs': a_gs_ew, 'a_form_gc': a_gc_ew,
                    'delta_form_wins': h_form_wins - a_form_wins,
                    'delta_form_gd': (h_gs_ew - h_gc_ew) - (a_gs_ew - a_gc_ew),
                    'h_pyth': h_pyth, 'a_pyth': a_pyth, 'delta_pyth': h_pyth - a_pyth,
                    'h_adj_gd': h_adj_gs - h_adj_gc, 'a_adj_gd': a_adj_gs - a_adj_gc,
                    'delta_adj_gd': (h_adj_gs - h_adj_gc) - (a_adj_gs - a_adj_gc),
                    'h_elo_momentum': h_mom, 'a_elo_momentum': a_mom,
                    'delta_momentum': h_mom - a_mom,
                    'h_rest_days': h_rest, 'a_rest_days': a_rest, 'delta_rest': h_rest - a_rest,
                    'h2h_h_pct': h2h_h, 'h2h_d_pct': h2h_d, 'h2h_a_pct': h2h_a,
                    'is_neutral': int(is_neutral),
                    'is_friendly': is_friendly,
                    'tournament_weight': tw,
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

        return pd.DataFrame(rows)

    df_ml = temporal_walk_v3(df)
    print(f"  {len(df_ml):,} rows")

    # Merge con FIFA ranking
    fifa = load_fifa()
    print(f"\nFIFA data: {len(fifa):,} entries, {fifa['fifa_team'].nunique()} teams, "
          f"{fifa['fifa_date'].min().date()} -> {fifa['fifa_date'].max().date()}")

    # Normalizar nombres: muchas veces difieren (Korea Republic vs South Korea, IR Iran vs Iran, etc)
    name_map = {
        'IR Iran': 'Iran', 'Korea Republic': 'South Korea', 'Korea DPR': 'North Korea',
        'USA': 'United States', 'Congo DR': 'DR Congo', "Cote d'Ivoire": 'Ivory Coast',
        'Czech Republic': 'Czech Republic', 'Czechia': 'Czech Republic',
        'St Kitts and Nevis': 'Saint Kitts and Nevis', 'St Lucia': 'Saint Lucia',
        'St Vincent / Grenadines': 'Saint Vincent and the Grenadines',
        'Cape Verde Islands': 'Cape Verde', 'China PR': 'China',
        'Kyrgyz Republic': 'Kyrgyzstan', 'FYR Macedonia': 'North Macedonia',
    }
    fifa['fifa_team'] = fifa['fifa_team'].replace(name_map)

    df_ml = df_ml.sort_values('DATE_RW').reset_index(drop=True)

    h_fifa = asof_join(df_ml, fifa, 'HOME_TEAM', 'h')
    a_fifa = asof_join(df_ml, fifa, 'AWAY_TEAM', 'a')

    df_ml['h_fifa_pts'] = h_fifa['h_fifa_pts'].values
    df_ml['h_fifa_rank'] = h_fifa['h_fifa_rank'].values
    df_ml['a_fifa_pts'] = a_fifa['a_fifa_pts'].values
    df_ml['a_fifa_rank'] = a_fifa['a_fifa_rank'].values
    df_ml['delta_fifa_pts'] = df_ml['h_fifa_pts'] - df_ml['a_fifa_pts']
    df_ml['delta_fifa_rank'] = df_ml['a_fifa_rank'] - df_ml['h_fifa_rank']  # higher rank = worse

    # Cuantos partidos tienen FIFA data
    have_fifa = df_ml.dropna(subset=['h_fifa_pts', 'a_fifa_pts'])
    print(f"\nPartidos con FIFA data: {len(have_fifa):,} de {len(df_ml):,} ({len(have_fifa)/len(df_ml)*100:.1f}%)")

    # Para los que no tienen FIFA (pre-1992 o equipos no trackeados), rellenamos con mediana
    for col in ['h_fifa_pts', 'a_fifa_pts', 'delta_fifa_pts', 'h_fifa_rank', 'a_fifa_rank', 'delta_fifa_rank']:
        df_ml[col] = df_ml[col].fillna(df_ml[col].median())

    feat_cols = [c for c in df_ml.columns if c not in ('DATE_RW', 'HOME_TEAM', 'AWAY_TEAM', 'result')]
    print(f"\nTotal features: {len(feat_cols)}")
    print(f"Features FIFA: {[c for c in feat_cols if 'fifa' in c]}")

    # Evaluar
    d = df_ml[df_ml['DATE_RW'] >= '1993-01-01'].sort_values('DATE_RW').reset_index(drop=True)
    # Usamos 1993+ porque FIFA ranking empieza Dic 1992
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

    ev(rf, 'RF regular + FIFA')
    ev(gbm, 'GBM regular + FIFA')
    ev(rf_deep, 'RF deep + FIFA')
    ev(VotingClassifier([('rf', rf), ('gbm', gbm)], voting='soft'), 'Voting regular + FIFA')

if __name__ == '__main__':
    main()
