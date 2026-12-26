"""Обучение итоговой системы Steam Finder с нуля (та же конфигурация, что в ноутбуке LR18).

Запуск: python train_system.py  -> создаёт models/steam_system.joblib (~2 минуты).
"""
import os
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from steam_system import (SEED, MIN_SHARED_TAGS, PAIR_FEATURES, ContentIndex, SearchEngine, SteamSystem,
                          build_pairs, build_relevance, clean_catalog, load_catalog, relevance_matrix)

CSV, OUT = 'steam_search_named.csv', 'models/steam_system.joblib'
FINAL_POOL, FINAL_DEPTH, THRESHOLD, LAMBDA = 400, 8, 0.22, 0.5   # значения из отчёта
SEARCH_WEIGHTS = dict(w_char=0.5, w_prior=0.3, mode='bm25')       # «BM25 + char + prior 0.3»
N_TRAIN_Q, N_VAL_Q = 1500, 400


def build_system(csv=CSV, out=OUT):
    raw = load_catalog(csv)
    df = clean_catalog(raw[~((raw.about != '') & raw.duplicated(subset='about'))])
    spec_sets, _ = build_relevance(df)
    rel = relevance_matrix(spec_sets)
    n_rel = rel.sum(1)
    groups = np.where(df.developer == '', 'anon_' + df.index.astype(str), df.developer)
    dev_i, test_i = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED).split(df, groups=groups))
    tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED).split(dev_i, groups=groups[dev_i]))
    train_i, val_i = dev_i[tr], dev_i[va]

    def eligible(idx):
        return [i for i in idx if len(spec_sets[i]) >= MIN_SHARED_TAGS and len(df.about[i]) > 0 and n_rel[i] >= 5]

    rng = np.random.default_rng(SEED)
    q_train = sorted(rng.choice(eligible(train_i), min(N_TRAIN_Q, len(eligible(train_i))), replace=False))
    q_val = sorted(rng.choice(eligible(val_i), min(N_VAL_Q, len(eligible(val_i))), replace=False))
    dev_set = np.array(sorted(set(train_i) | set(val_i)))
    ix = ContentIndex().fit(df, dev_set)
    X, y, _, _ = build_pairs(ix, sorted(q_train + q_val), rel, pool=FINAL_POOL)
    ranker = HistGradientBoostingClassifier(max_depth=FINAL_DEPTH, max_iter=120, learning_rate=0.1,
                                            early_stopping=False, random_state=SEED).fit(X[PAIR_FEATURES], y)
    engine = SearchEngine(**SEARCH_WEIGHTS).fit(df, dev_set)
    system = SteamSystem(df, ix, ranker, engine, thr=THRESHOLD, lam=LAMBDA)
    system.pool = FINAL_POOL
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(system, out, compress=3)
    return system


if __name__ == '__main__':
    build_system()
    print('Готово:', OUT)
