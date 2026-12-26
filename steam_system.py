"""Steam: рекомендательная система + улучшенный поиск (ядро проекта LR18).

Все обучаемые преобразования (TF-IDF, ранжировщик) обучаются только на
переданных индексах (train / dev). Теги используются ТОЛЬКО как скрытая
разметка релевантности и не попадают в признаки моделей.
"""
import ast
import copy
import html
import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

SEED = 42
RARE_TAG_SHARE = 0.05      # тег «специфичный», если встречается у <5 % игр
MIN_SHARED_TAGS = 3        # игры релевантны, если делят >=3 специфичных тегов
POOL_SIZE = 200            # размер пула кандидатов для ранжировщика
K = 10                     # длина выдачи для метрик @K
OWNERS_MID = {             # середины интервалов «примерное число владельцев»
    '0 - 0': 0, '0 - 20000': 10_000, '20000 - 50000': 35_000,
    '50000 - 100000': 75_000, '100000 - 200000': 150_000,
    '200000 - 500000': 350_000, '500000 - 1000000': 750_000,
    '1000000 - 2000000': 1_500_000, '2000000 - 5000000': 3_500_000,
    '5000000 - 10000000': 7_500_000, '10000000 - 20000000': 15_000_000,
    '20000000 - 50000000': 35_000_000, '50000000 - 100000000': 75_000_000,
    '100000000 - 200000000': 150_000_000,
}


# ----------------------------------------------------------------- данные
def _parse_list(x):
    try:
        return ast.literal_eval(x)
    except Exception:  # напр. K'iche в списке языков ломает literal_eval
        return [p.strip().strip("'") for p in str(x).strip('[]').split(', ') if p.strip()]


def load_catalog(path):
    """Читает CSV и исправляет сдвиг заголовков (см. отчёт, раздел EDA).

    В файле колонка 'Name' на деле содержит дату выхода, а 'Release date' —
    интервал числа владельцев; настоящих названий игр нет.
    """
    df = pd.read_csv(path)
    if 'release_date' not in df.columns:      # исходный файл со сдвинутыми заголовками
        df = df.rename(columns={'Name': 'release_date', 'Release date': 'owners'})
    df['game_name'] = df['game_name'] if 'game_name' in df.columns else np.nan
    for c in ['genres_list', 'tags_list', 'cats_list', 'Supported languages']:
        df[c] = df[c].apply(_parse_list)
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['year'] = df['release_date'].dt.year.fillna(df['release_date'].dt.year.median())
    df['owners_mid'] = df['owners'].map(OWNERS_MID).fillna(0)
    df['owners_log'] = np.log1p(df['owners_mid'])
    df['about'] = df['About the game'].fillna('').map(clean_text)
    df['developer'] = df['Developers'].fillna('').str.strip()
    df['n_langs'] = df['Supported languages'].str.len()
    df['game_id'] = df.index
    df['title'] = [make_title(i, d, a, n) for i, d, a, n in zip(df.index, df.developer, df.about, df.game_name)]
    return df


def clean_text(x):
    """Описания содержат HTML-теги и дважды экранированные сущности — убираем."""
    x = html.unescape(html.unescape(str(x)))
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', x)).strip()


def make_title(i, dev, about, name=None):
    """Подпись игры: настоящее название (если есть), иначе разработчик + начало описания."""
    if isinstance(name, str) and name.strip():
        return f'{name.strip()} (#{i})'
    snippet = re.sub(r'\s+', ' ', about).strip()[:55]
    dev = dev or 'неизвестный разработчик'
    return f'#{i} · {dev} — «{snippet}…»' if snippet else f'#{i} · {dev}'


def specific_tags(df, share=RARE_TAG_SHARE):
    cnt = Counter(t for l in df['tags_list'] for t in l)
    return {t for t, c in cnt.items() if c / len(df) < share}


def build_relevance(df):
    """Множества специфичных тегов у каждой игры (скрытая разметка)."""
    spec = specific_tags(df)
    return [set(l) & spec for l in df['tags_list']], spec


def clean_catalog(df):
    """Убирает «пустые» записи (нет описания и жанров) — их нечем описать."""
    keep = (df['about'].str.len() > 0) | (df['genres_list'].str.len() > 0)
    out = df[keep].reset_index(drop=True)
    out['game_id'] = out.index
    out['title'] = [make_title(i, d, a, n) for i, d, a, n in zip(out.index, out.developer, out.about, out.game_name)]
    return out


# ---------------------------------------------------------------- признаки
class ContentIndex:
    """Контентные векторы игр. fit() видит только обучающие игры."""

    def __init__(self, ngram=(1, 2), max_features=30000, use_genres=True):
        self.ngram, self.max_features, self.use_genres = ngram, max_features, use_genres

    def fit(self, df, fit_idx):
        self.tfidf = TfidfVectorizer(stop_words='english', ngram_range=self.ngram,
                                     max_features=self.max_features, sublinear_tf=True,
                                     min_df=2, dtype=np.float32)
        self.tfidf.fit(df['about'].iloc[fit_idx])
        self.vocab_inv = np.array(self.tfidf.get_feature_names_out())
        self.T = normalize(self.tfidf.transform(df['about']))
        self.G = self._multi_hot(df['genres_list'] if self.use_genres else [[]] * len(df), fit_idx)
        self.C = self._multi_hot(df['cats_list'], fit_idx)
        self.L = self._multi_hot(df['Supported languages'], fit_idx, min_df=5)
        self.pop = df['popularity_log'].to_numpy(dtype=np.float32)
        self.ratio = df['positive_ratio'].to_numpy(dtype=np.float32)
        self.price = df['Price'].to_numpy(dtype=np.float32)
        self.year = df['year'].to_numpy(dtype=np.float32)
        self.owners = df['owners_log'].to_numpy(dtype=np.float32)
        self.dev = df['developer'].to_numpy()
        self.n = len(df)
        return self

    @staticmethod
    def _multi_hot(lists, fit_idx, min_df=1):
        cnt = Counter(t for i in fit_idx for t in lists.iloc[i]) if hasattr(lists, 'iloc') \
            else Counter(t for i in fit_idx for t in lists[i])
        vocab = {t: j for j, t in enumerate(sorted(t for t, c in cnt.items() if c >= min_df))}
        rows, cols = [], []
        seq = lists.tolist() if hasattr(lists, 'tolist') else lists
        for i, l in enumerate(seq):
            for t in l:
                if t in vocab:
                    rows.append(i); cols.append(vocab[t])
        m = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(seq), max(len(vocab), 1)))
        return normalize(m)


PAIR_FEATURES = ['text_sim', 'genre_sim', 'cat_sim', 'lang_sim', 'same_dev',
                 'price_diff', 'year_diff', 'c_pop', 'c_ratio', 'c_owners', 'q_pop']
BASE_FEATURES = ['text_sim', 'genre_sim', 'cat_sim', 'lang_sim', 'same_dev', 'price_diff', 'year_diff']


def pool_for_query(ix, q, pool=POOL_SIZE, w_text=0.5):
    """Этап 1 (retrieval): top-N по смеси текстового и мета-сходства."""
    t = (ix.T @ ix.T[q].T).toarray().ravel()
    g = (ix.G @ ix.G[q].T).toarray().ravel()
    c = (ix.C @ ix.C[q].T).toarray().ravel()
    s = w_text * t + (1 - w_text) * (0.7 * g + 0.3 * c)
    s[q] = -1
    top = np.argpartition(-s, pool)[:pool]
    return top[np.argsort(-s[top])], t, g, c


def pair_features(ix, q, cand, t, g, c):
    l = (ix.L[cand] @ ix.L[q].T).toarray().ravel()
    f = np.column_stack([
        t[cand], g[cand], c[cand], l,
        (ix.dev[cand] == ix.dev[q]) & (ix.dev[q] != ''),
        np.abs(ix.price[cand] - ix.price[q]) / 100.0,
        np.abs(ix.year[cand] - ix.year[q]),
        ix.pop[cand], ix.ratio[cand], ix.owners[cand],
        np.full(len(cand), ix.pop[q]),
    ]).astype(np.float32)
    return f


def relevance_matrix(spec_sets, min_shared=MIN_SHARED_TAGS):
    """Булева матрица REL[i, j]: игры i и j релевантны, если делят >= min_shared специфичных тегов."""
    vocab = {t: k for k, t in enumerate(sorted(set().union(*spec_sets)))}
    rows = [i for i, s in enumerate(spec_sets) for _ in s]
    cols = [vocab[t] for s in spec_sets for t in s]
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(spec_sets), len(vocab)))
    rel = (M @ M.T).toarray() >= min_shared
    np.fill_diagonal(rel, False)
    return rel


def build_pairs(ix, queries, REL, pool=POOL_SIZE):
    """Матрица пар (запрос, кандидат) + метка релевантности + id запроса/кандидата."""
    X, Y, Q, C = [], [], [], []
    for q in queries:
        cand, t, g, c = pool_for_query(ix, q, pool)
        X.append(pair_features(ix, q, cand, t, g, c))
        Y.append(REL[q, cand])
        Q.append(np.full(len(cand), q)); C.append(cand)
    X = pd.DataFrame(np.vstack(X), columns=PAIR_FEATURES)
    return X, np.concatenate(Y).astype(int), np.concatenate(Q), np.concatenate(C)


# ----------------------------------------------------------------- метрики
def dcg(rels):
    rels = np.asarray(rels, dtype=float)
    return float((rels / np.log2(np.arange(2, len(rels) + 2))).sum())


def rank_metrics(ranked_rel, n_rel_total, k=K):
    """ranked_rel — 0/1 метки выдачи по убыванию скора; n_rel_total — всего релевантных в каталоге."""
    top = np.asarray(ranked_rel[:k])
    hits = top.sum()
    ideal = dcg(np.ones(min(k, n_rel_total)))
    return dict(P=hits / k, R=hits / max(n_rel_total, 1),
                NDCG=dcg(top) / ideal if ideal > 0 else 0.0, Hit=float(hits > 0))


def evaluate_scores(Q, C, Y, scores, n_rel, k=K, return_per_query=False):
    """Усредняет метрики по запросам. Пары каждого запроса идут подряд и имеют одинаковый размер пула.

    n_rel: dict q -> число релевантных в каталоге.
    """
    Q, C, Y, S = map(np.asarray, (Q, C, Y, scores))
    qs = Q[np.r_[0, np.flatnonzero(Q[1:] != Q[:-1]) + 1]]
    nq = len(qs)
    S2, Y2, C2 = S.reshape(nq, -1), Y.reshape(nq, -1), C.reshape(nq, -1)
    order = np.argsort(-S2, axis=1, kind='stable')[:, :k]
    top = np.take_along_axis(Y2, order, axis=1)
    hits = top.sum(1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    nrel_q = np.array([n_rel[q] for q in qs])
    ideal = np.array([disc[:min(k, n)].sum() for n in nrel_q])
    res = pd.DataFrame({'q': qs, 'P': hits / k, 'R': hits / np.maximum(nrel_q, 1),
                        'NDCG': np.where(ideal > 0, (top * disc).sum(1) / np.where(ideal > 0, ideal, 1), 0.0),
                        'Hit': (hits > 0).astype(float)})
    rec = np.take_along_axis(C2, order, axis=1)
    out = res[['P', 'R', 'NDCG', 'Hit']].mean().to_dict()
    out['Coverage'] = len(set(rec.ravel())) / max(len(set(C.ravel())), 1)
    return (out, res) if return_per_query else out


def popularity_scores(ix, C):
    return ix.pop[C]


# ------------------------------------------------------------------ поиск
def tokenize_query(text):
    return re.findall(r"[a-zA-Z0-9\-']+", text.lower())


class SearchEngine:
    """Гибридный поиск: BM25 по словам + char-TF-IDF (опечатки) + априорная оценка качества.

    Векторизаторы обучаются один раз (только на fit_idx); веса компонент меняются через with_weights().
    """

    def __init__(self, w_char=0.5, w_prior=0.2, mode='bm25', k1=1.2, b=0.0):
        self.w_char, self.w_prior, self.mode, self.k1, self.b = w_char, w_prior, mode, k1, b

    @staticmethod
    def doc_text(df):
        return (df['developer'] + ' ' + df['genres_list'].str.join(' ') + ' ' +
                df['cats_list'].str.join(' ') + ' ' + df['about']).str.lower()

    def fit(self, df, fit_idx):
        docs = self.doc_text(df)
        self.cv = CountVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=60000,
                                  dtype=np.float32).fit(docs.iloc[fit_idx])
        tf = self.cv.transform(docs).tocoo()
        n_fit = len(fit_idx)
        dfreq = np.asarray((self.cv.transform(docs.iloc[fit_idx]) > 0).sum(0)).ravel()
        self.idf = np.log(1 + (n_fit - dfreq + 0.5) / (dfreq + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[tf.row] / dl.mean())
        self.BM = sp.csr_matrix((tf.data * (self.k1 + 1) / denom, (tf.row, tf.col)), shape=tf.shape)
        self.word = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                    max_features=60000, dtype=np.float32).fit(docs.iloc[fit_idx])
        self.W = normalize(self.word.transform(docs))
        self.char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), sublinear_tf=True, min_df=3,
                                    max_features=80000, dtype=np.float32).fit(docs.iloc[fit_idx])
        self.Ch = normalize(self.char.transform(docs))
        prior = (df['popularity_log'] * df['positive_ratio']).to_numpy(dtype=np.float32)
        self.prior = prior / max(prior.max(), 1e-9)
        self.df = df
        return self

    def with_weights(self, w_char, w_prior, mode='bm25'):
        e = copy.copy(self)
        e.w_char, e.w_prior, e.mode = w_char, w_prior, mode
        return e

    def scores(self, query):
        q = query.lower()
        if self.mode == 'tfidf':
            s = (self.W @ self.word.transform([q]).T).toarray().ravel()
        else:
            v = self.cv.transform([q])
            v.data = np.ones_like(v.data)
            s = (self.BM @ sp.csr_matrix(v.multiply(self.idf)).T).toarray().ravel()
        s = s / (s.max() + 1e-9)
        c = (self.Ch @ self.char.transform([q]).T).toarray().ravel() if self.w_char else 0.0
        out = (1 - self.w_char) * s + self.w_char * c
        if self.w_prior:
            match = (s > 0) | (np.asarray(c) > 0.1)
            out = out + self.w_prior * self.prior * match
        return out.astype(np.float32)

    def search(self, query, k=K, max_price=None, language=None, free_only=False):
        s = self.scores(query)
        mask = np.ones_like(s, dtype=bool)
        if max_price is not None:
            mask &= self.df['Price'].to_numpy() <= max_price
        if free_only:
            mask &= self.df['Price'].to_numpy() == 0
        if language:
            mask &= self.df['Supported languages'].apply(lambda l: language in l).to_numpy()
        s = np.where(mask, s, -1)
        top = np.argsort(-s)[:k]
        return [int(i) for i in top if s[i] > 1e-6]


def keyword_baseline_scores(df, query):
    """Baseline поиска: число совпавших слов запроса в тексте (без весов и без опечаток)."""
    toks = set(tokenize_query(query))
    docs = SearchEngine.doc_text(df)
    return np.array([len(toks & set(tokenize_query(d))) for d in docs], dtype=np.float32)


def make_search_queries(df, spec_sets, idx, n_per_game=1, n_tags=2, min_rel=5, seed=SEED):
    """Синтетические запросы: n_tags специфичных тега игры; релевантны игры, где есть все теги."""
    rng = np.random.default_rng(seed)
    tags = df['tags_list']
    out = []
    for i in idx:
        sp_tags = [t for t in tags.iloc[i] if t in spec_sets[i]]
        if len(sp_tags) < n_tags:
            continue
        for _ in range(n_per_game):
            qt = list(rng.choice(sp_tags, n_tags, replace=False))
            rel = {j for j, l in enumerate(tags) if all(t in l for t in qt)}
            if len(rel) >= min_rel:
                out.append((' '.join(qt), rel))
    return out


def add_typo(text, rng):
    words = text.split()
    w = max(range(len(words)), key=lambda i: len(words[i]))
    s = words[w]
    if len(s) > 4:
        p = int(rng.integers(1, len(s) - 2))
        s = s[:p] + s[p + 1] + s[p] + s[p + 2:]  # перестановка соседних букв
    words[w] = s
    return ' '.join(words)


def eval_search(score_fn, queries, k=K):
    rows = []
    for text, rel in queries:
        s = score_fn(text)
        top = np.argsort(-s)[:k]
        rels = [int(i in rel) for i in top]
        rows.append(rank_metrics(rels, len(rel), k))
    return pd.DataFrame(rows).mean().to_dict()


# --------------------------------------------------------- объяснение выдачи
def explain_pair(ix, df, q, c, top_terms=4):
    """Человекочитаемое объяснение: общие жанры, категории, слова описания, разработчик."""
    gq, gc = set(df['genres_list'].iloc[q]), set(df['genres_list'].iloc[c])
    cq, cc = set(df['cats_list'].iloc[q]), set(df['cats_list'].iloc[c])
    prod = ix.T[q].multiply(ix.T[c]).tocoo()
    terms = [ix.vocab_inv[j] for j in prod.col[np.argsort(-prod.data)][:top_terms]]
    parts = []
    if gq & gc: parts.append('общие жанры: ' + ', '.join(sorted(gq & gc)))
    if terms: parts.append('общие слова описания: ' + ', '.join(terms))
    if cq & cc: parts.append('общие функции: ' + ', '.join(sorted(cq & cc)[:3]))
    if ix.dev[q] and ix.dev[q] == ix.dev[c]: parts.append('тот же разработчик')
    return '; '.join(parts) if parts else 'слабое сходство по контенту'


# ------------------------------------------------------------ готовая система
class SteamSystem:
    """Законченная система: поиск + рекомендации «похожие игры» + объяснения + валидация ввода."""

    MAX_QUERY_LEN = 300
    MIN_ITEMS = 3          # минимум рекомендаций в выдаче (недостающие помечаются low_confidence)

    def __init__(self, df, ix, ranker, search, thr=0.0, lam=0.0, feats=PAIR_FEATURES):
        keep = ['game_id', 'title', 'developer', 'about', 'Price', 'positive_ratio', 'popularity_log',
                'release_date', 'owners', 'genres_list', 'cats_list', 'tags_list', 'Supported languages']
        self.df, self.ix, self.ranker, self.engine = df[keep].copy(), ix, ranker, search
        self.thr, self.lam, self.feats = thr, lam, feats
        self.pop_norm = ix.pop / max(float(ix.pop.max()), 1e-9)

    # ---- валидация ввода
    def _err(self, msg):
        return {'ok': False, 'error': msg, 'results': []}

    def _check_k(self, k):
        try:
            k = int(k)
        except (TypeError, ValueError):
            return None
        return k if 1 <= k <= 50 else None

    # ---- поиск
    def search(self, query, k=10, max_price=None, language=None, free_only=False):
        if not isinstance(query, str):
            return self._err('Запрос должен быть строкой.')
        query = query.strip()
        if not query:
            return self._err('Пустой запрос: введите хотя бы одно слово.')
        if len(query) > self.MAX_QUERY_LEN:
            return self._err(f'Слишком длинный запрос (>{self.MAX_QUERY_LEN} символов).')
        if not tokenize_query(query):
            return self._err('В запросе нет латинских слов/цифр (описания игр в датасете на английском).')
        k = self._check_k(k)
        if k is None:
            return self._err('k должно быть целым числом от 1 до 50.')
        if max_price is not None:
            try:
                max_price = float(max_price)
                if not np.isfinite(max_price) or max_price < 0:
                    raise ValueError
            except (TypeError, ValueError):
                return self._err('Максимальная цена должна быть неотрицательным числом.')
        top = self.engine.search(query, k, max_price=max_price, language=language, free_only=free_only)
        res = [self._card(i) for i in top]
        if not res:
            return {'ok': True, 'error': None, 'results': [], 'note': 'Ничего не найдено — попробуйте другие слова или ослабьте фильтры.'}
        return {'ok': True, 'error': None, 'results': res}

    # ---- рекомендации
    def recommend(self, game_id, k=10, explain=True, use_threshold=True):
        try:
            if isinstance(game_id, bool) or game_id is None or (isinstance(game_id, float) and not game_id.is_integer()):
                raise ValueError
            q = int(str(game_id).strip().lstrip('#'))
        except (TypeError, ValueError):
            return self._err('game_id должен быть целым числом (номер игры из выдачи поиска).')
        if not 0 <= q < len(self.df):
            return self._err(f'Игры с номером {q} нет в каталоге (допустимо 0…{len(self.df) - 1}).')
        k = self._check_k(k)
        if k is None:
            return self._err('k должно быть целым числом от 1 до 50.')
        cand, t, g, c = pool_for_query(self.ix, q)
        feats = pair_features(self.ix, q, cand, t, g, c)
        proba = self.ranker.predict_proba(pd.DataFrame(feats, columns=PAIR_FEATURES)[self.feats])[:, 1]
        score = proba * (1 - self.lam * self.pop_norm[cand])
        order = np.argsort(-score)
        out, rest = [], []
        for j in order:
            card = self._card(int(cand[j]))
            card['prob'] = float(proba[j])
            if explain:
                card['why'] = explain_pair(self.ix, self.df, q, int(cand[j]))
            if not use_threshold or proba[j] >= self.thr:
                card['low_confidence'] = False
                out.append(card)
            else:
                card['low_confidence'] = True
                rest.append(card)
            if len(out) >= k:
                break
        out = out[:k]
        if len(out) < min(self.MIN_ITEMS, k):      # мало уверенных -> добираем лучшими остальными с пометкой
            out += rest[:min(self.MIN_ITEMS, k) - len(out)]
        res = {'ok': True, 'error': None, 'query': self._card(q), 'results': out}
        if not out:
            res['note'] = 'Нет рекомендаций.'
        elif any(r['low_confidence'] for r in out):
            res['note'] = 'Для этой игры мало уверенных рекомендаций: часть выдачи помечена как «низкая уверенность».'
        return res

    def _card(self, i):
        r = self.df.iloc[i]
        return {'game_id': int(i), 'title': r['title'], 'price': float(r['Price']),
                'genres': ', '.join(r['genres_list']), 'rating': float(r['positive_ratio']),
                'released': str(r['release_date'].date()) if pd.notna(r['release_date']) else '',
                'snippet': re.sub(r'\s+', ' ', r['about'])[:220]}
