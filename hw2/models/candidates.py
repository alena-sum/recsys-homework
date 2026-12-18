from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import normalize

from .data import stable_key


@dataclass(frozen=True)
class Pair:
    item: int
    features: tuple
    lexical: float
    semantic: float
    relevance: float = 0.0
    attraction: float = 0.0


def text_vectors(meta, seed):
    coverage = meta.title.ne('') | meta.body.ne('')
    if coverage.sum() < 5:
        raise ValueError('Мало текстов. Проверьте поля title/text в item_meta.gz.')
    texts = meta.title + ' ' + meta.title + ' ' + meta.body.str.slice(0, 1500)
    lexical = TfidfVectorizer(ngram_range=(1, 2), max_features=40000,
                              dtype=np.float32).fit_transform(texts)
    semantic_input = TfidfVectorizer(analyzer='char', ngram_range=(3, 5),
                                     max_features=40000, dtype=np.float32).fit_transform(texts)
    n_components = min(64, min(semantic_input.shape) - 1)
    encoder = TruncatedSVD(n_components, algorithm='arpack', random_state=seed)
    semantic = normalize(encoder.fit_transform(semantic_input.astype(np.float64)))
    if not np.isfinite(semantic).all():
        raise ValueError('Получены некорректные текстовые векторы.')
    return lexical.tocsr(), semantic, texts.str.strip().str.len().to_numpy()


def top_indices(scores, count, exclude):
    scores = np.asarray(scores)
    eligible = np.flatnonzero(scores > 0)
    eligible = eligible[eligible != exclude]
    if len(eligible) > count:
        cutoff = np.partition(scores[eligible], -count)[-count]
        higher = eligible[scores[eligible] > cutoff]
        tied = eligible[scores[eligible] == cutoff]
        eligible = np.r_[higher, tied[:count - len(higher)]]
    return eligible[np.lexsort((eligible, -scores[eligible]))]


def item_graph(histories, n_items, neighbors):
    users, items = zip(*[(u, item) for u, hist in enumerate(histories)
                         for item, label in hist.items() if label])
    interactions = sparse.csr_matrix((np.ones(len(items), dtype=np.float32), (users, items)),
                                      shape=(len(histories), n_items))
    normal = normalize(interactions, norm='l2', axis=0).tocsr()
    similarities = (normal.T @ normal).tocsr()
    rows, cols, values = [], [], []
    for item in range(n_items):
        row = similarities.getrow(item)
        order = np.lexsort((row.indices, -row.data))
        order = [k for k in order if row.indices[k] != item][:neighbors]
        rows.extend([item] * len(order))
        cols.extend(row.indices[order])
        values.extend(row.data[order])
    graph = sparse.csr_matrix((values, (rows, cols)), shape=(n_items, n_items),
                              dtype=np.float32)
    isolated = np.asarray(graph.sum(axis=1)).ravel() == 0
    graph = graph + sparse.diags(isolated.astype(np.float32))
    return normalize(graph, norm='l1', axis=1).tocsr()


def build_lists(data, seed, neighbors=50, steps=4, restart=.25):
    meta = data['meta']
    n_items = len(meta)
    lexical, semantic, lengths = text_vectors(meta, seed)
    graph = item_graph(data['histories'], n_items, neighbors)
    degree = np.log1p([data['popularity'][i] for i in range(n_items)])
    lists = []
    for start in range(0, n_items, 96):
        anchors = np.arange(start, min(start + 96, n_items))
        origin = np.zeros((len(anchors), n_items), dtype=np.float32)
        origin[np.arange(len(anchors)), anchors] = 1
        walk = origin.copy()
        for _ in range(steps):
            walk = restart * origin + (1 - restart) * (graph.T @ walk.T).T
        words = (lexical[anchors] @ lexical.T).toarray()
        for row, anchor in enumerate(anchors):
            walk_top = top_indices(walk[row], neighbors, anchor)
            text_top = top_indices(words[row], neighbors, anchor)
            graph_rank = {item: 1 / rank for rank, item in enumerate(walk_top, 1)}
            text_rank = {item: 1 / rank for rank, item in enumerate(text_top, 1)}
            candidates = sorted(graph_rank.keys() | text_rank.keys())
            pairs = []
            for item in candidates:
                features = (float(walk[row, item]), graph_rank.get(item, 0), text_rank.get(item, 0),
                            degree[anchor], degree[item],
                            min(lengths[anchor], lengths[item]) / max(1, lengths[anchor], lengths[item]))
                pair = Pair(item, features, float(words[row, item]),
                            float(semantic[anchor] @ semantic[item]))
                pairs.append(pair)
            lists.append(pairs)
    return lists


def pair_split(anchor, item, seed):
    value = stable_key(seed, *sorted((anchor, item)))[0] % 10
    return 'train' if value < 6 else 'validation' if value < 8 else 'holdout'


def fit_relevance(lists, data, seed):
    keys = data['items']
    rows = [(anchor, pair) for anchor, pairs in enumerate(lists) for pair in pairs]
    splits = np.array([pair_split(keys[a], keys[p.item], seed) for a, p in rows])
    features = np.array([p.features for _, p in rows])
    lexical = np.array([p.lexical for _, p in rows])
    semantic = np.array([p.semantic for _, p in rows])
    with_text = np.array([p.features[-1] > 0 for _, p in rows])
    teacher_fit = (splits == 'train') & with_text
    if not teacher_fit.any():
        raise ValueError('Нет обучающих пар с текстом для разметки релевантности.')
    lex_cut = max(.08, float(np.quantile(lexical[teacher_fit], .65)))
    sem_cut = max(.20, float(np.quantile(semantic[teacher_fit], .65)))
    labels = (lexical >= lex_cut) & (semantic >= sem_cut)
    if np.unique(labels[teacher_fit]).size != 2:
        raise ValueError('Пороговая разметка релевантности дала только один класс.')
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15,
                                           learning_rate=.10, random_state=seed)
    model.fit(features[teacher_fit], labels[teacher_fit])
    scores = model.predict_proba(features)[:, 1]
    validation = (splits == 'validation') & with_text
    if not validation.any():
        raise ValueError('Нет валидационных пар с текстом для выбора порога.')
    options = []
    for threshold in (0., .10, .20, .30, .40, .50, .60, .70, .80, .90):
        keep = (scores >= threshold) & validation
        hits = np.sum(keep & labels)
        precision = hits / max(1, keep.sum())
        recall = hits / max(1, np.sum(validation & labels))
        f_score = 1.25 * precision * recall / max(1e-12, .25 * precision + recall)
        options.append(dict(threshold=threshold, precision=precision,
                            recall=recall, f_half=f_score, kept=int(keep.sum())))
    winner = max(options, key=lambda row: (row['f_half'], row['recall'], -row['threshold']))
    threshold = winner['threshold']
    scored = [[] for _ in lists]
    for (anchor, pair), score in zip(rows, scores):
        scored[anchor].append(replace(pair, relevance=float(score)))
    for pairs in scored:
        pairs.sort(key=lambda pair: (-pair.relevance, pair.item))
    filtered = [[p for p in pairs if p.relevance >= threshold] for pairs in scored]
    holdout = (splits == 'holdout') & with_text
    report = []
    for name, mask, lists_to_measure in (
        ('До фильтра', holdout, scored), ('После фильтра', holdout & (scores >= threshold), filtered)
    ):
        report.append(dict(variant=name, labeled_pairs=int(mask.sum()),
                           related_share=float(labels[mask].mean()) if mask.any() else np.nan,
                           mean_length=np.mean(list(map(len, lists_to_measure)))))
    return scored, filtered, pd.DataFrame(report), pd.DataFrame(options), (lex_cut, sem_cut, threshold)
