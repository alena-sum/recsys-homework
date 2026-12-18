from collections import defaultdict
from dataclasses import replace
from itertools import islice
from math import log1p

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import stable_key


def anchors_for(data, user, final=False, max_anchors=30):
    parts = [data['histories'][user]]
    if final:
        parts += [data['training'][user], data['validation'][user]]
    return tuple([item for part in parts for item, label in part.items() if label][-max_anchors:])


def attr_features(pair):
    return (*pair.features, pair.relevance)


def fit_attraction(lists, data, seed):
    features, labels = [], []
    for u, name in enumerate(data['users']):
        if stable_key(seed, 'ranker', name)[0] % 2:
            continue
        ratings = data['training'][u]
        for anchor in anchors_for(data, u):
            pairs = [p for p in lists[anchor] if p.item in ratings]
            features.extend(attr_features(pair) for pair in pairs)
            labels.extend(ratings[pair.item] for pair in pairs)
    model = fit_boost(features, labels, seed, 'аттрактивности')
    scores = iter(model.predict_proba([attr_features(p) for pairs in lists for p in pairs])[:, 1])
    scored = [[replace(pair, attraction=float(next(scores))) for pair in pairs] for pairs in lists]
    return scored, dict(pairs=len(labels), positives=sum(labels))


def fit_boost(features, labels, seed, stage):
    if len(set(labels)) != 2:
        raise ValueError(f'В обучении {stage} нет двух классов. Проверьте выборку и покрытие.')
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15,
                                           learning_rate=.08, random_state=seed)
    return model.fit(np.asarray(features), labels)


def ndcg(items, targets, k=10):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    hits = np.fromiter((item in targets for item in items[:k]), dtype=float)
    return float(np.dot(hits, discounts[:len(hits)]) / discounts[:min(k, len(targets))].sum())


def evaluate_attraction(lists, data):
    rel_scores, attr_scores = [], []
    observed_pairs, observed_groups = 0, 0
    for u, ratings in enumerate(data['validation']):
        for anchor in anchors_for(data, u):
            pairs = [p for p in lists[anchor] if p.item in ratings]
            if not pairs:
                continue
            observed_pairs += len(pairs)
            observed_groups += 1
            targets = {p.item for p in pairs if ratings[p.item] == 1}
            if not targets or len(targets) == len(pairs):
                continue
            ordered_rel = sorted(pairs, key=lambda p: (-p.relevance, p.item))
            ordered_attr = sorted(pairs, key=lambda p: (-p.attraction, p.item))
            rel_scores.append(ndcg([p.item for p in ordered_rel], targets))
            attr_scores.append(ndcg([p.item for p in ordered_attr], targets))
    report = [dict(variant=name, groups=len(scores), observed_groups=observed_groups,
                   observed_pairs=observed_pairs,
                   ndcg_at_10=float(np.mean(scores)) if scores else np.nan)
              for name, scores in [('Релевантность', rel_scores), ('Аттрактивность', attr_scores)]]
    return pd.DataFrame(report)


def seen_items(data, user, final):
    if final:
        return {data['item_index'][item] for item in data['known'][user]
                if item in data['item_index']}
    return data['histories'][user].keys()


def candidate_pool(lists, data, user, limit, final=False):
    seen = seen_items(data, user, final)
    pairs_by_item = defaultdict(list)
    for anchor in anchors_for(data, user, final):
        for pair in lists[anchor]:
            if pair.item not in seen:
                pairs_by_item[pair.item].append(pair)
    rows = []
    for item, pairs in pairs_by_item.items():
        relevances = [pair.relevance for pair in pairs]
        attractions = [pair.attraction for pair in pairs]
        row = (max(relevances), max(attractions), sum(relevances) / len(pairs),
               sum(attractions) / len(pairs), log1p(len(pairs)),
               log1p(data['popularity'][item]), log1p(len(seen)))
        rows.append((item, row))
    return sorted(rows, key=lambda row: (-row[1][0], row[0]))[:limit]


def fit_ranker(lists, data, seed, limit):
    features, labels = [], []
    for user, name in enumerate(data['users']):
        if not stable_key(seed, 'ranker', name)[0] % 2:
            continue
        ratings = data['training'][user]
        for item, row in candidate_pool(lists, data, user, limit):
            if item in ratings:
                features.append(row)
                labels.append(ratings[item])
    return fit_boost(features, labels, seed, 'финального ранжирования'), dict(
        pairs=len(labels), positives=sum(labels))


def candidate_recall(before, after, data, limit):
    targets = {u: {item for item, label in ratings.items() if label}
               for u, ratings in enumerate(data['validation'])}
    targets = {u: items for u, items in targets.items() if items}
    rows = []
    for title, lists in [('До фильтра', before), ('После фильтра', after)]:
        pools = {u: candidate_pool(lists, data, u, limit) for u in targets}
        recalls = [len({item for item, _ in pools[u]} & items) / len(items)
                   for u, items in targets.items()]
        rows.append(dict(variant=title, limit=limit, users=len(targets),
                         mean_candidates=np.mean(list(map(len, pools.values()))) if pools else np.nan,
                         recall_at_m=np.mean(recalls) if recalls else np.nan))
    return pd.DataFrame(rows)


def evaluate_final(before, filtered, ranker, data, targets, limit):
    if not targets:
        raise ValueError('Нет допустимых положительных объектов для итоговой оценки.')
    popularity = sorted(range(len(data['items'])), key=lambda i: (-data['popularity'][i], i))
    scores = defaultdict(list)
    for user, labels in targets.items():
        seen = seen_items(data, user, final=True)
        popular = list(islice((i for i in popularity if i not in seen), 10))
        unfiltered = candidate_pool(before, data, user, limit, final=True)
        pool = candidate_pool(filtered, data, user, limit, final=True)
        by_attr = sorted(pool, key=lambda row: (-row[1][1], row[0]))
        if pool:
            prediction = ranker.predict_proba([row for _, row in pool])[:, 1]
            boosted = [i for (i, _), _ in sorted(zip(pool, prediction),
                                                key=lambda row: (-row[1], row[0][0]))]
        else:
            boosted = []
        variants = {'Популярность': popular, 'i2i без фильтра': [i for i, _ in unfiltered],
                    'i2i по релевантности': [i for i, _ in pool],
                    'i2i по аттрактивности': [i for i, _ in by_attr], 'i2i + бустинг': boosted}
        for name, items in variants.items():
            top = items[:10]
            assert len(top) == len(set(top)) and not seen.intersection(top)
            scores[name].append((ndcg(top, labels), len(set(top) & labels) / len(labels), len(top)))
    return pd.DataFrame([dict(variant=name, ndcg_at_10=np.mean(values, axis=0)[0],
                              recall_at_10=np.mean(values, axis=0)[1],
                              mean_length=np.mean(values, axis=0)[2], users=len(values))
                         for name, values in scores.items()])


def list_example(before, after, data, count=4):
    def counts(anchor):
        kept = after[anchor]
        moved = sum(p.item != q.item for p, q in zip(
            kept[:count], sorted(kept, key=lambda p: (-p.attraction, p.item))[:count]))
        return min(count, len(before[anchor]) - len(kept)), moved

    anchor = max(range(len(before)), key=counts)
    kept = after[anchor]
    kept_ids = {p.item for p in kept}
    sections = [
        ('Удалено фильтром', [p for p in before[anchor] if p.item not in kept_ids][:count]),
        ('По релевантности', kept[:count]),
        ('По аттрактивности', sorted(kept, key=lambda p: (-p.attraction, p.item))[:count]),
    ]
    def title(i):
        return data['meta'].title.iloc[i] or data['items'][i]
    return title(anchor), pd.DataFrame([
        dict(variant=name, position=rank, item=title(pair.item), relevance=pair.relevance,
             attraction=pair.attraction if name != 'Удалено фильтром' else np.nan,
             lexical=pair.lexical, semantic=pair.semantic)
        for name, pairs in sections for rank, pair in enumerate(pairs, 1)
    ])
