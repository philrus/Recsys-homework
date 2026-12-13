import json

import numpy as np
import pandas as pd


def by_user(frame):
    """Собирает индексы объектов по пользователям."""
    return {
        user: group.to_numpy(dtype="int32")
        for user, group in frame.groupby("user_id", sort=False)["item"]
    }


def user_pool(anchors, seen, neighbors, allowed, scores, limit):
    """Максимум каждого балла по опорам. Первый балл задаёт общий пул top-M."""
    anchors = np.asarray(anchors, dtype="int32")
    i, pos = np.nonzero(allowed[anchors])
    anchor = anchors[i]
    items, inverse = np.unique(neighbors[anchor, pos], return_inverse=True)
    best = np.full((len(scores), len(items)), -np.inf, dtype="float32")
    for row, matrix in zip(best, scores):
        np.maximum.at(row, inverse, matrix[anchor, pos])
    unseen = np.flatnonzero(~np.isin(items, seen))
    order = np.lexsort((items[unseen], -best[0, unseen]))
    selected = unseen[order[:limit]]
    return items[selected], best[:, selected]


def candidate_recall(anchors, seen, targets, neighbors, allowed, als, limit):
    recalls = []
    for user, positives in targets.items():
        items, _ = user_pool(anchors.get(user, []), seen[user], neighbors, allowed, [als], limit)
        recalls.append(np.isin(positives, items).mean())
    return np.mean(recalls)


def build_top10(events, neighbors, als, relevance, attractiveness, likes, limit):
    """Готовит все выдачи по известной истории до открытия тестовых оценок."""
    seen = by_user(events)
    anchors = by_user(events[events["rating"] == 1])
    popular = np.argsort(-likes, kind="stable")
    raw = neighbors >= 0
    accepted = np.isfinite(relevance)
    results = {}
    short = {}
    for user, known in seen.items():
        sources = anchors.get(user, [])
        before, _ = user_pool(sources, known, neighbors, raw, [als], limit)
        pool, scores = user_pool(
            sources, known, neighbors, accepted, [als, relevance, attractiveness], limit,
        )
        # Среди первых len(known) + 10 популярных есть минимум 10 непросмотренных.
        head = popular[:len(known) + 10]
        baseline = head[~np.isin(head, known)][:10]
        variants = {
            "Популярность": baseline,
            "iALS без фильтра": before[:10],
            "iALS с фильтром": pool[:10],
            "Релевантность": pool[np.lexsort((pool, -scores[1]))[:10]],
            "Аттрактивность": pool[np.lexsort((pool, -scores[2]))[:10]],
        }
        short[user] = len(pool) < 10
        for name, items in variants.items():
            if len(items) < 10:
                extra = baseline[~np.isin(baseline, items)]
                variants[name] = np.concatenate([items, extra])[:10]
        results[user] = variants
    return results, seen, short


def group_ndcg(frame, score, k=10):
    """NDCG по одинаковым группам с позитивами и негативами."""
    keys = ["user_id", "anchor"]
    ordered = frame.sort_values([score, "candidate"], ascending=[False, True])
    groups = ordered.groupby(keys, sort=False)
    ranks = groups.cumcount().to_numpy() + 1
    gains = np.where(ranks <= k, ordered["rating"] / np.log2(ranks + 1), 0)
    dcg = ordered.assign(gain=gains).groupby(keys, sort=False)["gain"].sum()
    positives = groups["rating"].sum()
    mixed = (positives > 0) & (positives < groups.size())
    ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
    idcg = ideal[positives[mixed].clip(upper=k).to_numpy() - 1]
    return dcg[mixed] / idcg


def ndcg_recall(recs, targets, k):
    """IDCG и знаменатель Recall учитывают все допустимые позитивы пользователя."""
    hits = np.isin(recs[:k], targets)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = hits @ discounts[:len(hits)]
    return dcg / discounts[:min(k, len(targets))].sum(), hits.sum() / len(targets)


def test_targets(path, catalog, seen):
    """Открывает отложенные словари после формирования всех рекомендаций."""
    users = pd.read_csv(path, usecols=["userId", "testRatings"], dtype=str)
    targets = {}
    total = outside = repeated = empty = 0
    for user, raw in users.itertuples(index=False, name=None):
        user = int(user)
        ratings = json.loads(raw.replace("'", '"'))
        positives = [int(item) for item, rating in ratings.items() if rating == 1]
        total += len(positives)
        empty += int(not positives)
        ids = catalog.get_indexer(positives)
        outside += int((ids < 0).sum())
        ids = ids[ids >= 0]
        known = np.isin(ids, seen[user])
        repeated += int(known.sum())
        if (~known).any():
            targets[user] = ids[~known]
    report = {
        "Пользователи в подвыборке": len(users),
        "Без исходных позитивов": empty,
        "Потеряли все цели после исключений": len(users) - empty - len(targets),
        "Пользователи для оценки": len(targets),
        "Исходные позитивы": total,
        "Вне каталога": outside,
        "Уже встречались в train": repeated,
        "Допустимые цели": sum(map(len, targets.values())),
    }
    return targets, pd.Series(report, name="Количество")
