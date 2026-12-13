import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


def observed_pairs(anchors, heldout, neighbors, accepted):
    """Пример возникает, только если пользователь действительно оценил кандидата."""
    ratings = np.full(len(neighbors), -1, dtype="int8")
    rows = []
    for user, data in heldout.groupby("user_id", sort=False):
        if user not in anchors:
            continue
        items = data["item"].to_numpy()
        ratings[items] = data["rating"].to_numpy()
        source = anchors[user]
        labels = ratings[neighbors[source]]
        i, pos = np.nonzero(accepted[source] & (labels >= 0))
        if len(i):
            rows.append(pd.DataFrame({
                "user_id": user, "anchor": source[i], "pos": pos,
                "candidate": neighbors[source[i], pos], "rating": labels[i, pos],
            }))
        ratings[items] = -1
    return pd.concat(rows, ignore_index=True)


def item_stats(history, n_items):
    items = history["item"].to_numpy()
    views = np.bincount(items, minlength=n_items)
    likes = np.bincount(items, weights=history["rating"], minlength=n_items)
    prior = history["rating"].mean()
    rate = (likes + 20 * prior) / (views + 20)
    return views, likes, rate


def fit_attractiveness(train, neighbors, als, titles, relevance, stats, seed):
    views, likes, rate = stats

    def features(anchor, pos):
        candidate = neighbors[anchor, pos]
        return np.column_stack([
            als[anchor, pos], titles[anchor, pos], relevance[anchor, pos],
            views[candidate], likes[candidate], rate[candidate],
            likes[anchor], rate[anchor],
        ]).astype("float32")

    model = CatBoostClassifier(
        iterations=120, depth=5, learning_rate=0.08, loss_function="Logloss",
        random_seed=seed, thread_count=2, verbose=False, allow_writing_files=False,
    )
    x = features(train["anchor"].to_numpy(), train["pos"].to_numpy())
    model.fit(x, train["rating"])

    scores = np.full(neighbors.shape, -np.inf, dtype="float32")
    for start in range(0, len(neighbors), 2048):
        row, pos = np.nonzero(np.isfinite(relevance[start:start + 2048]))
        if len(row):
            anchor = start + row
            scores[anchor, pos] = model.predict_proba(features(anchor, pos))[:, 1]
    return scores
