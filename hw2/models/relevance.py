import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tfidf(texts):
    return TfidfVectorizer(
        min_df=2, max_df=0.5, max_features=60_000, sublinear_tf=True, dtype=np.float32,
    ).fit_transform(texts)


def body_tfidf(path, catalog):
    ids = []

    def documents():
        chunks = pd.read_csv(path, usecols=["itemId", "content"], chunksize=500)
        for chunk in chunks:
            ids.extend(chunk["itemId"])
            yield from chunk["content"].fillna("")

    matrix = tfidf(documents())
    return matrix[pd.Index(ids).get_indexer(catalog)]


def cosines(matrix, left, right, batch_size=4096):
    result = np.empty(len(left), dtype="float32")
    for start in range(0, len(left), batch_size):
        sl = slice(start, start + batch_size)
        products = matrix[left[sl]].multiply(matrix[right[sl]])
        result[sl] = np.asarray(products.sum(axis=1)).ravel()
    return result


def title_similarities(titles, neighbors):
    result = np.zeros(neighbors.shape, dtype="float32")
    for start in range(0, len(neighbors), 256):
        block = neighbors[start:start + 256]
        row, position = np.nonzero(block >= 0)
        result[start + row, position] = cosines(titles, start + row, block[row, position])
    return result


def sample_pairs(neighbors, als_sim, title_sim, bodies, seed):
    # Каждая опора принадлежит одной части. Убираем зеркальные пары на границах.
    rng = np.random.default_rng(seed)
    anchors = rng.permutation(np.flatnonzero((neighbors >= 0).any(axis=1)))[:3000]
    n_fit, n_cal = 3 * len(anchors) // 5, 4 * len(anchors) // 5
    row, pos = np.nonzero(neighbors[anchors] >= 0)
    a = anchors[row]
    b = neighbors[a, pos]
    part = np.where(row < n_fit, "fit", np.where(row < n_cal, "cal", "holdout"))
    keep = ~(((part == "fit") & np.isin(b, anchors[n_fit:]))
             | ((part == "cal") & np.isin(b, anchors[n_cal:])))
    a, b, pos, part = a[keep], b[keep], pos[keep], part[keep]
    return pd.DataFrame({
        "anchor": a, "candidate": b, "part": part,
        "als_sim": als_sim[a, pos], "title_sim": title_sim[a, pos],
        "body_sim": cosines(bodies, a, b),
    })


def fit_filter(pairs, seed):
    columns = ["als_sim", "title_sim"]
    fit = pairs[pairs["part"] == "fit"]
    cal = pairs[pairs["part"] == "cal"]
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    model.fit(fit[columns].to_numpy(), fit["label"])
    proba = model.predict_proba(cal[columns].to_numpy())[:, 1]
    precision, recall, thresholds = precision_recall_curve(cal["label"], proba)
    precision, recall = precision[:-1], recall[:-1]
    quality = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return model, thresholds[quality.argmax()]


def relevance_scores(model, neighbors, als_sim, title_sim):
    scores = np.full(neighbors.shape, -np.inf, dtype="float32")
    for start in range(0, len(neighbors), 512):
        row, pos = np.nonzero(neighbors[start:start + 512] >= 0)
        if len(row):
            a = row + start
            features = np.column_stack([als_sim[a, pos], title_sim[a, pos]])
            scores[a, pos] = model.predict_proba(features)[:, 1]
    return scores
