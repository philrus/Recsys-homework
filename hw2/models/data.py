import gzip
import hashlib
import json

import numpy as np
import pandas as pd


def iter_train_ratings(path):
    """Читает по одному пользователю и его словарь обучающих оценок."""
    chunks = pd.read_csv(
        path, usecols=["userId", "trainRatings"], dtype=str, chunksize=500
    )
    for chunk in chunks:
        for user_id, raw in chunk.itertuples(index=False, name=None):
            # В этом CSV цифровые ключи словаря записаны в одинарных кавычках.
            yield user_id, json.loads(raw.replace("'", '"'))


def select_users(user_ids, n_users, seed):
    def key(user_id):
        return hashlib.sha256(f"{seed}:{user_id}".encode()).digest()

    return set(sorted(user_ids, key=key)[:n_users])


def write_sample(source, destination, users):
    """Копирует исходные словари выбранных пользователей, включая закрытый тест."""
    columns = ["userId", "trainRatings", "testRatings"]
    chunks = pd.read_csv(source, usecols=columns, dtype=str, chunksize=500)
    with gzip.open(destination, "wt", compresslevel=1, encoding="utf-8", newline="") as out:
        for i, chunk in enumerate(chunks):
            chunk.loc[chunk["userId"].isin(users), columns].to_csv(
                out, index=False, header=(i == 0)
            )


def split_train(path, seed):
    """Делит оценки каждого пользователя по хешу (seed, пользователь, статья)."""
    parts = []
    for user_id, ratings in iter_train_ratings(path):
        items = sorted(ratings, key=lambda item: hashlib.sha256(
            f"{seed}:{user_id}:{item}".encode()
        ).digest())
        n = len(items)
        a, b = 70 * n // 100, 85 * n // 100
        split = np.repeat([0, 1, 2], [a, b - a, n - b])
        parts.append(pd.DataFrame({
            "user_id": int(user_id),
            "item_id": np.asarray(items, dtype="int64"),
            "rating": np.fromiter((ratings[i] for i in items), dtype="int8", count=n),
            "split": pd.Categorical.from_codes(split, ["history", "fit", "valid"]),
        }))
    return pd.concat(parts, ignore_index=True)
