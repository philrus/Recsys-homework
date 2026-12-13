import faiss
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


def fit_ials(history, catalog, seed, factors=32, iterations=12, alpha=20):
    """Обучает iALS по положительной части истории. Столбцы соответствуют catalog."""
    likes = history.loc[history["rating"] == 1]
    users, user_ids = pd.factorize(likes["user_id"], sort=True)
    items = catalog.get_indexer(likes["item_id"])
    confidence = np.full(len(likes), 1 + alpha, dtype="float32")
    matrix = csr_matrix((confidence, (users, items)), shape=(len(user_ids), len(catalog)))
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(
            factors=factors, regularization=0.1, iterations=iterations,
            random_state=seed, use_gpu=False, num_threads=1,
        )
        model.fit(matrix, show_progress=False)
    return model.item_factors, matrix.getnnz(axis=0) > 0


def hnsw_lists(vectors, warm, limit, graph_degree=16, ef_build=80, ef_search=120):
    """Возвращает индексы соседей и косинусы. Ячейки с -1 обозначают пустое место."""
    rows = np.flatnonzero(warm & (np.linalg.norm(vectors, axis=1) > 0))
    neighbors = np.full((len(vectors), limit), -1, dtype="int32")
    scores = np.zeros_like(neighbors, dtype="float32")
    if len(rows) < 2:
        return neighbors, scores

    x = np.ascontiguousarray(vectors[rows], dtype="float32")
    faiss.normalize_L2(x)
    faiss.omp_set_num_threads(1)
    index = faiss.IndexHNSWFlat(x.shape[1], graph_degree, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_build
    index.hnsw.efSearch = max(ef_search, limit + 1)
    index.add(x)
    distances, positions = index.search(x, min(limit + 1, len(x)))
    for i, row in enumerate(rows):
        chosen = np.flatnonzero((positions[i] >= 0) & (positions[i] != i))[:limit]
        neighbors[row, :len(chosen)] = rows[positions[i, chosen]]
        scores[row, :len(chosen)] = distances[i, chosen]
    return neighbors, scores
