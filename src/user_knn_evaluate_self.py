# Validation locale : tester la contribution des voisins

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfTransformer


def create_data_matrix(data, user_ids, item_ids):
    pairs = data[["u", "i"]].drop_duplicates()

    rows = user_ids.get_indexer(pairs["u"])
    columns = item_ids.get_indexer(pairs["i"])
    values = np.ones(len(pairs), dtype=np.float32)

    return csr_matrix(
        (values, (rows, columns)),
        shape=(len(user_ids), len(item_ids))
    )


def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


def recommend(scores, item_ids, popular_items, k=10):
    positions = np.argsort(-scores, kind="stable")[:k]
    reco = [int(item_ids[p]) for p in positions if scores[p] > 0]

    for item_id in popular_items:
        if len(reco) == k:
            break
        if item_id not in reco:
            reco.append(int(item_id))

    return reco


def average_precision_at_k(actual, predicted, k=10):
    actual = set(actual)

    if not actual:
        return 0.0

    hits = 0
    score = 0.0
    seen = set()

    for rank, item_id in enumerate(predicted[:k], start=1):
        if item_id in actual and item_id not in seen:
            hits += 1
            score += hits / rank

        seen.add(item_id)

    return score / min(k, len(actual))


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")

alpha = 3.0
n_neighbors = 100
beta_values = [1.0]
train_fractions = [0.7, 0.8]

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

result_rows = []
coverage = {}

for train_fraction in train_fractions:
    train_mask = (
        (time_rank <= train_fraction)
        | (n_timestamps == 1)
    )

    train_data = ordered.loc[
        train_mask, ["u", "i", "t"]
    ].copy()

    validation_data = ordered.loc[
        ~train_mask, ["u", "i", "t"]
    ].copy()

    ground_truth = (
        validation_data.groupby("u")["i"].agg(set).to_dict()
    )

    if not ground_truth:
        raise ValueError(
            "Aucun utilisateur évaluable pour cette coupure."
        )

    # Vérifier la chronologie pour chaque utilisateur
    first_validation = validation_data.groupby("u")["t"].min()

    last_training = (
        train_data.groupby("u")["t"]
        .max()
        .reindex(first_validation.index)
    )

    if not (last_training < first_validation).all():
        raise ValueError(
            "La séparation ne respecte pas la chronologie."
        )

    coverage[train_fraction] = len(ground_truth)

    data_matrix = create_data_matrix(
        train_data, user_ids, item_ids
    )

    # Profils IDF identiques pour les quatre essais
    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())

    profiles = data_matrix.multiply(
        idf.idf_ ** alpha
    ).tocsr()

    similarity = cosine_similarity(
        profiles, dense_output=False
    )

    similarity = cosine_similarity(
        profiles, dense_output=False
    )

    # Inclure explicitement la similarité avec soi-même
    similarity.setdiag(1.0)
    similarity.eliminate_zeros()

    print("Diagonale moyenne :", similarity.diagonal().mean())
    popular_items = (
        train_data["i"].value_counts().head(10).index.tolist()
    )

    totals = {beta: 0.0 for beta in beta_values}

    for user_id, actual in ground_truth.items():
        user_index = user_ids.get_loc(user_id)
        neighbor_row = similarity.getrow(user_index)

        # Sélectionner les mêmes voisins pour toutes les valeurs de beta
        if neighbor_row.nnz > n_neighbors:
            positions = np.argsort(
                -neighbor_row.data,
                kind="stable"
            )[n_neighbors:]

            neighbor_row.data[positions] = 0
            neighbor_row.eliminate_zeros()

        for beta in beta_values:
            # Modifier uniquement la contribution des voisins sélectionnés
            weighted_row = neighbor_row.copy()
            weighted_row.data = weighted_row.data ** beta

            # La normalisation utilise les nouveaux poids
            scores = user_based_predict(
                data_matrix, weighted_row
            )

            predicted = recommend(
                scores, item_ids, popular_items
            )

            totals[beta] += average_precision_at_k(
                actual, predicted
            )

    for beta, total in totals.items():
        result_rows.append({
            "train_fraction": train_fraction,
            "beta": beta,
            "MAP@10": total / len(ground_truth)
        })


raw_results = pd.DataFrame(result_rows)

results = raw_results.pivot(
    index="beta",
    columns="train_fraction",
    values="MAP@10"
).rename(columns={
    0.7: "MAP_70_30",
    0.8: "MAP_80_20"
})

results.columns.name = None

results["moyenne"] = results[
    ["MAP_70_30", "MAP_80_20"]
].mean(axis=1)

results = (
    results.reset_index()
    .sort_values("moyenne", ascending=False)
)

print(
    f"Utilisateurs évalués : "
    f"70/30={coverage[0.7]}, 80/20={coverage[0.8]}"
)

print(results.round(5).to_string(index=False))