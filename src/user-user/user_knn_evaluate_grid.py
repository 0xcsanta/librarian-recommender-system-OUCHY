# Validation locale : recherche conjointe alpha et nombre de voisins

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

    reco = [
        int(item_ids[position])
        for position in positions
        if scores[position] > 0
    ]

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

# Paramètres à comparer
neighbor_values = [20, 50, 100, 200, 500]
alpha_values = [2.0, 3.0, 4.0]
train_fractions = [0.7, 0.8]

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

# Préparer les rangs temporels de chaque utilisateur
ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

result_rows = []
coverage = {}

for train_fraction in train_fractions:
    # Garder les historiques à un seul instant dans l’apprentissage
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

    # Livres distincts à retrouver pour chaque utilisateur
    ground_truth = (
        validation_data.groupby("u")["i"].agg(set).to_dict()
    )

    if not ground_truth:
        raise ValueError(
            "Aucun utilisateur évaluable pour cette coupure."
        )

    # Vérifier l’ordre temporel dans chaque historique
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

    # Recalculer les informations uniquement sur l’apprentissage
    data_matrix = create_data_matrix(
        train_data, user_ids, item_ids
    )

    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())

    popular_items = (
        train_data["i"].value_counts().head(10).index.tolist()
    )

    for alpha in alpha_values:
        profiles = data_matrix.multiply(
            idf.idf_ ** alpha
        ).tocsr()

        similarity = cosine_similarity(
            profiles, dense_output=False
        )

        similarity.setdiag(0)
        similarity.eliminate_zeros()

        totals = {n: 0.0 for n in neighbor_values}

        for user_id, actual in ground_truth.items():
            user_index = user_ids.get_loc(user_id)
            original_row = similarity.getrow(user_index)

            neighbor_order = np.argsort(
                -original_row.data, kind="stable"
            )

            # Réutiliser les calculs lorsque les voisins sont identiques
            cached_ap = {}

            for n_neighbors in neighbor_values:
                effective_n = min(
                    n_neighbors, original_row.nnz
                )

                if effective_n not in cached_ap:
                    similarity_row = original_row.copy()

                    if similarity_row.nnz > n_neighbors:
                        positions = neighbor_order[n_neighbors:]
                        similarity_row.data[positions] = 0
                        similarity_row.eliminate_zeros()

                    # Les scores utilisent toujours la matrice binaire
                    scores = user_based_predict(
                        data_matrix, similarity_row
                    )

                    predicted = recommend(
                        scores, item_ids, popular_items
                    )

                    cached_ap[effective_n] = average_precision_at_k(
                        actual, predicted
                    )

                totals[n_neighbors] += cached_ap[effective_n]

        for n_neighbors, total in totals.items():
            result_rows.append({
                "train_fraction": train_fraction,
                "alpha": alpha,
                "n_neighbors": n_neighbors,
                "MAP@10": total / len(ground_truth)
            })


# Comparer les deux coupures pour chaque couple de paramètres
raw_results = pd.DataFrame(result_rows)

results = raw_results.pivot(
    index=["alpha", "n_neighbors"],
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