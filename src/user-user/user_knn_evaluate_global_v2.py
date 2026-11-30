# Recherche globale du user-user CF avec sauvegarde et reprise

import os
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfTransformer


def create_data_matrix(data, user_ids, item_ids, weight_column=None):
    pairs = data.drop_duplicates(["u", "i"])
    rows = user_ids.get_indexer(pairs["u"])
    columns = item_ids.get_indexer(pairs["i"])

    values = (
        np.ones(len(pairs), dtype=np.float32)
        if weight_column is None
        else pairs[weight_column].to_numpy(dtype=np.float32)
    )

    return csr_matrix(
        (values, (rows, columns)),
        shape=(len(user_ids), len(item_ids))
    )


# Meme formule de prediction que dans nos versions precedentes
def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


def recommend(scores, item_ids, popular_items, k=10):
    # Trier seulement les scores positifs, avec le meme departage des egalites
    positions = np.flatnonzero(scores > 0)
    order = np.argsort(-scores[positions], kind="stable")[:k]
    reco = [int(item_ids[p]) for p in positions[order]]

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

    hits, score = 0, 0.0
    seen = set()

    for rank, item_id in enumerate(predicted[:k], start=1):
        if item_id in actual and item_id not in seen:
            hits += 1
            score += hits / rank
        seen.add(item_id)

    return score / min(k, len(actual))


# Selectionner les voisins une seule fois pour chaque limite
def keep_neighbors(similarity, n_neighbors):
    neighbors = similarity.copy()

    for row in range(neighbors.shape[0]):
        start, end = neighbors.indptr[row:row + 2]

        if end - start > n_neighbors:
            remove = np.argsort(
                -neighbors.data[start:end], kind="stable"
            )[n_neighbors:]

            neighbors.data[start + remove] = 0

    neighbors.eliminate_zeros()
    return neighbors


# Remplacer le fichier seulement lorsque l'ecriture est terminee
def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    os.replace(temporary, path)


def save_progress(records, raw_path, ranking_path, key_columns, cuts):
    raw = pd.DataFrame(records)
    save_csv(raw, raw_path)

    ranking = raw.pivot(
        index=key_columns[1:],
        columns="train_fraction",
        values="MAP@10"
    ).reindex(columns=cuts).dropna()

    # Classer uniquement les configurations terminees sur les deux coupures
    ranking["moyenne"] = ranking[cuts].mean(axis=1)

    ranking = ranking.rename(columns={
        0.7: "MAP_70_30",
        0.8: "MAP_80_20"
    })

    ranking.columns.name = None
    ranking = ranking.reset_index().sort_values(
        "moyenne", ascending=False
    )

    save_csv(ranking, ranking_path)
    return ranking


# Grille de recherche
alpha_values = [1.0, 1.5, 2.0]
neighbor_values = [100, 200, 500]
beta_values = [2.0, 3.0, 4.0]
half_life_values = [180, 365, 730, np.inf]
gamma_values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
train_fractions = [0.7, 0.8]

# Demi-vie infinie : frequence seule, sans decroissance temporelle
# Gamma=1 : contribution propre actuelle
# Gamma=0 : contribution propre nulle

interactions_path = Path("data/cleaned/interactions.csv")
items_path = Path("data/cleaned/items.csv")

interactions = pd.read_csv(interactions_path)
items = pd.read_csv(items_path, usecols=["i"])

# Un dossier distinct si le script ou les donnees changent
signature = hashlib.sha256()

for path in [Path(__file__), interactions_path, items_path]:
    signature.update(path.read_bytes())

output_dir = (
    Path("data/evaluation")
    / f"user_knn_global_{signature.hexdigest()[:12]}"
)

output_dir.mkdir(parents=True, exist_ok=True)

raw_path = output_dir / "scores_bruts.csv"
ranking_path = output_dir / "classement.csv"

key_columns = [
    "train_fraction",
    "alpha",
    "n_neighbors",
    "beta",
    "demi_vie",
    "gamma"
]

requested = set(product(
    train_fractions,
    alpha_values,
    neighbor_values,
    beta_values,
    half_life_values,
    gamma_values
))

# Charger les evaluations deja sauvegardees
if raw_path.exists():
    previous = pd.read_csv(raw_path, float_precision="round_trip")
    records = previous.to_dict("records")
    completed = set(
        previous[key_columns].itertuples(index=False, name=None)
    )
else:
    records = []
    completed = set()

print(
    f"Grille : {len(requested) // len(train_fractions)} configurations "
    f"sur {len(train_fractions)} coupures"
)
print(
    f"Evaluations deja sauvegardees : "
    f"{len(completed)}/{len(requested)}"
)
print(f"Dossier des resultats : {output_dir}")

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

for train_fraction in train_fractions:
    if not any(
        key[0] == train_fraction
        for key in requested - completed
    ):
        continue

    train_mask = (time_rank <= train_fraction) | (n_timestamps == 1)

    train_data = ordered.loc[train_mask, ["u", "i", "t"]].copy()
    validation_data = ordered.loc[~train_mask, ["u", "i", "t"]].copy()

    ground_truth = validation_data.groupby("u")["i"].agg(set).to_dict()

    if not ground_truth:
        raise ValueError("Aucun utilisateur evaluable pour cette coupure.")

    first_validation = validation_data.groupby("u")["t"].min()
    last_training = (
        train_data.groupby("u")["t"].max()
        .reindex(first_validation.index)
    )

    if not (last_training < first_validation).all():
        raise ValueError("La separation ne respecte pas la chronologie.")

    print(
        f"Apprentissage {train_fraction:.0%} : "
        f"{len(ground_truth)} utilisateurs"
    )

    # Toutes les representations sont calculees sur l'apprentissage
    pairs = train_data.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    pairs["age_jours"] = (
        train_data["t"].max() - pairs["dernier"]
    ) / 86400

    data_matrix = create_data_matrix(pairs, user_ids, item_ids)

    matrices = {}

    for half_life in half_life_values:
        pairs["poids"] = (
            pairs["frequence"]
            * 0.5 ** (pairs["age_jours"] / half_life)
        )

        matrices[half_life] = create_data_matrix(
            pairs, user_ids, item_ids, "poids"
        )

    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())

    popular_items = (
        train_data["i"].value_counts().head(10).index.tolist()
    )

    for alpha in alpha_values:
        if not any(
            key[:2] == (train_fraction, alpha)
            for key in requested - completed
        ):
            continue

        profiles = data_matrix.multiply(idf.idf_ ** alpha).tocsr()
        similarity = cosine_similarity(profiles, dense_output=False)

        similarity.setdiag(1.0)
        similarity.eliminate_zeros()

        for n_neighbors in neighbor_values:
            if not any(
                key[:3] == (train_fraction, alpha, n_neighbors)
                for key in requested - completed
            ):
                continue

            neighbors = keep_neighbors(similarity, n_neighbors)

            for beta in beta_values:
                weights = neighbors.copy()
                weights.data = weights.data ** beta

                for half_life, matrix in matrices.items():
                    pending = [
                        gamma for gamma in gamma_values
                        if (
                            train_fraction,
                            alpha,
                            n_neighbors,
                            beta,
                            half_life,
                            gamma
                        ) not in completed
                    ]

                    if not pending:
                        continue

                    totals = {gamma: 0.0 for gamma in pending}

                    for user_id, actual in ground_truth.items():
                        user_index = user_ids.get_loc(user_id)
                        base_row = weights.getrow(user_index)

                        for gamma in pending:
                            weighted_row = base_row.copy()

                            own_position = (
                                weighted_row.indices == user_index
                            )
                            weighted_row.data[own_position] *= gamma
                            weighted_row.eliminate_zeros()

                            scores = user_based_predict(
                                matrix, weighted_row
                            )

                            predicted = recommend(
                                scores, item_ids, popular_items
                            )

                            totals[gamma] += average_precision_at_k(
                                actual, predicted
                            )

                    # Sauvegarder chaque lot termine
                    for gamma, total in totals.items():
                        key = (
                            train_fraction,
                            alpha,
                            n_neighbors,
                            beta,
                            half_life,
                            gamma
                        )

                        record = dict(zip(key_columns, key))
                        record["MAP@10"] = total / len(ground_truth)

                        records.append(record)
                        completed.add(key)

                    results = save_progress(
                        records,
                        raw_path,
                        ranking_path,
                        key_columns,
                        train_fractions
                    )

                    print(
                        f"{len(completed)}/{len(requested)} sauvegardees | "
                        f"coupe={train_fraction:.0%}, alpha={alpha:g}, "
                        f"voisins={n_neighbors}, beta={beta:g}, "
                        f"demi-vie={half_life}"
                    )

results = save_progress(
    records,
    raw_path,
    ranking_path,
    key_columns,
    train_fractions
)

reference = results.loc[
    (results["alpha"] == 1.5)
    & (results["n_neighbors"] == 200)
    & (results["beta"] == 3)
    & (results["demi_vie"] == 365)
    & (results["gamma"] == 1)
]

print("\nReference V9 :")
print(reference.round(5).to_string(index=False))

print("\n20 meilleures configurations :")
print(results.head(20).round(5).to_string(index=False))

print(f"\nClassement complet : {ranking_path}")