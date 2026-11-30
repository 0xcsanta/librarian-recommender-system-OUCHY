# Validation du user-user CF : frequence, recence et combinaison des deux

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfTransformer


# Construire une matrice binaire ou ponderee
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


# Somme ponderee des interactions, normalisee comme dans le cours
def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


# Selectionner les meilleurs livres et completer avec les populaires
def recommend(scores, item_ids, popular_items, k=10):
    positions = np.argsort(-scores, kind="stable")[:k]
    reco = [int(item_ids[p]) for p in positions if scores[p] > 0]

    for item_id in popular_items:
        if len(reco) == k:
            break
        if item_id not in reco:
            reco.append(int(item_id))

    return reco


# Mesurer la qualite du classement pour un utilisateur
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


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv", usecols=["i"])

# Fixer les meilleurs parametres pour mesurer l'effet de la recence
neighbor_values = [200]
alpha_values = [3.0]
beta_values = [2.0]
half_life_values = [270, 365, 540, 730]
train_fractions = [0.7, 0.8]

# Correspondance entre les identifiants et les positions dans les matrices
user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

# Preparer les separations temporelles par utilisateur
ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

n_configs = (
    (2 + 2 * len(half_life_values))
    * len(neighbor_values) * len(alpha_values) * len(beta_values)
)

print(f"Grille : {n_configs} configurations sur {len(train_fractions)} coupures")

result_rows = []

for train_fraction in train_fractions:
    # Garder les historiques a un seul instant dans l'apprentissage
    train_mask = (time_rank <= train_fraction) | (n_timestamps == 1)

    train_data = ordered.loc[train_mask, ["u", "i", "t"]].copy()
    validation_data = ordered.loc[~train_mask, ["u", "i", "t"]].copy()

    # Les cibles sont les livres distincts de la validation
    ground_truth = validation_data.groupby("u")["i"].agg(set).to_dict()

    if not ground_truth:
        raise ValueError("Aucun utilisateur evaluable pour cette coupure.")

    # Verifier la chronologie pour chaque utilisateur evalue
    first_validation = validation_data.groupby("u")["t"].min()
    last_training = (
        train_data.groupby("u")["t"].max()
        .reindex(first_validation.index)
    )

    if not (last_training < first_validation).all():
        raise ValueError("La separation ne respecte pas la chronologie.")

    print(
        f"Apprentissage {train_fraction:.0%} : "
        f"{len(ground_truth)} utilisateurs evalues"
    )

    # Calculer les frequences et les dernieres dates sur l'apprentissage
    pairs = train_data.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    pairs["age_jours"] = (
        train_data["t"].max() - pairs["dernier"]
    ) / 86400

    # Deux premieres variantes : binaire et frequence seule
    data_matrix = create_data_matrix(pairs, user_ids, item_ids)

    matrices = {
        "Binaire": data_matrix,
        "Frequence": create_data_matrix(
            pairs, user_ids, item_ids, "frequence"
        )
    }

    # Ajouter la recence seule et sa combinaison avec la frequence
    for half_life in half_life_values:
        pairs["recence"] = 0.5 ** (pairs["age_jours"] / half_life)

        pairs["frequence_recence"] = (
            pairs["frequence"] * pairs["recence"]
        )

        matrices[f"Recence_{half_life}j"] = create_data_matrix(
            pairs, user_ids, item_ids, "recence"
        )

        matrices[f"Frequence_recence_{half_life}j"] = create_data_matrix(
            pairs, user_ids, item_ids, "frequence_recence"
        )

    # Calculer l'IDF et la popularite uniquement sur l'apprentissage
    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())

    popular_items = (
        train_data["i"].value_counts().head(10).index.tolist()
    )

    for alpha in alpha_values:
        # Les similarites restent basees sur la matrice binaire avec IDF
        profiles = data_matrix.multiply(idf.idf_ ** alpha).tocsr()
        similarity = cosine_similarity(profiles, dense_output=False)

        # Conserver la contribution de l'historique propre
        similarity.setdiag(1.0)
        similarity.eliminate_zeros()

        totals = {
            (name, n, beta): 0.0
            for name in matrices
            for n in neighbor_values
            for beta in beta_values
        }

        for user_id, actual in ground_truth.items():
            original_row = similarity.getrow(user_ids.get_loc(user_id))
            neighbor_order = np.argsort(
                -original_row.data, kind="stable"
            )

            for n_neighbors in neighbor_values:
                selected_row = original_row.copy()

                # Conserver les similarites les plus elevees
                if selected_row.nnz > n_neighbors:
                    selected_row.data[neighbor_order[n_neighbors:]] = 0
                    selected_row.eliminate_zeros()

                for beta in beta_values:
                    weighted_row = selected_row.copy()
                    weighted_row.data = weighted_row.data ** beta

                    # Comparer les matrices avec les memes voisins et poids
                    for name, matrix in matrices.items():
                        scores = user_based_predict(
                            matrix, weighted_row
                        )

                        predicted = recommend(
                            scores, item_ids, popular_items
                        )

                        totals[(name, n_neighbors, beta)] += (
                            average_precision_at_k(actual, predicted)
                        )

        for (name, n_neighbors, beta), total in totals.items():
            result_rows.append({
                "train_fraction": train_fraction,
                "representation": name,
                "alpha": alpha,
                "n_neighbors": n_neighbors,
                "beta": beta,
                "MAP@10": total / len(ground_truth)
            })

        print(f"  alpha={alpha:g} termine")


# Regrouper les scores des deux coupures dans un tableau
raw_results = pd.DataFrame(result_rows)

results = raw_results.pivot(
    index=["representation", "alpha", "n_neighbors", "beta"],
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

results = results.reset_index().sort_values(
    "moyenne", ascending=False
)

# Enregistrer les scores locaux pour le suivi des experiences
os.makedirs("data/evaluation", exist_ok=True)
output_path = "data/evaluation/user_knn_demi_vie_scores.csv"
results.to_csv(output_path, index=False)

# La reference est notre meilleure version actuelle
reference = results.loc[
    (results["representation"] == "Frequence")
    & (results["alpha"] == 3)
    & (results["n_neighbors"] == 200)
    & (results["beta"] == 2)
]

if not reference.empty:
    print("\nReference actuelle :")
    print(reference.round(5).to_string(index=False))

print("\nToutes les configurations :")
print(results.round(5).to_string(index=False))
print(f"\nTableau complet : {output_path}")