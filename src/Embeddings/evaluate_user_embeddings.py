# User-user V10 et embeddings Sentence-Transformers de Clement

import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity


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


# Calculer les predictions V10 en conservant une matrice creuse
def predict_v10(binary_matrix, weighted_matrix):
    idf = TfidfTransformer(norm=None).fit(binary_matrix.copy())
    profiles = binary_matrix.multiply(idf.idf_ ** 1.0).tocsr()

    weights = cosine_similarity(profiles, dense_output=False)
    weights.setdiag(1.0)
    weights.eliminate_zeros()

    # Garder les 500 meilleures similarites
    for row in range(weights.shape[0]):
        start, end = weights.indptr[row:row + 2]

        if end - start > 500:
            remove = np.argsort(
                -weights.data[start:end], kind="stable"
            )[500:]

            weights.data[start + remove] = 0

    weights.eliminate_zeros()
    weights.data = weights.data ** 3.0  # beta de la V10

    # Renforcer la contribution propre
    for row in range(weights.shape[0]):
        start, end = weights.indptr[row:row + 2]
        own = weights.indices[start:end] == row
        weights.data[start:end][own] *= 3.0  # gamma de la V10

    predictions = weights.dot(weighted_matrix).tocsr()

    for row in range(weights.shape[0]):
        start, end = predictions.indptr[row:row + 2]
        predictions.data[start:end] /= (
            abs(weights.getrow(row)).sum() + 1e-9
        )

    return predictions


def recommend(scores, item_ids, popular_items, k=10):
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


# Mettre les deux familles de scores sur une echelle comparable
def normalize_scores(scores):
    values = np.maximum(
        np.asarray(scores, dtype=np.float64), 0
    )
    maximum = values.max(axis=-1, keepdims=True)
    return values / np.where(maximum > 0, maximum, 1)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    os.replace(temporary, path)


def save_progress(records, output_dir):
    raw = pd.DataFrame(records)
    save_csv(raw, output_dir / "scores_bruts.csv")

    ranking = raw.pivot(
        index=["methode", "profil", "poids_embedding"],
        columns="train_fraction",
        values="MAP@10"
    ).reindex(columns=[0.7, 0.8]).dropna()

    ranking["moyenne"] = ranking[[0.7, 0.8]].mean(axis=1)

    ranking = ranking.rename(columns={
        0.7: "MAP_70_30",
        0.8: "MAP_80_20"
    })

    ranking.columns.name = None
    ranking = ranking.reset_index().sort_values(
        "moyenne", ascending=False
    )

    save_csv(ranking, output_dir / "classement.csv")
    return ranking


# La V10 reste fixe ; seule l'utilisation des embeddings change
addition_values = [
    0.01, 0.03, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0
]
mix_values = [
    0.01, 0.03, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75
]
half_life_values = [180, 365, 730]
train_fractions = [0.7, 0.8]
batch_size = 64

interactions_path = Path("data/cleaned/interactions.csv")
items_path = Path("data/cleaned/items.csv")
embeddings_path = Path("data/embeddings.npy")
ids_path = Path("data/embeddings_item_ids.npy")

if not embeddings_path.exists():
    raise FileNotFoundError(
        "Il manque data/embeddings.npy : "
        "lance src/Embeddings/embeddings.py."
    )

interactions = pd.read_csv(interactions_path)
items = pd.read_csv(items_path)
vectors = np.load(embeddings_path, allow_pickle=False)

if not items["i"].is_unique:
    raise ValueError("Les identifiants des livres doivent etre uniques.")

if (
    vectors.ndim != 2
    or vectors.shape[0] != len(items)
    or vectors.shape[1] == 0
):
    raise ValueError(
        "La taille des embeddings ne correspond pas au catalogue."
    )

if not np.isfinite(vectors).all():
    raise ValueError(
        "Les embeddings contiennent des valeurs non finies."
    )

# Le fichier de Clement suit l'ordre du CSV utilise pour le generer
# Si un fichier d'identifiants est disponible, utiliser cette correspondance
source_ids = (
    np.load(ids_path, allow_pickle=False)
    if ids_path.exists()
    else items["i"].to_numpy()
)

source_ids = pd.Index(source_ids)
item_ids = pd.Index(sorted(items["i"].unique()))

if len(source_ids) != len(items) or not source_ids.is_unique:
    raise ValueError(
        "Les identifiants associes aux embeddings sont incorrects."
    )

order = source_ids.get_indexer(item_ids)

if (order < 0).any():
    raise ValueError(
        "Certains livres du catalogue manquent dans les embeddings."
    )

vectors = vectors[order].astype(np.float32, copy=False)

# Un dossier distinct si le script ou les donnees changent
signature = hashlib.sha256()

for path in [
    Path(__file__), interactions_path, items_path, embeddings_path
]:
    signature.update(path.read_bytes())

if ids_path.exists():
    signature.update(ids_path.read_bytes())

output_dir = (
    Path("data/evaluation")
    / f"user_embeddings_clement_{signature.hexdigest()[:12]}"
)
output_dir.mkdir(parents=True, exist_ok=True)

raw_path = output_dir / "scores_bruts.csv"

key_columns = [
    "train_fraction", "methode", "profil", "poids_embedding"
]

profile_names = ["Binaire", "Frequence"] + [
    f"Frequence_recence_{half_life}j"
    for half_life in half_life_values
]

configs = [("V10", "CF", 0.0)]

for name in profile_names:
    configs.append(("Embeddings_seuls", name, 1.0))
    configs.extend(
        ("Addition", name, value)
        for value in addition_values
    )
    configs.extend(
        ("Melange_normalise", name, value)
        for value in mix_values
    )

# Reprendre les evaluations deja sauvegardees
if raw_path.exists():
    previous = pd.read_csv(raw_path, float_precision="round_trip")
    records = previous.to_dict("records")
    completed = set(
        previous[key_columns].itertuples(index=False, name=None)
    )
else:
    records, completed = [], set()

print(f"Grille : {len(configs)} configurations sur 2 coupures")
print(
    f"Evaluations deja sauvegardees : "
    f"{len(completed)}/{len(configs) * 2}"
)
print(f"Dossier des resultats : {output_dir}")

user_ids = pd.Index(sorted(interactions["u"].unique()))

ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

for fraction in train_fractions:
    if all(
        (fraction, *config) in completed
        for config in configs
    ):
        continue

    train_mask = (time_rank <= fraction) | (n_timestamps == 1)

    train = ordered.loc[train_mask, ["u", "i", "t"]].copy()
    validation = ordered.loc[~train_mask, ["u", "i", "t"]].copy()

    ground_truth = validation.groupby("u")["i"].agg(set).to_dict()

    if not ground_truth:
        raise ValueError("Aucun utilisateur evaluable.")

    first_validation = validation.groupby("u")["t"].min()
    last_training = (
        train.groupby("u")["t"].max()
        .reindex(first_validation.index)
    )

    if not (last_training < first_validation).all():
        raise ValueError(
            "La separation ne respecte pas la chronologie."
        )

    print(
        f"Apprentissage {fraction:.0%} : "
        f"{len(ground_truth)} utilisateurs"
    )

    # Profils construits uniquement avec les interactions d'apprentissage
    binary = create_data_matrix(train, user_ids, item_ids)

    pairs = train.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    age = (train["t"].max() - pairs["dernier"]) / 86400

    profile_matrices = {
        "Binaire": binary,
        "Frequence": create_data_matrix(
            pairs, user_ids, item_ids, "frequence"
        )
    }

    for half_life in half_life_values:
        pairs["poids"] = (
            pairs["frequence"] * 0.5 ** (age / half_life)
        )

        profile_matrices[
            f"Frequence_recence_{half_life}j"
        ] = create_data_matrix(
            pairs, user_ids, item_ids, "poids"
        )

    cf_predictions = predict_v10(
        binary, profile_matrices["Frequence_recence_730j"]
    )

    popular = train["i"].value_counts().head(10).index.tolist()
    users = list(ground_truth)
    positions = user_ids.get_indexer(users)

    # Evaluer la V10 seule
    baseline_key = (fraction, "V10", "CF", 0.0)

    if baseline_key not in completed:
        total = 0.0

        for user, position in zip(users, positions):
            scores = cf_predictions.getrow(
                position
            ).toarray().ravel()

            predicted = recommend(scores, item_ids, popular)

            total += average_precision_at_k(
                ground_truth[user], predicted
            )

        record = dict(zip(key_columns, baseline_key))
        record["MAP@10"] = total / len(users)

        records.append(record)
        completed.add(baseline_key)
        save_progress(records, output_dir)

    for profile_name, profile_matrix in profile_matrices.items():
        pending = [
            config for config in configs
            if config[1] == profile_name
            and (fraction, *config) not in completed
        ]

        if not pending:
            continue

        # Somme ponderee des embeddings des livres, comme chez Clement
        user_profiles = profile_matrix.dot(vectors)
        totals = {config: 0.0 for config in pending}

        for start in range(0, len(users), batch_size):
            stop = min(start + batch_size, len(users))
            batch_positions = positions[start:stop]

            cf_scores = cf_predictions[batch_positions].toarray()

            content_scores = user_profiles[
                batch_positions
            ].dot(vectors.T)

            cf_normalized = normalize_scores(cf_scores)
            content_normalized = normalize_scores(content_scores)

            for offset, user in enumerate(users[start:stop]):
                for config in pending:
                    method, _, weight = config

                    if method == "Embeddings_seuls":
                        scores = content_scores[offset]

                    elif method == "Addition":
                        scores = (
                            cf_scores[offset]
                            + weight * content_scores[offset]
                        )

                    else:
                        scores = (
                            (1 - weight) * cf_normalized[offset]
                            + weight * content_normalized[offset]
                        )

                    predicted = recommend(
                        scores, item_ids, popular
                    )

                    totals[config] += average_precision_at_k(
                        ground_truth[user], predicted
                    )

        for config, total in totals.items():
            key = (fraction, *config)
            record = dict(zip(key_columns, key))
            record["MAP@10"] = total / len(users)

            records.append(record)
            completed.add(key)

        save_progress(records, output_dir)

        print(
            f"{len(completed)}/{len(configs) * 2} sauvegardees | "
            f"coupe={fraction:.0%}, profil={profile_name}"
        )

results = save_progress(records, output_dir)

print("\nReference V10 :")
print(
    results.loc[results["methode"] == "V10"]
    .round(5).to_string(index=False)
)

print("\n20 meilleures configurations :")
print(results.head(20).round(5).to_string(index=False))

print(
    f"\nClassement complet : {output_dir / 'classement.csv'}"
)