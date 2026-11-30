# Comparer la V10, les embeddings seuls et leurs combinaisons

import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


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

    for row in range(weights.shape[0]):
        start, end = weights.indptr[row:row + 2]

        if end - start > 500:
            remove = np.argsort(
                -weights.data[start:end], kind="stable"
            )[500:]

            weights.data[start + remove] = 0

    weights.eliminate_zeros()

    # Beta de la V10
    weights.data = weights.data ** 3.0

    # Gamma de la V10
    for row in range(weights.shape[0]):
        start, end = weights.indptr[row:row + 2]
        own = weights.indices[start:end] == row
        weights.data[start:end][own] *= 3.0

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


# Mettre les scores CF et contenu sur une echelle comparable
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
        index=["modele", "profil", "poids_embedding"],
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


mix_values = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
profile_values = ["binaire", "frequence_recence"]
train_fractions = [0.7, 0.8]
batch_size = 64

interactions_path = Path("data/cleaned/interactions.csv")
items_path = Path("data/cleaned/items.csv")
index_path = Path("data/embeddings/index.csv")

interactions = pd.read_csv(interactions_path)
items = pd.read_csv(items_path)
index = pd.read_csv(index_path)

catalogue_hash = hashlib.sha256(
    items_path.read_bytes()
).hexdigest()

if not index["catalogue_sha256"].eq(catalogue_hash).all():
    raise ValueError(
        "Le catalogue a change : relance src/item_embeddings.py."
    )

# Reprendre uniquement des evaluations du meme script et des memes donnees
signature = hashlib.sha256()

for path in [
    Path(__file__), interactions_path, items_path, index_path
]:
    signature.update(path.read_bytes())

for filename in index["path"]:
    signature.update(Path(filename).read_bytes())

output_dir = (
    Path("data/evaluation")
    / f"hybride_embeddings_{signature.hexdigest()[:12]}"
)
output_dir.mkdir(parents=True, exist_ok=True)

raw_path = output_dir / "scores_bruts.csv"
key_columns = [
    "train_fraction", "modele", "profil", "poids_embedding"
]

if raw_path.exists():
    previous = pd.read_csv(raw_path, float_precision="round_trip")
    records = previous.to_dict("records")
    completed = set(
        previous[key_columns].itertuples(index=False, name=None)
    )
else:
    records, completed = [], set()

n_configs = 1 + len(index) * len(profile_values) * len(mix_values)

print(f"Grille : {n_configs} configurations sur 2 coupures")
print(
    f"Evaluations deja sauvegardees : "
    f"{len(completed)}/{n_configs * 2}"
)
print(f"Dossier des resultats : {output_dir}")

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

for fraction in train_fractions:
    if sum(key[0] == fraction for key in completed) == n_configs:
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

    binary = create_data_matrix(train, user_ids, item_ids)

    pairs = train.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    age = (train["t"].max() - pairs["dernier"]) / 86400
    pairs["poids"] = pairs["frequence"] * 0.5 ** (age / 730)

    weighted = create_data_matrix(
        pairs, user_ids, item_ids, "poids"
    )

    cf_predictions = predict_v10(binary, weighted)

    profile_matrices = {
        "binaire": binary,
        "frequence_recence": weighted
    }

    popular = train["i"].value_counts().head(10).index.tolist()
    users = list(ground_truth)
    positions = user_ids.get_indexer(users)

    # Evaluer la V10 seule comme reference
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

    for model_row in index.itertuples(index=False):
        with np.load(model_row.path, allow_pickle=False) as saved:
            if not np.array_equal(
                saved["item_ids"], item_ids.to_numpy()
            ):
                raise ValueError(
                    "Identifiants des embeddings incompatibles "
                    "avec le catalogue."
                )

            vectors = saved["vectors"]

        for profile_name, profile_matrix in profile_matrices.items():
            pending = [
                mix for mix in mix_values
                if (
                    fraction,
                    model_row.modele,
                    profile_name,
                    mix
                ) not in completed
            ]

            if not pending:
                continue

            # Profil construit uniquement avec l'historique d'apprentissage
            user_profiles = normalize(
                profile_matrix.dot(vectors), norm="l2"
            )

            totals = {mix: 0.0 for mix in pending}

            # Calculer par petits lots pour limiter la memoire utilisee
            for start in range(0, len(users), batch_size):
                stop = min(start + batch_size, len(users))
                batch_positions = positions[start:stop]

                cf_scores = normalize_scores(
                    cf_predictions[batch_positions].toarray()
                )

                # Produit scalaire de vecteurs normalises = similarite cosinus
                content_scores = normalize_scores(
                    user_profiles[batch_positions].dot(vectors.T)
                )

                for offset, user in enumerate(users[start:stop]):
                    for mix in pending:
                        scores = (
                            (1 - mix) * cf_scores[offset]
                            + mix * content_scores[offset]
                        )

                        predicted = recommend(
                            scores, item_ids, popular
                        )

                        totals[mix] += average_precision_at_k(
                            ground_truth[user], predicted
                        )

            for mix, total in totals.items():
                key = (
                    fraction,
                    model_row.modele,
                    profile_name,
                    mix
                )

                record = dict(zip(key_columns, key))
                record["MAP@10"] = total / len(users)

                records.append(record)
                completed.add(key)

            save_progress(records, output_dir)

            print(
                f"{len(completed)}/{n_configs * 2} sauvegardees | "
                f"coupe={fraction:.0%}, {model_row.modele}, "
                f"profil={profile_name}"
            )

results = save_progress(records, output_dir)

print("\nReference V10 :")
print(
    results.loc[results["modele"] == "V10"]
    .round(5).to_string(index=False)
)

print("\n20 meilleures configurations :")
print(results.head(20).round(5).to_string(index=False))

print(
    f"\nClassement complet : {output_dir / 'classement.csv'}"
)