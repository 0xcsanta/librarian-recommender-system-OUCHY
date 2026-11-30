# Fusion Nathan : V12 user-user + item-item final de Clement
# Choix du poids sur la validation commune, puis test et soumission Kaggle

import os
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def create_matrix(data, weight_column=None, dtype=np.float32):
    pairs = data.drop_duplicates(["u", "i"])

    values = (
        np.ones(len(pairs), dtype=dtype)
        if weight_column is None
        else pairs[weight_column].to_numpy(dtype=dtype)
    )

    return csr_matrix(
        (
            values,
            (
                user_ids.get_indexer(pairs["u"]),
                item_ids.get_indexer(pairs["i"])
            )
        ),
        shape=(len(user_ids), len(item_ids))
    )


def normalize_scores(scores):
    values = np.maximum(
        np.asarray(scores, dtype=np.float64), 0
    )
    maximum = values.max(axis=-1, keepdims=True)

    return values / np.where(maximum > 0, maximum, 1)


def recommander(scores, populaires):
    positions = np.flatnonzero(scores > 0)
    order = np.argsort(-scores[positions], kind="stable")[:10]
    reco = [int(item_ids[p]) for p in positions[order]]

    for item_id in populaires:
        if len(reco) == 10:
            break
        if item_id not in reco:
            reco.append(int(item_id))

    return reco


def metriques_user(predits, vrais):
    vrais = set(vrais)
    bons, ap, premier = 0, 0.0, 0
    seen = set()

    for rang, item_id in enumerate(predits[:10], start=1):
        if item_id in vrais and item_id not in seen:
            bons += 1
            ap += bons / rang

            if premier == 0:
                premier = rang

        seen.add(item_id)

    return np.array([
        ap / min(10, len(vrais)),
        bons / 10,
        bons / len(vrais),
        float(bons > 0),
        1 / premier if premier else 0.0
    ])


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    os.replace(temporary, path)


def apprendre(data):
    binary = create_matrix(data)

    pairs = data.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    age = (data["t"].max() - pairs["dernier"]) / 86400
    pairs["poids"] = pairs["frequence"] * 0.5 ** (age / 180)

    user_matrix = create_matrix(pairs, "poids")

    # V12 : IDF sur les emprunts
    # 100 voisins, puissance 3, poids propre 1
    active_rows = np.flatnonzero(np.diff(binary.indptr) > 0)

    idf = TfidfTransformer(norm=None).fit(
        binary[active_rows].copy()
    )
    profiles = binary.multiply(idf.idf_).tocsr()

    weights = cosine_similarity(profiles, dense_output=False)
    weights.setdiag(1.0)
    weights.eliminate_zeros()

    for row in range(weights.shape[0]):
        start, end = weights.indptr[row:row + 2]

        if end - start > 100:
            remove = np.argsort(
                -weights.data[start:end], kind="stable"
            )[100:]

            weights.data[start + remove] = 0

    weights.eliminate_zeros()
    weights.data = weights.data ** 3.0

    predictions = weights.dot(user_matrix).tocsr()

    for row in range(weights.shape[0]):
        start, end = predictions.indptr[row:row + 2]
        predictions.data[start:end] /= (
            abs(weights.getrow(row)).sum() + 1e-9
        )

    # Item-item de Clement : 70% emprunts, 30% TF-IDF
    # Demi-vie de 180 jours
    item_similarity = cosine_similarity(
        binary.astype(np.float64).T,
        dense_output=False
    )

    item_similarity = (
        0.7 * item_similarity + 0.3 * text_similarity
    )
    item_matrix = create_matrix(
        pairs, "poids", dtype=np.float64
    )

    return {
        "user_predictions": predictions,
        "user_profiles": user_matrix.dot(embeddings),
        "item_matrix": item_matrix,
        "item_similarity": item_similarity,
        "populaires": (
            data["i"].value_counts().head(10).index.tolist()
        )
    }


def scores_modeles(models, positions):
    scores_cf = normalize_scores(
        models["user_predictions"][positions].toarray()
    )

    scores_embeddings = normalize_scores(
        models["user_profiles"][positions].dot(embeddings.T)
    )

    # Score complet de la V12, puis normalisation pour la fusion
    scores_user = normalize_scores(
        0.9 * scores_cf + 0.1 * scores_embeddings
    )

    scores_item = normalize_scores(
        models["item_matrix"][positions]
        .dot(models["item_similarity"]).toarray()
    )

    return scores_user, scores_item


def evaluer_fusion(apprentissage, cible, poids_user, checkpoint):
    verite = cible.groupby("u")["i"].agg(set).to_dict()
    users = list(verite)

    if not users:
        raise ValueError("Aucun utilisateur evaluable.")

    totals = np.zeros(
        (len(poids_user), len(metric_names)),
        dtype=np.float64
    )
    done = 0

    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            totals = saved["totals"]
            done = int(saved["done"])

        if (
            totals.shape != (len(poids_user), len(metric_names))
            or not 0 <= done <= len(users)
        ):
            raise ValueError(
                "Sauvegarde de progression incompatible."
            )

    cold = len(set(users) - set(apprentissage["u"]))

    print(
        f"{len(poids_user)} poids | {len(users)} utilisateurs, "
        f"dont {cold} sans historique"
    )
    print(
        f"Reprise : {done}/{len(users)} utilisateurs deja traites"
    )

    if done < len(users):
        models = apprendre(apprentissage)
        positions = user_ids.get_indexer(users)

        for start in range(done, len(users), batch_size):
            stop = min(start + batch_size, len(users))

            scores_user, scores_item = scores_modeles(
                models, positions[start:stop]
            )

            for offset, user in enumerate(users[start:stop]):
                for index, poids in enumerate(poids_user):
                    scores = (
                        poids * scores_user[offset]
                        + (1 - poids) * scores_item[offset]
                    )

                    reco = recommander(
                        scores, models["populaires"]
                    )

                    totals[index] += metriques_user(
                        reco, verite[user]
                    )

            temporary = checkpoint.with_suffix(".tmp")

            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle, totals=totals, done=stop
                )

            os.replace(temporary, checkpoint)

            if stop % 1024 == 0 or stop == len(users):
                print(
                    f"  {stop}/{len(users)} utilisateurs "
                    "traites et sauvegardes"
                )

    return pd.DataFrame([
        {
            "poids_user": poids,
            **dict(zip(
                metric_names, totals[index] / len(users)
            ))
        }
        for index, poids in enumerate(poids_user)
    ])


metric_names = [
    "MAP@10", "Precision@10", "Recall@10",
    "HitRate@10", "MRR@10"
]

poids_validation = [index / 20 for index in range(21)]
batch_size = 64

interactions_path = Path("data/cleaned/interactions.csv")
items_path = Path("data/cleaned/items.csv")
embeddings_path = Path("data/embeddings.npy")
ids_path = Path("data/embeddings_item_ids.npy")
submission_path = Path("data/raw/sample_submission.csv")

interactions = pd.read_csv(interactions_path).sort_values(
    ["u", "t"]
)
items_raw = pd.read_csv(items_path)
submission = pd.read_csv(
    submission_path, usecols=["user_id"]
)

if not items_raw["i"].is_unique:
    raise ValueError(
        "Les identifiants des livres doivent etre uniques."
    )

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items_raw["i"].unique()))

submission_positions = user_ids.get_indexer(
    submission["user_id"]
)

if (submission_positions < 0).any():
    raise ValueError(
        "Certains utilisateurs de la soumission sont sans historique."
    )

items = items_raw.iloc[
    pd.Index(items_raw["i"]).get_indexer(item_ids)
].reset_index(drop=True)

items["text"] = items["text"].fillna("")

vectors = np.load(embeddings_path, allow_pickle=False)

if (
    vectors.ndim != 2
    or vectors.shape[0] != len(items)
    or vectors.shape[1] == 0
):
    raise ValueError(
        "Taille des embeddings incompatible avec le catalogue."
    )

if not np.isfinite(vectors).all():
    raise ValueError(
        "Les embeddings contiennent des valeurs non finies."
    )

source_ids = pd.Index(
    np.load(ids_path, allow_pickle=False)
    if ids_path.exists()
    else items_raw["i"].to_numpy()
)

if len(source_ids) != len(items) or not source_ids.is_unique:
    raise ValueError("Identifiants des embeddings incorrects.")

order = source_ids.get_indexer(item_ids)

if (order < 0).any():
    raise ValueError(
        "Certains livres manquent dans les embeddings."
    )

embeddings = vectors[order].astype(np.float32, copy=False)

signature = hashlib.sha256()

for path in [
    Path(__file__), interactions_path, items_path,
    embeddings_path, submission_path
]:
    signature.update(path.read_bytes())

if ids_path.exists():
    signature.update(ids_path.read_bytes())

output_dir = (
    Path("data/evaluation")
    / f"fusion_nathan_{signature.hexdigest()[:12]}"
)
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Dossier des resultats : {output_dir}")

# Meme coupure globale que l'evaluation commune
rank = interactions["t"].rank(pct=True)

train = interactions.loc[rank <= 0.7].copy()
validation = interactions.loc[
    (rank > 0.7) & (rank <= 0.8)
].copy()
test = interactions.loc[rank > 0.8].copy()
train_validation = interactions.loc[rank <= 0.8].copy()

if any(data.empty for data in [train, validation, test]):
    raise ValueError("Une periode d'evaluation est vide.")

if not (
    train["t"].max() < validation["t"].min()
    and validation["t"].max() < test["t"].min()
):
    raise ValueError(
        "Les periodes ne sont pas strictement chronologiques."
    )

for name, data in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:
    dates = pd.to_datetime(data["t"], unit="s", utc=True)

    print(
        f"{name} : {len(data)} lignes | "
        f"{dates.min()} -> {dates.max()}"
    )

mots_vides = [
    "de", "la", "le", "les", "des", "du", "et", "en", "un", "une", "au", "aux",
    "dans", "pour", "sur", "par", "avec", "sans", "ou", "qui", "que", "ce", "ces",
    "cette", "son", "sa", "ses", "leur", "leurs", "est", "sont", "il", "elle",
    "ils", "elles", "on", "nous", "vous", "je", "tu", "ne", "pas", "plus",
    "comme", "entre", "sous", "chez", "se", "the", "and", "of", "in", "to",
    "for", "with", "an", "by", "from", "at", "is", "und", "der", "die", "das",
    "den", "dem", "ein", "eine", "im", "zu", "von", "mit", "für", "auf",
    "aus", "zur", "zum"
]

tfidf = TfidfVectorizer(
    stop_words=mots_vides, min_df=2
)

text_similarity = cosine_similarity(
    tfidf.fit_transform(items["text"]),
    dense_output=False
)

# 1. Choisir le poids uniquement sur la validation
print("\nGrille de 21 poids sur la VALIDATION :")

resultats_validation = evaluer_fusion(
    train,
    validation,
    poids_validation,
    output_dir / "validation_progress.npz"
).sort_values(
    ["MAP@10", "poids_user"],
    ascending=[False, False],
    kind="stable"
)

save_csv(
    resultats_validation,
    output_dir / "fusion_nathan_validation.csv"
)

print(
    resultats_validation.round(5).to_string(index=False)
)

meilleur_poids = float(
    resultats_validation.iloc[0]["poids_user"]
)

print(
    f"\nPoids fige avant le test : "
    f"user={meilleur_poids:.2f}, "
    f"item={1-meilleur_poids:.2f}"
)

# 2. Comparer les deux modeles seuls et la fusion retenue sur le test
print("\nComparaison sur le TEST :")

resultats_test = evaluer_fusion(
    train_validation,
    test,
    [1.0, 0.0, meilleur_poids],
    output_dir / "test_progress.npz"
)

resultats_test.insert(
    0,
    "modele",
    [
        "V12 user-user seul",
        "Item-item final seul",
        "Fusion Nathan"
    ]
)

save_csv(
    resultats_test,
    output_dir / "fusion_nathan_test.csv"
)

print(resultats_test.round(5).to_string(index=False))

settings = {
    "poids_user": meilleur_poids,
    "poids_item": 1 - meilleur_poids,
    "selection": "validation globale 70/10/20",
    "MAP_validation": float(
        resultats_validation.iloc[0]["MAP@10"]
    ),
    "user": {
        "idf_alpha": 1,
        "n_voisins": 100,
        "puissance": 3,
        "poids_soi": 1,
        "demi_vie": 180,
        "poids_embeddings": 0.1,
        "demi_vie_embeddings": 180
    },
    "item": {
        "beta_emprunts": 0.7,
        "beta_tfidf": 0.3,
        "demi_vie": 180
    },
    "fin_train_utc": pd.to_datetime(
        train["t"].max(), unit="s", utc=True
    ).isoformat(),
    "fin_validation_utc": pd.to_datetime(
        validation["t"].max(), unit="s", utc=True
    ).isoformat(),
    "periodes_utc": {
        name: {
            "debut": pd.to_datetime(
                data["t"].min(), unit="s", utc=True
            ).isoformat(),
            "fin": pd.to_datetime(
                data["t"].max(), unit="s", utc=True
            ).isoformat(),
            "n_lignes": len(data)
        }
        for name, data in [
            ("train", train),
            ("validation", validation),
            ("test", test)
        ]
    }
}

(output_dir / "choix_validation.json").write_text(
    json.dumps(settings, indent=2),
    encoding="utf-8"
)

# 3. Reapprendre sur tout l'historique et generer la soumission
print("\nApprentissage sur tout l'historique pour la soumission...")

models = apprendre(interactions)
recommandations = []

for start in range(0, len(submission), batch_size):
    stop = min(start + batch_size, len(submission))

    scores_user, scores_item = scores_modeles(
        models, submission_positions[start:stop]
    )

    for offset in range(stop - start):
        scores = (
            meilleur_poids * scores_user[offset]
            + (1 - meilleur_poids) * scores_item[offset]
        )

        reco = recommander(scores, models["populaires"])

        if len(reco) != 10:
            raise ValueError(
                "Impossible de produire dix recommandations distinctes."
            )

        recommandations.append(" ".join(map(str, reco)))

submission["recommendation"] = recommandations

Path("submission").mkdir(exist_ok=True)
submission.to_csv(
    "submission/fusion_user_item.csv",
    index=False
)

print(submission.head())
print(
    "Soumission enregistree : "
    "submission/fusion_user_item.csv"
)