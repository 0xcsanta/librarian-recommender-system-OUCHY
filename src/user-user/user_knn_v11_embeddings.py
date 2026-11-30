# User-user V10 + embeddings de Clement : melange de scores normalises

import os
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


def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


def normalize_scores(scores):
    values = np.maximum(
        np.asarray(scores, dtype=np.float64), 0
    )
    maximum = values.max(axis=-1, keepdims=True)
    return values / np.where(maximum > 0, maximum, 1)


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv(
    "data/raw/sample_submission.csv",
    usecols=["user_id"]
)
vectors = np.load("data/embeddings.npy", allow_pickle=False)

alpha = 1.0
beta = 3.0
gamma = 3.0
n_neighbors = 500

demi_vie_cf = 730
demi_vie_embeddings = 180
poids_embedding = 0.10
batch_size = 64

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

# Associer les vecteurs aux identifiants avant de les reordonner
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

ids_path = Path("data/embeddings_item_ids.npy")

source_ids = pd.Index(
    np.load(ids_path, allow_pickle=False)
    if ids_path.exists()
    else items["i"].to_numpy()
)

if len(source_ids) != len(items) or not source_ids.is_unique:
    raise ValueError(
        "Les identifiants associes aux embeddings sont incorrects."
    )

order = source_ids.get_indexer(item_ids)

if (order < 0).any():
    raise ValueError("Certains livres manquent dans les embeddings.")

vectors = vectors[order].astype(np.float32, copy=False)

data_matrix = create_data_matrix(
    interactions, user_ids, item_ids
)

# Frequence et derniere date pour chaque paire utilisateur-livre
pairs = interactions.groupby(["u", "i"]).agg(
    frequence=("t", "size"),
    dernier=("t", "max")
).reset_index()

age_jours = (
    interactions["t"].max() - pairs["dernier"]
) / 86400

# V10 : frequence avec une demi-vie de 730 jours
pairs["poids_cf"] = (
    pairs["frequence"] * 0.5 ** (age_jours / demi_vie_cf)
)

cf_matrix = create_data_matrix(
    pairs, user_ids, item_ids, "poids_cf"
)

# Profil contenu : frequence avec une demi-vie de 180 jours
pairs["poids_embeddings"] = (
    pairs["frequence"]
    * 0.5 ** (age_jours / demi_vie_embeddings)
)

profile_matrix = create_data_matrix(
    pairs, user_ids, item_ids, "poids_embeddings"
)

user_profiles = profile_matrix.dot(vectors)

# Similarites de la V10 sur les profils binaires avec IDF
idf = TfidfTransformer(norm=None).fit(data_matrix.copy())
idf_matrix = data_matrix.multiply(idf.idf_ ** alpha).tocsr()

user_similarity = cosine_similarity(
    idf_matrix, dense_output=False
)
user_similarity.setdiag(1.0)
user_similarity.eliminate_zeros()

top_populaires = (
    interactions["i"].value_counts().head(10).index.tolist()
)

submission_positions = user_ids.get_indexer(
    submission["user_id"]
)

if (submission_positions < 0).any():
    raise ValueError(
        "Certains utilisateurs de la soumission sont sans historique."
    )

recommandations = []

# Calcul du contenu par lots pour limiter la memoire utilisee
for start in range(0, len(submission), batch_size):
    stop = min(start + batch_size, len(submission))
    positions = submission_positions[start:stop]

    content_scores = normalize_scores(
        user_profiles[positions].dot(vectors.T)
    )

    for offset, user_index in enumerate(positions):
        similarity_row = user_similarity.getrow(user_index)

        if similarity_row.nnz > n_neighbors:
            remove = np.argsort(
                -similarity_row.data, kind="stable"
            )[n_neighbors:]

            similarity_row.data[remove] = 0
            similarity_row.eliminate_zeros()

        similarity_row.data = similarity_row.data ** beta

        own_position = similarity_row.indices == user_index
        similarity_row.data[own_position] *= gamma
        similarity_row.eliminate_zeros()

        cf_scores = normalize_scores(
            user_based_predict(cf_matrix, similarity_row)
        )

        scores = (
            (1 - poids_embedding) * cf_scores
            + poids_embedding * content_scores[offset]
        )

        top_10 = np.argsort(-scores, kind="stable")[:10]

        reco = [
            int(item_ids[p])
            for p in top_10
            if scores[p] > 0
        ]

        for item_id in top_populaires:
            if len(reco) == 10:
                break
            if item_id not in reco:
                reco.append(int(item_id))

        recommandations.append(" ".join(map(str, reco)))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv(
    "submission/user_knn_v11_embeddings.csv",
    index=False
)

print(submission.head())