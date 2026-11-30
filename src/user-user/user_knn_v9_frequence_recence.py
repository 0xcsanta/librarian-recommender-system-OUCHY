# User-user CF : IDF et scores ponderes par frequence et recence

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


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv(
    "data/raw/sample_submission.csv",
    usecols=["user_id"]
)

# Parametres retenus apres la validation locale
alpha = 1.5
beta = 3.0
n_neighbors = 200
demi_vie = 365

# Correspondance entre les identifiants et les positions dans les matrices
user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

# Matrice binaire utilisee pour calculer les similarites
data_matrix = create_data_matrix(interactions, user_ids, item_ids)

# Calculer la frequence et la derniere date de chaque paire
pairs = interactions.groupby(["u", "i"]).agg(
    frequence=("t", "size"),
    dernier=("t", "max")
).reset_index()

# Le poids diminue de moitie tous les 365 jours
date_fin = interactions["t"].max()
pairs["age_jours"] = (date_fin - pairs["dernier"]) / 86400

pairs["poids"] = (
    pairs["frequence"] * 0.5 ** (pairs["age_jours"] / demi_vie)
)

# Matrice ponderee utilisee pour calculer les scores des livres
weighted_matrix = create_data_matrix(
    pairs, user_ids, item_ids, "poids"
)

# Donner davantage d'importance aux livres rares dans les profils
idf = TfidfTransformer(norm=None)
idf.fit(data_matrix.copy())

idf_matrix = data_matrix.multiply(idf.idf_ ** alpha).tocsr()

# Similarite cosinus entre les utilisateurs
user_similarity = cosine_similarity(
    idf_matrix, dense_output=False
)

# Conserver la contribution de l'historique propre
user_similarity.setdiag(1.0)
user_similarity.eliminate_zeros()

# Livres populaires pour completer les listes si necessaire
top_populaires = (
    interactions["i"].value_counts().head(10).index.tolist()
)

recommandations = []

for user in submission["user_id"]:
    user_index = user_ids.get_loc(user)
    similarity_row = user_similarity.getrow(user_index)

    # Conserver les similarites les plus elevees
    if similarity_row.nnz > n_neighbors:
        positions_to_remove = np.argsort(
            -similarity_row.data, kind="stable"
        )[n_neighbors:]

        similarity_row.data[positions_to_remove] = 0
        similarity_row.eliminate_zeros()

    # Renforcer la contribution des utilisateurs les plus similaires
    similarity_row.data = similarity_row.data ** beta

    # Calculer les scores avec les frequences et la recence
    scores = user_based_predict(weighted_matrix, similarity_row)

    top_10 = np.argsort(-scores, kind="stable")[:10]

    reco = [
        int(item_ids[position])
        for position in top_10
        if scores[position] > 0
    ]

    # Completer avec les populaires, sans repetition
    for item_id in top_populaires:
        if len(reco) == 10:
            break
        if item_id not in reco:
            reco.append(int(item_id))

    recommandations.append(" ".join(map(str, reco)))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv(
    "submission/user_knn_v9_frequence_recence_365j.csv",
    index=False
)

print(submission.head())