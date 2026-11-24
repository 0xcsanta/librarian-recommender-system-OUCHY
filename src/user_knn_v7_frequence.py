# User-user CF : recommander des livres à partir d’utilisateurs similaires

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfTransformer


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv", usecols=["user_id"])

# Correspondance entre les identifiants et les positions dans la matrice
user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))


# Matrice user-item : 1 si une interaction existe, 0 sinon
def create_data_matrix(data, user_ids, item_ids):
    pairs = data[["u", "i"]].drop_duplicates()

    rows = user_ids.get_indexer(pairs["u"])
    columns = item_ids.get_indexer(pairs["i"])
    values = np.ones(len(pairs), dtype=np.float32)

    return csr_matrix((values, (rows, columns)),shape=(len(user_ids), len(item_ids)))


data_matrix = create_data_matrix(interactions, user_ids, item_ids)

# Nombre d'emprunts pour chaque paire utilisateur-livre
pairs = interactions.groupby(["u", "i"]).size().reset_index(
    name="frequence"
)

# Matrice utilisee pour calculer les scores des livres
frequency_matrix = csr_matrix(
    (
        pairs["frequence"].to_numpy(dtype=np.float32),
        (
            user_ids.get_indexer(pairs["u"]),
            item_ids.get_indexer(pairs["i"])
        )
    ),
    shape=data_matrix.shape
)

idf = TfidfTransformer(norm=None)
idf.fit(data_matrix.copy())

alpha = 3.0
idf_matrix = data_matrix.multiply(idf.idf_ ** alpha).tocsr()

user_similarity = cosine_similarity(idf_matrix, dense_output=False)

# Inclure la contribution de l’historique propre
user_similarity.setdiag(1.0)
user_similarity.eliminate_zeros()


# Somme pondérée des interactions des voisins, normalisée comme dans le cours
def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


# Les dix livres les plus populaires pour compléter les recommandations
top_populaires = interactions["i"].value_counts().index[:10].tolist()

# Nombre maximal de voisins utilisés pour chaque utilisateur
n_neighbors = 200
beta = 2.0

recommandations = []

for user in submission["user_id"]:
    user_index = user_ids.get_loc(user)

        # Récupérer une copie des similarités de cet utilisateur
    similarity_row = user_similarity.getrow(user_index)

    # Conserver uniquement les 50 similarités les plus élevées
    if similarity_row.nnz > n_neighbors:
        positions_to_remove = np.argsort(-similarity_row.data,kind="stable")[n_neighbors:]

        similarity_row.data[positions_to_remove] = 0
        similarity_row.eliminate_zeros()

    # Nouvelle ligne : appliquer beta aux poids des voisins sélectionnés
    similarity_row.data = similarity_row.data ** beta
    
# Ponderer les frequences d'emprunt par les similarites des voisins
    scores = user_based_predict(frequency_matrix, similarity_row)

    top_10 = np.argsort(-scores, kind="stable")[:10]
    reco = []

    # Retrouver les identifiants réels des livres ayant un score positif
    for position in top_10:
        if scores[position] > 0:
            reco.append(int(item_ids[position]))

    # Compléter avec les populaires si nécessaire, sans répétition
    for i in top_populaires:
        if len(reco) < 10 and i not in reco:
            reco.append(int(i))

    recommandations.append(" ".join(str(i) for i in reco))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv("submission/user_knn_v7_frequence.csv", index=False)

print(submission.head())