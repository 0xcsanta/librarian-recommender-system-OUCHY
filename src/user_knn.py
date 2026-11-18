# User-user CF : recommander des livres à partir d’utilisateurs similaires

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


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

# Similarité cosinus entre les utilisateurs
user_similarity = cosine_similarity(data_matrix, dense_output=False)

# Exclure l’utilisateur lui-même de ses voisins
user_similarity.setdiag(0)
user_similarity.eliminate_zeros()


# Somme pondérée des interactions des voisins, normalisée comme dans le cours
def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


# Les dix livres les plus populaires pour compléter les recommandations
top_populaires = interactions["i"].value_counts().index[:10].tolist()

recommandations = []

for user in submission["user_id"]:
    user_index = user_ids.get_loc(user)

    scores = user_based_predict(data_matrix,user_similarity.getrow(user_index))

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
submission.to_csv("submission/user_knn_v1.csv", index=False)

print(submission.head())