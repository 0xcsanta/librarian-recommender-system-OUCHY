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

# Pondérer chaque paire selon la date de sa dernière interaction
# Le poids est divisé par deux tous les 180 jours
demi_vie = 180

paires = (interactions.groupby(["u", "i"])["t"].max().reset_index(name="dernier"))

date_fin = interactions["t"].max()

paires["age_jours"] = (date_fin - paires["dernier"]) / 86400
paires["poids"] = 0.5 ** (paires["age_jours"] / demi_vie)

# Utiliser les mêmes positions que dans la matrice binaire
rows = user_ids.get_indexer(paires["u"])
columns = item_ids.get_indexer(paires["i"])

user_matrix = csr_matrix((paires["poids"].to_numpy(dtype=np.float32), (rows, columns)),shape=data_matrix.shape)

# Somme pondérée des interactions des voisins, normalisée comme dans le cours
def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


# Les dix livres les plus populaires pour compléter les recommandations
top_populaires = interactions["i"].value_counts().index[:10].tolist()

# Nombre maximal de voisins utilisés pour chaque utilisateur
n_neighbors = 100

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

    # Même formule que la V1, appliquée aux voisins sélectionnés
    scores = user_based_predict(user_matrix, similarity_row)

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
submission.to_csv("submission/user_knn_v3_p=0.5.csv", index=False)

print(submission.head())