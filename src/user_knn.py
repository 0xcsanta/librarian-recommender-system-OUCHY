import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


# Charger les csv
interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")


# Faire correspondre les identifiants aux positions de la matrice
user_ids = np.sort(interactions["u"].unique())
item_ids = np.sort(items["i"].unique())

user_to_index = {user_id: index for index, user_id in enumerate(user_ids)}

item_to_index = {item_id: index for index, item_id in enumerate(item_ids)}

n_users = len(user_ids)
n_items = len(item_ids)


# Préparer une copie avec les indices de matrice
matrix_interactions = interactions[["u", "i"]].copy()

matrix_interactions["u"] = (matrix_interactions["u"].map(user_to_index))

matrix_interactions["i"] = (matrix_interactions["i"].map(item_to_index))


# Matrice utilisateur-livre binaire
def create_data_matrix(data, n_users, n_items):
    data = data.drop_duplicates(["u", "i"])

    values = np.ones(len(data), dtype=np.float32)

    return csr_matrix((values, (data["u"], data["i"])),shape=(n_users, n_items))


data_matrix = create_data_matrix(matrix_interactions, n_users, n_items)

print("Utilisateurs :", n_users)
print("Livres :", n_items)
print("Dimensions de la matrice :", data_matrix.shape)
print("Paires observées :", data_matrix.nnz)

# Chaque ligne représente un utilisateur :
# on compare donc directement les lignes de data_matrix.
user_similarity = cosine_similarity(data_matrix,dense_output=False)

# Un utilisateur ne participe pas comme son propre voisin.
user_similarity.setdiag(0)
user_similarity.eliminate_zeros()

print("Dimensions de la matrice de similarité :",user_similarity.shape)

def user_based_predict(interactions, similarity, epsilon=1e-9):
    # Somme des interactions pondérées par les similarités
    weighted_interactions = similarity.dot(interactions)

    # Somme des similarités pour chaque utilisateur à prédire
    similarity_totals = np.asarray(abs(similarity).sum(axis=1)).ravel()

    # Normalisation
    normalization = 1.0 / (similarity_totals + epsilon)

    predictions = weighted_interactions.multiply(normalization[:, np.newaxis])

    return predictions.tocsr()

example_user_id = submission["user_id"].iloc[0]
example_user_index = user_to_index[example_user_id]

example_prediction = user_based_predict(data_matrix,user_similarity.getrow(example_user_index))

scores = example_prediction.toarray().ravel()

top_positions = np.argsort(-scores, kind="stable")[:10]

# Conserver uniquement les livres ayant un score positif
top_positions = top_positions[scores[top_positions] > 0]

example_recommendations = pd.DataFrame({"i": item_ids[top_positions],"score": scores[top_positions]})

example_recommendations = example_recommendations.merge(items[["i", "Title"]],on="i",how="left")

print("Utilisateur :", example_user_id)
print(example_recommendations.to_string(index=False))