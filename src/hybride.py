# Hybride item-item + user-user
# - item-item : notre meilleure version (v3 = emprunts + TF-IDF, src/Embeddings/item_knn_final.py)
# - user-user : la meilleure version de Nathan (src/user-user/user_knn_v10.py)
# - score final = alpha x item + (1 - alpha) x user, chaque score divisé par son max
# - tous les réglages sont choisis sur la validation (src/evaluation.py)

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer

# charger les données
interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")
items["text"] = items["text"].fillna("")  # les cases vides redeviennent NaN à la lecture

n_users = interactions["u"].nunique()
n_items = len(items)
un_jour = 86400  # en secondes

# réglages (choisis sur la validation)
alpha = 0.2         # poids de l'item-item, donc 0.8 pour le user-user
demi_vie = 240      # item-item : un emprunt perd la moitié de son poids tous les 240 jours
beta = 0.7          # item-item : poids des emprunts, donc 0.3 pour le TF-IDF

# réglages de Nathan (user_knn_v10.py)
idf_alpha = 1.0     # puissance de l'IDF sur les profils
n_voisins = 500     # nb de users voisins gardés
puissance = 3.0     # renforce les fortes similarités
demi_vie_user = 730
poids_soi = 3.0     # poids du user lui-même


# matrice user-item : 1 si le user a emprunté le livre, 0 sinon
data = interactions.drop_duplicates(["u", "i"])
data_matrix = csr_matrix((np.ones(len(data)), (data["u"], data["i"])), shape=(n_users, n_items))

# matrice user-item avec les poids : nb d'emprunts x 0.5 ** (âge / demi_vie)
def create_user_matrix(demi_vie):
    nb_emprunts = interactions.groupby(["u", "i"])["t"].count()
    dernier = interactions.groupby(["u", "i"])["t"].max()
    paires = pd.DataFrame({"nb_emprunts": nb_emprunts, "dernier": dernier}).reset_index()
    paires["age_jours"] = (interactions["t"].max() - paires["dernier"]) / un_jour
    paires["poids"] = paires["nb_emprunts"] * 0.5 ** (paires["age_jours"] / demi_vie)
    return csr_matrix((paires["poids"], (paires["u"], paires["i"])), shape=(n_users, n_items))


# 1. ITEM-ITEM (comme item_knn_final.py)

item_similarity = cosine_similarity(data_matrix.T, dense_output=False)  # par les emprunts

mots_vides = [
    # français
    "de", "la", "le", "les", "des", "du", "et", "en", "un", "une", "au", "aux",
    "dans", "pour", "sur", "par", "avec", "sans", "ou", "qui", "que", "ce", "ces",
    "cette", "son", "sa", "ses", "leur", "leurs", "est", "sont", "il", "elle",
    "ils", "elles", "on", "nous", "vous", "je", "tu", "ne", "pas", "plus",
    "comme", "entre", "sous", "chez", "se",
    # anglais
    "the", "and", "of", "in", "to", "for", "with", "an", "by", "from", "at", "is",
    # allemand
    "und", "der", "die", "das", "den", "dem", "ein", "eine", "im", "zu", "von",
    "mit", "für", "auf", "aus", "zur", "zum",
]
tfidf = TfidfVectorizer(stop_words=mots_vides, min_df=2)
text_similarity = cosine_similarity(tfidf.fit_transform(items["text"]), dense_output=False)  # par le texte

similarity = beta * item_similarity + (1 - beta) * text_similarity
user_matrix = create_user_matrix(demi_vie)


# 2. USER-USER (comme user_knn_v10.py)

# profils 0/1 pondérés par l'IDF : un livre rare compte plus qu'un livre que tout le monde emprunte
idf = TfidfTransformer(norm=None)
idf.fit(data_matrix.copy())
idf_matrix = data_matrix.multiply(idf.idf_ ** idf_alpha).tocsr()

user_similarity = cosine_similarity(idf_matrix, dense_output=False)  # users x users
user_similarity.setdiag(1.0)
user_similarity = user_similarity.tocsr()
user_similarity.eliminate_zeros()

weighted_matrix = create_user_matrix(demi_vie_user)


# 3. RECOMMANDER

top_populaires = interactions["i"].value_counts().index[:10].tolist()

recommandations = []
for user in submission["user_id"]:
    # score item-item
    score_item = user_matrix[user].dot(similarity).toarray()[0]

    # score user-user : garder les n_voisins plus similaires, puissance, poids de soi-même
    similarity_row = user_similarity.getrow(user)
    if similarity_row.nnz > n_voisins:
        a_enlever = np.argsort(-similarity_row.data, kind="stable")[n_voisins:]
        similarity_row.data[a_enlever] = 0
        similarity_row.eliminate_zeros()
    similarity_row.data = similarity_row.data ** puissance
    similarity_row.data[similarity_row.indices == user] *= poids_soi
    score_user = similarity_row.dot(weighted_matrix).toarray()[0]

    # mettre les deux scores à la même échelle (entre 0 et 1), puis mélanger
    if score_item.max() > 0:
        score_item = score_item / score_item.max()
    if score_user.max() > 0:
        score_user = score_user / score_user.max()
    scores = alpha * score_item + (1 - alpha) * score_user

    top_10 = np.argsort(-scores)[:10]
    reco = []
    for i in top_10:
        if scores[i] > 0:
            reco.append(i)
    for i in top_populaires:  # compléter avec les populaires si besoin
        if len(reco) < 10 and i not in reco:
            reco.append(i)

    recommandations.append(" ".join(str(i) for i in reco))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv("submission/hybride.csv", index=False)
print(submission.head())
