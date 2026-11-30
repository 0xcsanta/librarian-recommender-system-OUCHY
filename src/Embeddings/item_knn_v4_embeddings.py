# emprunts + TF-IDF (v3) + embeddings Sentence-Transformers

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# charger les données
interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")
embeddings = np.load("data/embeddings.npy")  # calculés par src/embeddings.py

items["text"] = items["text"].fillna("")  # les cases vides redeviennent NaN à la lecture

n_users = interactions["u"].nunique()
n_items = len(items)

# matrice user-item : 1 si le user a emprunté le livre, 0 sinon
def create_data_matrix(data, n_users, n_items):
    data = data.drop_duplicates(["u", "i"])
    valeurs = np.ones(len(data))
    return csr_matrix((valeurs, (data["u"], data["i"])), shape=(n_users, n_items))

data_matrix = create_data_matrix(interactions, n_users, n_items)

# 1) similarité par les emprunts (pareil que la v2)
item_similarity = cosine_similarity(data_matrix.T, dense_output=False)

# 2) similarité par le texte TF-IDF (pareil que la v3)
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
text_matrix = tfidf.fit_transform(items["text"])
text_similarity = cosine_similarity(text_matrix, dense_output=False)

beta = 0.7  # poids des emprunts, donc 0.3 pour le TF-IDF
similarity = beta * item_similarity + (1 - beta) * text_similarity

# poids de chaque paire (user, livre) : pareil que la v2
demi_vie = 240  # en jours
un_jour = 86400  # en secondes

nb_emprunts = interactions.groupby(["u", "i"])["t"].count()
dernier = interactions.groupby(["u", "i"])["t"].max()
paires = pd.DataFrame({"nb_emprunts": nb_emprunts, "dernier": dernier}).reset_index()

date_fin = interactions["t"].max()
paires["age_jours"] = (date_fin - paires["dernier"]) / un_jour
paires["poids"] = paires["nb_emprunts"] * 0.5 ** (paires["age_jours"] / demi_vie)

user_matrix = csr_matrix((paires["poids"], (paires["u"], paires["i"])), shape=(n_users, n_items))

# 3) NOUVEAU : un vecteur "profil" pour chaque user = somme des vecteurs de ses livres (avec les poids)
user_profiles = user_matrix.dot(embeddings)  # users x 384

gamma = 0.05  # poids des embeddings dans le score

top_populaires = interactions["i"].value_counts().index[:10].tolist()

# 10 recommandations pour chaque user
recommandations = []
for user in submission["user_id"]:
    score_v3 = user_matrix[user].dot(similarity).toarray()[0]
    # similarité entre le profil du user et chaque livre
    score_embeddings = embeddings.dot(user_profiles[user])
    scores = score_v3 + gamma * score_embeddings

    top_10 = np.argsort(-scores)[:10]

    reco = []
    for i in top_10:
        if scores[i] > 0:
            reco.append(i)

    for i in top_populaires:
        if len(reco) < 10 and i not in reco:
            reco.append(i)

    recommandations.append(" ".join(str(i) for i in reco))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv("submission/item_knn_v4_embeddings.csv", index=False)
print(submission.head())