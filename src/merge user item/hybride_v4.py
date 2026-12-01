# Hybride v4 = hybride v2 + bonus "chance d'être repris" pour les livres déjà empruntés
# taux appris dans le passé selon l'âge du dernier emprunt (cycle de 112 j) et le nb d'emprunts

# - tous les réglages sont choisis sur la validation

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
embeddings = np.load("data/embeddings.npy")  # calculés par src/Embeddings/embeddings.py

n_users = interactions["u"].nunique()
n_items = len(items)
un_jour = 86400  # en secondes

# réglages (choisis sur la validation)
alpha = 0.3         # poids de l'item-item, donc 0.7 pour le user-user
poids_taux = 2      # 0 = hybride v2
fenetre = 45        # jours pour compter les reprises
demi_vie = 240      # item-item : un emprunt perd la moitié de son poids tous les 240 jours
beta = 0.7          # item-item : poids des emprunts, donc 0.3 pour le TF-IDF

# réglages de Nathan (user_knn_v12_embeddings.py)
idf_alpha = 1.0             # puissance de l'IDF sur les profils
n_voisins = 100             # nb de users voisins gardés
puissance = 3.0             # renforce les fortes similarités
demi_vie_user = 180
poids_soi = 1.0             # poids du user lui-même
poids_embedding = 0.10      # 0.9 x user-user + 0.1 x embeddings
demi_vie_embeddings = 180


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

# diviser un score par son max (les scores négatifs passent à 0), pour avoir des scores entre 0 et 1
def normaliser(scores):
    scores = np.maximum(scores, 0)
    if scores.max() > 0:
        scores = scores / scores.max()
    return scores


# ITEM-ITEM (comme item_knn_final.py)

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


# USER-USER (comme user_knn_v12_embeddings.py)

# profils 0/1 pondérés par l'IDF : un livre rare compte plus qu'un livre que tout le monde emprunte
idf = TfidfTransformer(norm=None)
idf.fit(data_matrix.copy())
idf_matrix = data_matrix.multiply(idf.idf_ ** idf_alpha).tocsr()

user_similarity = cosine_similarity(idf_matrix, dense_output=False)  # users x users
user_similarity.setdiag(1.0)
user_similarity = user_similarity.tocsr()
user_similarity.eliminate_zeros()

weighted_matrix = create_user_matrix(demi_vie_user)
profile_matrix = create_user_matrix(demi_vie_embeddings)  # pour les profils embeddings


# HANCE D'ÊTRE REPRIS (comme evaluation.py 4 quater)

limites_age = [30, 60, 90, 130, 180, 365, 730]  # en jours

# numéro de la case d'âge : 0 si moins de 30 jours, 1 si 30 à 60 jours, ..., 7 si plus de 730 jours
def case_age(age_jours):
    case = 0
    for limite in limites_age:
        if age_jours >= limite:
            case += 1
    return case

# pour chaque paire (user, livre) : nb d'emprunts et âge du dernier emprunt (à la fin des données)
def historique(data):
    nb_emprunts = data.groupby(["u", "i"])["t"].count()
    dernier = data.groupby(["u", "i"])["t"].max()
    paires = pd.DataFrame({"nb_emprunts": nb_emprunts, "dernier": dernier}).reset_index()
    paires["age_jours"] = (data["t"].max() - paires["dernier"]) / un_jour
    return paires

# on coupe les derniers jours et on compte ce qui est repris après
coupure = interactions["t"].max() - fenetre * un_jour
avant = interactions[interactions["t"] <= coupure]
apres = interactions[interactions["t"] > coupure]
actifs = set(apres["u"])
repris = set(zip(apres["u"], apres["i"]))

nb_paires = {}
nb_reprises = {}
paires = historique(avant)
for u, i, nb, age in zip(paires["u"], paires["i"], paires["nb_emprunts"], paires["age_jours"]):
    if u not in actifs:
        continue
    cle = (case_age(age), min(nb, 4))
    nb_paires[cle] = nb_paires.get(cle, 0) + 1
    if (u, i) in repris:
        nb_reprises[cle] = nb_reprises.get(cle, 0) + 1

taux = {}
for cle in nb_paires:
    taux[cle] = nb_reprises.get(cle, 0) / nb_paires[cle]

# chance de chaque paire (user, livre) aujourd'hui
chance = {}
paires = historique(interactions)
for u, i, nb, age in zip(paires["u"], paires["i"], paires["nb_emprunts"], paires["age_jours"]):
    chance[(int(u), int(i))] = taux.get((case_age(age), min(nb, 4)), 0)


# RECOMMANDER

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

    # embeddings : profil du user = somme pondérée des vecteurs de ses livres
    profil = profile_matrix[user].dot(embeddings)[0]
    score_contenu = embeddings.dot(profil)  # cosinus entre chaque livre et le profil
    score_user = (1 - poids_embedding) * normaliser(score_user) + poids_embedding * normaliser(score_contenu)

    # mettre les deux scores à la même échelle (entre 0 et 1), puis mélanger
    scores = alpha * normaliser(score_item) + (1 - alpha) * normaliser(score_user)

    # bonus livres déjà empruntés
    for i in data_matrix[user].indices:
        scores[i] = scores[i] + poids_taux * chance[(int(user), int(i))]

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
submission.to_csv("submission/hybride_v4.csv", index=False)
print(submission.head())
