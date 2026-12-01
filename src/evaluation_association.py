# Règles d'association : on remplace le cosinus item-item par d'autres similarités
# même split et mêmes réglages que l'hybride v2 de evaluation.py 
# - confiance(X -> Y) = nb(X et Y) / nb(X)
# - lift doux = confiance / racine(nb(Y))  (le vrai lift favorise trop les livres rares)
# - paniers du jour = livres empruntés par un user le même jour

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer

interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
items["text"] = items["text"].fillna("")
embeddings = np.load("data/embeddings.npy")  # calculés par src/Embeddings/embeddings.py

n_users = interactions["u"].nunique()
n_items = len(items)
un_jour = 86400  # en secondes

# réglages de l'hybride v2 (evaluation.py)
demi_vie = 240
beta = 0.7
alpha = 0.3
reglages_v12 = {
    "idf_alpha": 1.0,
    "n_voisins": 100,
    "puissance": 3.0,
    "demi_vie_user": 180,
    "poids_soi": 1.0,
    "poids_embedding": 0.10,
    "demi_vie_embeddings": 180,
}


# SPLIT 70 / 10 / 20

interactions = interactions.sort_values(["u", "t"])
interactions["pct_rank"] = interactions["t"].rank(pct=True)
train = interactions[interactions["pct_rank"] <= 0.7]
validation = interactions[(interactions["pct_rank"] > 0.7) & (interactions["pct_rank"] <= 0.8)]
test = interactions[interactions["pct_rank"] > 0.8]
train_et_validation = interactions[interactions["pct_rank"] <= 0.8]


# BRIQUES DU MODÈLE (copiées de evaluation.py)

# matrice user-item : 1 si le user a emprunté le livre, 0 sinon
def create_data_matrix(data):
    data = data.drop_duplicates(["u", "i"])
    valeurs = np.ones(len(data))
    return csr_matrix((valeurs, (data["u"], data["i"])), shape=(n_users, n_items))

# matrice user-item avec les poids (nb d'emprunts et récence)
def create_user_matrix(data, demi_vie):
    nb_emprunts = data.groupby(["u", "i"])["t"].count()
    dernier = data.groupby(["u", "i"])["t"].max()
    paires = pd.DataFrame({"nb_emprunts": nb_emprunts, "dernier": dernier}).reset_index()
    paires["age_jours"] = (data["t"].max() - paires["dernier"]) / un_jour
    paires["poids"] = paires["nb_emprunts"] * 0.5 ** (paires["age_jours"] / demi_vie)
    return csr_matrix((paires["poids"], (paires["u"], paires["i"])), shape=(n_users, n_items))

# similarité texte (TF-IDF)
mots_vides = [
    "de", "la", "le", "les", "des", "du", "et", "en", "un", "une", "au", "aux",
    "dans", "pour", "sur", "par", "avec", "sans", "ou", "qui", "que", "ce", "ces",
    "cette", "son", "sa", "ses", "leur", "leurs", "est", "sont", "il", "elle",
    "ils", "elles", "on", "nous", "vous", "je", "tu", "ne", "pas", "plus",
    "comme", "entre", "sous", "chez", "se",
    "the", "and", "of", "in", "to", "for", "with", "an", "by", "from", "at", "is",
    "und", "der", "die", "das", "den", "dem", "ein", "eine", "im", "zu", "von",
    "mit", "für", "auf", "aus", "zur", "zum",
]
tfidf = TfidfVectorizer(stop_words=mots_vides, min_df=2)
text_similarity = cosine_similarity(tfidf.fit_transform(items["text"]), dense_output=False)

# score entre 0 et 1
def normaliser(scores):
    scores = np.maximum(scores, 0)
    if scores.max() > 0:
        scores = scores / scores.max()
    return scores

# user-user v12 (Nathan)
def preparer_user_knn(apprentissage, reglages):
    data_matrix = create_data_matrix(apprentissage)
    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())
    idf_matrix = data_matrix.multiply(idf.idf_ ** reglages["idf_alpha"]).tocsr()
    user_similarity = cosine_similarity(idf_matrix, dense_output=False)
    user_similarity.setdiag(1.0)
    user_similarity = user_similarity.tocsr()
    user_similarity.eliminate_zeros()
    weighted_matrix = create_user_matrix(apprentissage, reglages["demi_vie_user"])
    profile_matrix = create_user_matrix(apprentissage, reglages["demi_vie_embeddings"])
    return user_similarity, weighted_matrix, profile_matrix

def score_user_knn(user, user_similarity, weighted_matrix, profile_matrix, reglages):
    similarity_row = user_similarity.getrow(user)
    if similarity_row.nnz > reglages["n_voisins"]:  # garder les n_voisins plus similaires
        a_enlever = np.argsort(-similarity_row.data, kind="stable")[reglages["n_voisins"]:]
        similarity_row.data[a_enlever] = 0
        similarity_row.eliminate_zeros()
    similarity_row.data = similarity_row.data ** reglages["puissance"]
    similarity_row.data[similarity_row.indices == user] *= reglages["poids_soi"]
    score = similarity_row.dot(weighted_matrix).toarray()[0]
    p = reglages["poids_embedding"]
    profil = profile_matrix[user].dot(embeddings)[0]
    score_contenu = embeddings.dot(profil)
    return (1 - p) * normaliser(score) + p * normaliser(score_contenu)

# MAP@10
def map_a_10(reco, verite):
    ap = []
    for user, vrais in verite.items():
        bons = 0
        somme_precision = 0
        for rang, livre in enumerate(reco[user][:10], start=1):
            if livre in vrais:
                bons += 1
                somme_precision += bons / rang
        ap.append(somme_precision / min(len(vrais), 10))
    return np.mean(ap)


# SIMILARITÉS ENTRE LIVRES

def similarite_items(apprentissage, data_matrix, mode):
    if mode == "cosinus":
        return cosine_similarity(data_matrix.T, dense_output=False)

    if mode == "confiance" or mode == "lift doux":
        ensemble = data_matrix.T.dot(data_matrix)            # nb(X et Y)
        nb_users = np.asarray(data_matrix.sum(axis=0))[0]    # nb(X)
        nb_users = np.maximum(nb_users, 1)
        confiance = ensemble.multiply(1 / nb_users.reshape(-1, 1)).tocsr()   # ligne X / nb(X)
        if mode == "confiance":
            return confiance
        return confiance.multiply(1 / np.sqrt(nb_users).reshape(1, -1)).tocsr()  # colonne Y / racine(nb(Y))

    # paniers du jour : une ligne par (user, jour)
    data = apprentissage.copy()
    data["jour"] = data["t"] // un_jour
    data["panier"] = data.groupby(["u", "jour"]).ngroup()   # numéro du panier
    data = data.drop_duplicates(["panier", "i"])
    paniers = csr_matrix((np.ones(len(data)), (data["panier"], data["i"])), shape=(data["panier"].max() + 1, n_items))
    similarite_paniers = cosine_similarity(paniers.T, dense_output=False)
    if mode == "paniers du jour":
        return similarite_paniers
    return 0.5 * cosine_similarity(data_matrix.T, dense_output=False) + 0.5 * similarite_paniers


# TEST : item-item seul et hybride

def tester(apprentissage, cible, mode):
    data_matrix = create_data_matrix(apprentissage)
    similarity = beta * similarite_items(apprentissage, data_matrix, mode) + (1 - beta) * text_similarity
    user_matrix = create_user_matrix(apprentissage, demi_vie)
    user_similarity, weighted_matrix, profile_matrix = preparer_user_knn(apprentissage, reglages_v12)

    populaires = apprentissage["i"].value_counts().index[:10].tolist()
    verite = cible.groupby("u")["i"].apply(set).to_dict()

    reco_item = {}
    reco_hybride = {}
    for user in verite:
        score_item = normaliser(user_matrix[user].dot(similarity).toarray()[0])
        score_user = normaliser(score_user_knn(user, user_similarity, weighted_matrix, profile_matrix, reglages_v12))
        for nom, scores in [("item", score_item), ("hybride", alpha * score_item + (1 - alpha) * score_user)]:
            liste = []
            for i in np.argsort(-scores)[:10]:
                if scores[i] > 0:
                    liste.append(i)
            for i in populaires:
                if len(liste) < 10 and i not in liste:
                    liste.append(i)
            if nom == "item":
                reco_item[user] = liste
            else:
                reco_hybride[user] = liste
    return map_a_10(reco_item, verite), map_a_10(reco_hybride, verite)


# LES SIMILARITÉS

resultats = []
print("règles d'association")
for mode in ["cosinus", "confiance", "lift doux", "paniers du jour", "cosinus + paniers du jour"]:
    item_val, hybride_val = tester(train, validation, mode)
    item_test, hybride_test = tester(train_et_validation, test, mode)
    resultats.append({"similarite": mode, "item seul validation": item_val, "hybride validation": hybride_val,
                      "item seul test": item_test, "hybride test": hybride_test})
    print(mode, "| val :", round(item_val, 4), round(hybride_val, 4), "| test :", round(item_test, 4), round(hybride_test, 4))

pd.DataFrame(resultats).to_csv("experiments_association.csv", index=False)
