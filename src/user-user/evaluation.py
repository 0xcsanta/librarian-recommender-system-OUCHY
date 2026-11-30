# Évaluation locale (méthode du cours )
# - split par user et dans le temps : 70% train / 10% validation / 20% test
# - on choisit les réglages (demi_vie, beta) sur la VALIDATION
# - on compare les modèles sur le TEST avec MAP@10, Precision@10, Recall@10, HitRate@10, MRR@10

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
items["text"] = items["text"].fillna("")

n_users = interactions["u"].nunique()
n_items = len(items)
un_jour = 86400  # en secondes


# 1. SPLIT 70 / 10 / 20 PAR USER ET PAR DATE (comme la Task 1 du lab) 

interactions = interactions.sort_values(["u", "t"])
interactions["pct_rank"] = interactions["t"].rank(pct=True)  # même date de coupure pour tout le monde (comme Kaggle)

train = interactions[interactions["pct_rank"] <= 0.7]
validation = interactions[(interactions["pct_rank"] > 0.7) & (interactions["pct_rank"] <= 0.8)]
test = interactions[interactions["pct_rank"] > 0.8]
train_et_validation = interactions[interactions["pct_rank"] <= 0.8]

print("train :", len(train), "| validation :", len(validation), "| test :", len(test))


#2. LES BRIQUES DU MODÈLE (les mêmes que dans item_knn_v3)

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

# similarité par le texte : calculée une seule fois (elle ne dépend pas des emprunts)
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

# embeddings (seulement si src/embeddings.py a été lancé)
if os.path.exists("data/embeddings.npy"):
    embeddings = np.load("data/embeddings.npy")
else:
    embeddings = None

# 10 recommandations pour une liste de users
def recommander(users, user_matrix, similarity, populaires, gamma=0, profils=None):
    reco = {}
    for user in users:
        scores = user_matrix[user].dot(similarity).toarray()[0]
        if gamma > 0:
            scores = scores + gamma * embeddings.dot(profils[user])
        top_10 = np.argsort(-scores)[:10]

        liste = []
        for i in top_10:
            if scores[i] > 0:
                liste.append(i)
        for i in populaires:
            if len(liste) < 10 and i not in liste:
                liste.append(i)
        reco[user] = liste
    return reco


# 3. LES MÉTRIQUES DU COURS 

def evaluer(reco, verite):
    ap, precision, recall, hit, mrr = [], [], [], [], []
    for user, vrais in verite.items():
        predits = reco[user][:10]
        bons = 0
        somme_precision = 0
        premier_bon = 0
        for rang, livre in enumerate(predits, start=1):
            if livre in vrais:
                bons += 1
                somme_precision += bons / rang   # Precision@k au rang du bon livre
                if premier_bon == 0:
                    premier_bon = rang
        ap.append(somme_precision / min(len(vrais), 10))
        precision.append(bons / 10)
        recall.append(bons / len(vrais))
        hit.append(1 if bons > 0 else 0)
        mrr.append(1 / premier_bon if premier_bon > 0 else 0)
    return {"MAP@10": np.mean(ap), "Precision@10": np.mean(precision), "Recall@10": np.mean(recall),
            "HitRate@10": np.mean(hit), "MRR@10": np.mean(mrr)}

# lancer un modèle : apprendre sur "apprentissage", évaluer sur "cible"
def tester(apprentissage, cible, demi_vie=None, beta=1.0, gamma=0):
    data_matrix = create_data_matrix(apprentissage)
    item_similarity = cosine_similarity(data_matrix.T, dense_output=False)
    similarity = beta * item_similarity + (1 - beta) * text_similarity

    if demi_vie is None:
        user_matrix = data_matrix                       # v1 : que des 1
    else:
        user_matrix = create_user_matrix(apprentissage, demi_vie)

    profils = None
    if gamma > 0:
        profils = user_matrix.dot(embeddings)

    populaires = apprentissage["i"].value_counts().index[:10].tolist()
    verite = cible.groupby("u")["i"].apply(set).to_dict()
    reco = recommander(verite.keys(), user_matrix, similarity, populaires, gamma, profils)
    return evaluer(reco, verite)


#  4. CHOISIR LES RÉGLAGES SUR LA VALIDATION 

print("\nRéglages testés sur la VALIDATION (apprentissage = train) :")
resultats_validation = []
for demi_vie in [30, 90, 180, 365, 730]:
    for beta in [1.0, 0.7, 0.5, 0.3]:
        score = tester(train, validation, demi_vie=demi_vie, beta=beta)["MAP@10"]
        resultats_validation.append({"demi_vie": demi_vie, "beta": beta, "MAP@10": score})
        print("  demi_vie =", demi_vie, "| beta =", beta, "| MAP@10 =", round(score, 4))

resultats_validation = pd.DataFrame(resultats_validation)
meilleur = resultats_validation.sort_values("MAP@10", ascending=False).iloc[0]
meilleure_demi_vie = int(meilleur["demi_vie"])
meilleur_beta = float(meilleur["beta"])
print("\nMeilleurs réglages : demi_vie =", meilleure_demi_vie, "| beta =", meilleur_beta)

# choisir gamma (poids des embeddings) sur la validation, avec les meilleurs demi_vie et beta
meilleur_gamma = 0
if embeddings is not None:
    meilleur_score = 0
    for gamma in [0, 0.1, 0.25, 0.5, 1.0]:
        score = tester(train, validation, demi_vie=meilleure_demi_vie, beta=meilleur_beta, gamma=gamma)["MAP@10"]
        print("  gamma =", gamma, "| MAP@10 =", round(score, 4))
        if score > meilleur_score:
            meilleur_score = score
            meilleur_gamma = gamma
    print("Meilleur gamma :", meilleur_gamma)
#  5. COMPARER LES MODÈLES SUR LE TEST (apprentissage = train + validation) 

print("\nComparaison sur le TEST :")
resultats_test = []

# baseline : les 10 livres les plus populaires pour tout le monde
populaires = train_et_validation["i"].value_counts().index[:10].tolist()
verite = test.groupby("u")["i"].apply(set).to_dict()
reco_pop = {}
for user in verite:
    reco_pop[user] = populaires
resultats_test.append({"modele": "popularite", **evaluer(reco_pop, verite)})

resultats_test.append({"modele": "v1 item-item (0/1)",
                       **tester(train_et_validation, test)})
resultats_test.append({"modele": "v2 + poids (demi_vie " + str(meilleure_demi_vie) + ")",
                       **tester(train_et_validation, test, demi_vie=meilleure_demi_vie)})
resultats_test.append({"modele": "v3 + TF-IDF (beta " + str(meilleur_beta) + ")",
                       **tester(train_et_validation, test, demi_vie=meilleure_demi_vie, beta=meilleur_beta)})
if embeddings is not None:
    resultats_test.append({"modele": "v4 + embeddings (gamma " + str(meilleur_gamma) + ")",
                       **tester(train_et_validation, test, demi_vie=meilleure_demi_vie, beta=meilleur_beta, gamma=meilleur_gamma)})

resultats_test = pd.DataFrame(resultats_test)
print(resultats_test.round(4).to_string(index=False))

# sauvegarder pour le README
resultats_validation.to_csv("experiments_validation.csv", index=False)
resultats_test.to_csv("experiments.csv", index=False)
print("\nrésultats sauvegardés dans experiments.csv et experiments_validation.csv")