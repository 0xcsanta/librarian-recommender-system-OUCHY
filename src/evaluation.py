# Évaluation locale (méthode du cours )
# - split par user et dans le temps : 70% train / 10% validation / 20% test
# - on choisit les réglages (demi_vie, beta) sur la VALIDATION
# - on compare les modèles sur le TEST avec MAP@10, Precision@10, Recall@10, HitRate@10, MRR@10

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer

interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
items["text"] = items["text"].fillna("")

n_users = interactions["u"].nunique()
n_items = len(items)
un_jour = 86400  # en secondes


# SPLIT 70 / 10 / 20 PAR USER ET PAR DATE (comme la Task 1 du lab) 

interactions = interactions.sort_values(["u", "t"])
interactions["pct_rank"] = interactions["t"].rank(pct=True)  # même date de coupure pour tout le monde (comme Kaggle)

train = interactions[interactions["pct_rank"] <= 0.7]
validation = interactions[(interactions["pct_rank"] > 0.7) & (interactions["pct_rank"] <= 0.8)]
test = interactions[interactions["pct_rank"] > 0.8]
train_et_validation = interactions[interactions["pct_rank"] <= 0.8]

print("train :", len(train), "| validation :", len(validation), "| test :", len(test))


# LES BRIQUES DU MODÈLE (les mêmes que dans item_knn_v3)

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
# similarité entre livres par le texte : TF-IDF + cosinus
def similarite_du_texte(texte):
    tfidf = TfidfVectorizer(stop_words=mots_vides, min_df=2)
    return cosine_similarity(tfidf.fit_transform(texte), dense_output=False)

text_similarity = similarite_du_texte(items["text"])  # texte de base

# textes enrichis (Open Library, LLM), comparés en 4 ter
textes = {"texte de base": items["text"]}
if os.path.exists("data/enrichi/items_enrichis.csv"):
    open_library = pd.read_csv("data/enrichi/items_enrichis.csv").fillna("")
    textes["+ sujets Open Library"] = items["text"] + " " + open_library["ol_sujets"]
    textes["+ sujets et résumés Open Library"] = textes["+ sujets Open Library"] + " " + open_library["ol_description"]
    if os.path.exists("data/enrichi/items_llm.csv"):
        llm = pd.read_csv("data/enrichi/items_llm.csv").fillna("")
        textes["+ sujets Open Library + LLM"] = (textes["+ sujets Open Library"] + " " +
                                                 llm["llm_genre"] + " " + llm["llm_themes"])

# embeddings (seulement si src/embeddings.py a été lancé)
if os.path.exists("data/embeddings.npy"):
    embeddings = np.load("data/embeddings.npy")
else:
    embeddings = None

# avec les embeddings, tous les livres se ressemblent un peu (similarité moyenne 0.31) :
# on garde seulement les k plus proches voisins de chaque livre, le reste passe à 0
# 1) on cherche une fois les 100 plus proches voisins de chaque livre
if embeddings is not None:
    plus_proches = np.zeros((n_items, 100), dtype=int)  # numéros des 100 voisins
    similarites = np.zeros((n_items, 100))              # leur similarité
    for debut in range(0, n_items, 1000):  # par paquets de 1000 livres 
        sim = embeddings[debut:debut + 1000].dot(embeddings.T)  # cosinus (embeddings déjà normalisés)
        ordre = np.argsort(-sim, axis=1)[:, :100]               # du plus proche au moins proche
        plus_proches[debut:debut + 1000] = ordre
        similarites[debut:debut + 1000] = np.take_along_axis(sim, ordre, axis=1)

# 2) matrice livre x livre qui ne garde que les k premiers voisins
def garder_k_voisins(k):
    lignes = np.repeat(np.arange(n_items), k)   # chaque livre répété k fois
    colonnes = plus_proches[:, :k].ravel()       # ses k voisins
    valeurs = similarites[:, :k].ravel()         # leurs similarités
    return csr_matrix((valeurs, (lignes, colonnes)), shape=(n_items, n_items))

voisins_embeddings = {}
if embeddings is not None:
    for k in [20, 50, 100]:
        voisins_embeddings[k] = garder_k_voisins(k)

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


# LES MÉTRIQUES DU COURS 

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
# k = None : embeddings de tous les livres ; k = 20, 50, 100 : seulement les k plus proches voisins
def tester(apprentissage, cible, demi_vie=None, beta=1.0, gamma=0, k=None):
    data_matrix = create_data_matrix(apprentissage)
    item_similarity = cosine_similarity(data_matrix.T, dense_output=False)
    similarity = beta * item_similarity + (1 - beta) * text_similarity

    if demi_vie is None:
        user_matrix = data_matrix                       # v1 : que des 1
    else:
        user_matrix = create_user_matrix(apprentissage, demi_vie)

    gamma_tous = 0  # poids des embeddings de tous les livres (passé à recommander)
    profils = None
    if gamma > 0 and k is None:
        gamma_tous = gamma
        profils = user_matrix.dot(embeddings)
    if gamma > 0 and k is not None:
        similarity = similarity + gamma * voisins_embeddings[k]  # on ajoute les k voisins à la similarité

    populaires = apprentissage["i"].value_counts().index[:10].tolist()
    verite = cible.groupby("u")["i"].apply(set).to_dict()
    reco = recommander(verite.keys(), user_matrix, similarity, populaires, gamma_tous, profils)
    return evaluer(reco, verite)


#  CHOISIR LES RÉGLAGES SUR LA VALIDATION 

print("\nRéglages testés sur la VALIDATION (apprentissage = train) :")
resultats_validation = []
for demi_vie in [30, 90, 120, 150, 180, 210, 240, 270, 365, 730]:
    for beta in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
        score = tester(train, validation, demi_vie=demi_vie, beta=beta)["MAP@10"]
        resultats_validation.append({"demi_vie": demi_vie, "beta": beta, "MAP@10": score})
        print("  demi_vie =", demi_vie, "| beta =", beta, "| MAP@10 =", round(score, 4))

resultats_validation = pd.DataFrame(resultats_validation)
meilleur = resultats_validation.sort_values("MAP@10", ascending=False).iloc[0]
meilleure_demi_vie = int(meilleur["demi_vie"])
meilleur_beta = float(meilleur["beta"])
print("\nMeilleurs réglages : demi_vie =", meilleure_demi_vie, "| beta =", meilleur_beta)

# choisir k (nb de voisins) et gamma (poids des embeddings) sur la validation, avec les meilleurs demi_vie et beta
meilleur_gamma = 0
meilleur_k = None
resultats_embeddings = []
if embeddings is not None:
    print("\nEmbeddings sur la VALIDATION :")
    meilleur_score = tester(train, validation, demi_vie=meilleure_demi_vie, beta=meilleur_beta)["MAP@10"]
    print("  sans embeddings | MAP@10 =", round(meilleur_score, 5))
    resultats_embeddings.append({"k": "sans", "gamma": 0, "MAP@10": meilleur_score})

    for k in [None, 20, 50, 100]:
        for gamma in [0.05, 0.1, 0.25, 0.5, 1.0]:
            score = tester(train, validation, demi_vie=meilleure_demi_vie, beta=meilleur_beta, gamma=gamma, k=k)["MAP@10"]
            nom_k = "tous" if k is None else str(k)
            print("  k =", nom_k, "| gamma =", gamma, "| MAP@10 =", round(score, 5))
            resultats_embeddings.append({"k": nom_k, "gamma": gamma, "MAP@10": score})
            if score > meilleur_score:  # strictement mieux que sans embeddings, sinon on n'en met pas
                meilleur_score = score
                meilleur_gamma = gamma
                meilleur_k = k
    print("Meilleur : k =", "tous" if meilleur_k is None else meilleur_k, "| gamma =", meilleur_gamma)
#  HYBRIDE ITEM-ITEM + USER-USER
# item-item : notre meilleure version (v3 : emprunts + TF-IDF, sans embeddings)
# user-user : les versions de Nathan, avec leurs réglages
# - hybride v1 : user_knn_v10 (réglé avec l'ancien split par user)
# - hybride v2 : user_knn_v12_embeddings (réglé sur la date commune, avec embeddings)
reglages_v10 = {
    "idf_alpha": 1.0,         # puissance de l'IDF sur les profils
    "n_voisins": 500,         # nb de users voisins gardés
    "puissance": 3.0,         # "beta" de Nathan : renforce les fortes similarités
    "demi_vie_user": 730,
    "poids_soi": 3.0,         # "gamma" de Nathan : poids du user lui-même
    "poids_embedding": 0,     # pas d'embeddings
    "demi_vie_embeddings": 180,
}
reglages_v12 = {
    "idf_alpha": 1.0,
    "n_voisins": 100,
    "puissance": 3.0,
    "demi_vie_user": 180,
    "poids_soi": 1.0,
    "poids_embedding": 0.10,  # 0.9 x user-user + 0.1 x embeddings
    "demi_vie_embeddings": 180,
}

# diviser un score par son max (les scores négatifs passent à 0), pour avoir des scores entre 0 et 1
def normaliser(scores):
    scores = np.maximum(scores, 0)
    if scores.max() > 0:
        scores = scores / scores.max()
    return scores

# similarité entre users (cosinus sur les profils 0/1 pondérés par l'IDF), comme user_knn_v10 / v12
def preparer_user_knn(apprentissage, reglages):
    data_matrix = create_data_matrix(apprentissage)
    idf = TfidfTransformer(norm=None)
    idf.fit(data_matrix.copy())
    idf_matrix = data_matrix.multiply(idf.idf_ ** reglages["idf_alpha"]).tocsr()
    user_similarity = cosine_similarity(idf_matrix, dense_output=False)
    user_similarity.setdiag(1.0)
    user_similarity = user_similarity.tocsr()
    user_similarity.eliminate_zeros()
    weighted_matrix = create_user_matrix(apprentissage, reglages["demi_vie_user"])        # nb d'emprunts x récence
    profile_matrix = create_user_matrix(apprentissage, reglages["demi_vie_embeddings"])  # pour les embeddings (v12)
    return user_similarity, weighted_matrix, profile_matrix

# score user-user d'un user, comme user_knn_v10 / v12
# (on ne divise pas par la somme des similarités : on divise ensuite par le max, ça revient au même)
def score_user_knn(user, user_similarity, weighted_matrix, profile_matrix, reglages):
    similarity_row = user_similarity.getrow(user)
    if similarity_row.nnz > reglages["n_voisins"]:  # garder les n_voisins plus similaires
        a_enlever = np.argsort(-similarity_row.data, kind="stable")[reglages["n_voisins"]:]
        similarity_row.data[a_enlever] = 0
        similarity_row.eliminate_zeros()
    similarity_row.data = similarity_row.data ** reglages["puissance"]
    similarity_row.data[similarity_row.indices == user] *= reglages["poids_soi"]
    score = similarity_row.dot(weighted_matrix).toarray()[0]

    # v12 : on ajoute les embeddings (profil du user = somme pondérée des vecteurs de ses livres)
    p = reglages["poids_embedding"]
    if p > 0:
        profil = profile_matrix[user].dot(embeddings)[0]
        score_contenu = embeddings.dot(profil)  # cosinus entre chaque livre et le profil
        score = (1 - p) * normaliser(score) + p * normaliser(score_contenu)
    return score

# HYBRIDE V4 : chance qu'un livre déjà emprunté soit repris
# selon l'âge du dernier emprunt (cases de jours, cycle de 112 j) et le nb d'emprunts (1 à 4+)

limites_age = [30, 60, 90, 130, 180, 365, 730]  # en jours

# case 0 = moins de 30 j, ..., case 7 = plus de 730 j
def case_age(age_jours):
    case = 0
    for limite in limites_age:
        if age_jours >= limite:
            case += 1
    return case

# nb d'emprunts et âge du dernier emprunt de chaque paire (user, livre)
def historique(data):
    nb_emprunts = data.groupby(["u", "i"])["t"].count()
    dernier = data.groupby(["u", "i"])["t"].max()
    paires = pd.DataFrame({"nb_emprunts": nb_emprunts, "dernier": dernier}).reset_index()
    paires["age_jours"] = (data["t"].max() - paires["dernier"]) / un_jour
    return paires

# taux de reprise : on coupe les derniers jours et on compte ce qui est repris après
def apprendre_taux(apprentissage, fenetre=45):
    coupure = apprentissage["t"].max() - fenetre * un_jour
    avant = apprentissage[apprentissage["t"] <= coupure]
    apres = apprentissage[apprentissage["t"] > coupure]
    actifs = set(apres["u"])
    repris = set(zip(apres["u"], apres["i"]))

    paires = historique(avant)
    nb_paires = {}
    nb_reprises = {}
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
    return taux

# tableau des taux en %
def afficher_taux(taux):
    noms = ["0-30 j", "30-60 j", "60-90 j", "90-130 j", "130-180 j", "180-365 j", "1-2 ans", "+2 ans"]
    tableau = pd.DataFrame(0.0, index=noms, columns=["1 emprunt", "2", "3", "4 ou plus"])
    for (case, nb), valeur in taux.items():
        tableau.iloc[case, nb - 1] = round(100 * valeur, 1)
    print(tableau.to_string())

# chaque score est divisé par son max (sinon les deux ne sont pas à la même échelle),
# puis : alpha x item + (1 - alpha) x user. On calcule tous les alpha d'un coup.
# poids_relecture (hybride v3) : multiplie le score des livres que le user a déjà empruntés
# (< 1 : moins de relectures recommandées, > 1 : plus, 1 : comme avant)
# similarite_texte : texte enrichi (4 ter) ; taux, poids_taux : bonus de l'hybride v4
def tester_hybride(apprentissage, cible, demi_vie, beta, alphas, reglages, poids_relecture=1.0, similarite_texte=None,
                   taux=None, poids_taux=0):
    if similarite_texte is None:
        similarite_texte = text_similarity

    # hybride v4 : chance de chaque paire (user, livre)
    chance = {}
    if taux is not None:
        paires = historique(apprentissage)
        for u, i, nb, age in zip(paires["u"], paires["i"], paires["nb_emprunts"], paires["age_jours"]):
            chance[(int(u), int(i))] = taux.get((case_age(age), min(nb, 4)), 0)

    data_matrix = create_data_matrix(apprentissage)
    item_similarity = cosine_similarity(data_matrix.T, dense_output=False)
    similarity = beta * item_similarity + (1 - beta) * similarite_texte
    user_matrix = create_user_matrix(apprentissage, demi_vie)
    user_similarity, weighted_matrix, profile_matrix = preparer_user_knn(apprentissage, reglages)

    populaires = apprentissage["i"].value_counts().index[:10].tolist()
    verite = cible.groupby("u")["i"].apply(set).to_dict()

    reco = {alpha: {} for alpha in alphas}
    for user in verite:
        score_item = normaliser(user_matrix[user].dot(similarity).toarray()[0])
        score_user = normaliser(score_user_knn(user, user_similarity, weighted_matrix, profile_matrix, reglages))
        deja_lus = data_matrix[user].indices  # livres déjà empruntés par ce user

        for alpha in alphas:
            scores = alpha * score_item + (1 - alpha) * score_user
            scores[deja_lus] *= poids_relecture
            if taux is not None:
                for i in deja_lus:
                    scores[i] = scores[i] + poids_taux * chance[(int(user), int(i))]
            liste = [i for i in np.argsort(-scores)[:10] if scores[i] > 0]
            for i in populaires:
                if len(liste) < 10 and i not in liste:
                    liste.append(i)
            reco[alpha][user] = liste

    return {alpha: evaluer(reco[alpha], verite) for alpha in alphas}

# choisir alpha sur la validation (alpha = 1 : item-item seul, alpha = 0 : user-user seul)
alphas = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
versions_hybride = {"v1 (user-user v10)": reglages_v10}
if embeddings is not None:
    versions_hybride["v2 (user-user v12 + embeddings)"] = reglages_v12

resultats_hybride = []
meilleur_alpha = {}
for version, reglages in versions_hybride.items():
    print("\nHybride", version, "sur la VALIDATION :")
    resultats_alpha = tester_hybride(train, validation, meilleure_demi_vie, meilleur_beta, alphas, reglages)
    meilleur_score = -1
    for alpha in alphas:
        score = resultats_alpha[alpha]["MAP@10"]
        print("  alpha =", alpha, "| MAP@10 =", round(score, 5))
        resultats_hybride.append({"version": version, "alpha": alpha, "poids_relecture": 1.0, "MAP@10": score})
        if score > meilleur_score:
            meilleur_score = score
            meilleur_alpha[version] = alpha
    print("Meilleur alpha :", meilleur_alpha[version])

# hybride v3 = hybride v2 + poids_relecture, choisi avec alpha sur la validation
meilleur_relecture = 1.0
if embeddings is not None:
    print("\nHybride v3 (v2 + poids_relecture) sur la VALIDATION :")
    meilleur_score = -1
    # les livres déjà lus sont presque toujours devant les autres : au-dessus de 1, rien ne change
    for poids_relecture in [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        resultats_alpha = tester_hybride(train, validation, meilleure_demi_vie, meilleur_beta, alphas,
                                         reglages_v12, poids_relecture)
        for alpha in alphas:
            score = resultats_alpha[alpha]["MAP@10"]
            resultats_hybride.append({"version": "v3 (v2 + poids_relecture)", "alpha": alpha,
                                      "poids_relecture": poids_relecture, "MAP@10": score})
            if score > meilleur_score:
                meilleur_score = score
                meilleur_alpha["v3"] = alpha
                meilleur_relecture = poids_relecture
        meilleur_ici = max(resultats_alpha, key=lambda a: resultats_alpha[a]["MAP@10"])
        print("  poids_relecture =", poids_relecture, "| meilleur alpha =", meilleur_ici,
              "| MAP@10 =", round(resultats_alpha[meilleur_ici]["MAP@10"], 5))
    print("Meilleur : alpha =", meilleur_alpha["v3"], "| poids_relecture =", meilleur_relecture)
resultats_hybride = pd.DataFrame(resultats_hybride)


#  4 ter. TEXTE DE BASE OU ENRICHI ? (mêmes réglages que l'hybride v2)
resultats_texte = []
if embeddings is not None:
    alpha_v2 = meilleur_alpha["v2 (user-user v12 + embeddings)"]
    print("\nTexte du TF-IDF sur la VALIDATION (hybride v2, alpha =", alpha_v2, ") :")
    for nom, texte in textes.items():
        resultats_alpha = tester_hybride(train, validation, meilleure_demi_vie, meilleur_beta, [alpha_v2],
                                         reglages_v12, similarite_texte=similarite_du_texte(texte))
        score = resultats_alpha[alpha_v2]["MAP@10"]
        print("  ", nom, "| MAP@10 =", round(score, 5))
        resultats_texte.append({"texte": nom, "MAP@10 validation": score})


#  4 quater. HYBRIDE V4 = HYBRIDE V2 + CHANCE D'ÊTRE REPRIS (piste A)
# taux appris sur train, poids_taux et alpha choisis sur la validation (poids 0 = hybride v2)
# bonus ajouté (pas multiplié) : sinon les livres déjà lus passent derrière les autres
resultats_v4 = []
meilleur_poids_taux = 0
if embeddings is not None:
    taux_train = apprendre_taux(train)
    print("\nChance d'être repris (apprise sur train) :")
    afficher_taux(taux_train)

    print("\nHybride v4 (v2 + chance d'être repris) sur la VALIDATION :")
    meilleur_score = -1
    for poids_taux in [0, 0.5, 1, 2, 5]:
        resultats_alpha = tester_hybride(train, validation, meilleure_demi_vie, meilleur_beta, alphas, reglages_v12,
                                         taux=taux_train, poids_taux=poids_taux)
        meilleur_ici = 0
        for alpha in alphas:
            score = resultats_alpha[alpha]["MAP@10"]
            resultats_v4.append({"poids_taux": poids_taux, "alpha": alpha, "MAP@10": score})
            if score > resultats_alpha[meilleur_ici]["MAP@10"]:
                meilleur_ici = alpha
            if score > meilleur_score:
                meilleur_score = score
                meilleur_alpha["v4"] = alpha
                meilleur_poids_taux = poids_taux
        print("  poids_taux =", poids_taux, "| meilleur alpha =", meilleur_ici,
              "| MAP@10 =", round(resultats_alpha[meilleur_ici]["MAP@10"], 5))
    print("Meilleur : alpha =", meilleur_alpha["v4"], "| poids_taux =", meilleur_poids_taux)


#  COMPARER LES MODÈLES SUR LE TEST (apprentissage = train + validation)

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
    nom_k = "tous" if meilleur_k is None else str(meilleur_k)
    resultats_test.append({"modele": "v4 + embeddings (k " + nom_k + ", gamma " + str(meilleur_gamma) + ")",
                       **tester(train_et_validation, test, demi_vie=meilleure_demi_vie, beta=meilleur_beta, gamma=meilleur_gamma, k=meilleur_k)})


# pour chaque version : user-user seul (alpha = 0) et hybride (meilleur alpha)
for version, reglages in versions_hybride.items():
    alpha = meilleur_alpha[version]
    resultats_alpha_test = tester_hybride(train_et_validation, test, meilleure_demi_vie, meilleur_beta, [0, alpha], reglages)
    resultats_test.append({"modele": "user-user seul, " + version, **resultats_alpha_test[0]})
    resultats_test.append({"modele": "hybride " + version + " (alpha " + str(alpha) + ")",
                           **resultats_alpha_test[alpha]})

if embeddings is not None:
    alpha = meilleur_alpha["v3"]
    resultats_alpha_test = tester_hybride(train_et_validation, test, meilleure_demi_vie, meilleur_beta, [alpha],
                                          reglages_v12, meilleur_relecture)
    resultats_test.append({"modele": "hybride v3 (alpha " + str(alpha) + ", relecture " + str(meilleur_relecture) + ")",
                           **resultats_alpha_test[alpha]})

# hybride v2 avec les textes enrichis
if embeddings is not None:
    alpha_v2 = meilleur_alpha["v2 (user-user v12 + embeddings)"]
    for nom, texte in textes.items():
        if nom != "texte de base":
            resultats_alpha_test = tester_hybride(train_et_validation, test, meilleure_demi_vie, meilleur_beta, [alpha_v2],
                                                  reglages_v12, similarite_texte=similarite_du_texte(texte))
            resultats_test.append({"modele": "hybride v2, " + nom, **resultats_alpha_test[alpha_v2]})

# hybride v4 : taux réappris sur train + validation, fenêtre = durée du test (231 j)
if embeddings is not None:
    alpha = meilleur_alpha["v4"]
    duree_test = round((test["t"].max() - test["t"].min()) / un_jour)
    taux_test = apprendre_taux(train_et_validation, fenetre=duree_test)
    resultats_alpha_test = tester_hybride(train_et_validation, test, meilleure_demi_vie, meilleur_beta, [alpha], reglages_v12,
                                          taux=taux_test, poids_taux=meilleur_poids_taux)
    resultats_test.append({"modele": "hybride v4 (alpha " + str(alpha) + ", poids_taux " + str(meilleur_poids_taux) + ")",
                           **resultats_alpha_test[alpha]})

resultats_test = pd.DataFrame(resultats_test)
print(resultats_test.round(4).to_string(index=False))

# sauvegarder pour le README
resultats_validation.to_csv("experiments_item_validation.csv", index=False)
resultats_test.to_csv("experiments_item.csv", index=False)
pd.DataFrame(resultats_embeddings).to_csv("experiments_item_embeddings.csv", index=False)
resultats_hybride.to_csv("experiments_hybride.csv", index=False)
pd.DataFrame(resultats_texte).to_csv("experiments_texte.csv", index=False)
pd.DataFrame(resultats_v4).to_csv("experiments_hybride_v4.csv", index=False)
print("\nrésultats sauvegardés dans experiments_item.csv, experiments_item_validation.csv, experiments_item_embeddings.csv,",
      "experiments_hybride.csv, experiments_texte.csv et experiments_hybride_v4.csv")