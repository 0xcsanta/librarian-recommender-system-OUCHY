#item-item CF : recommander des livres proches de ceux que le user a déja lus

import os 
import numpy as np 
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")

n_users = interactions["u"].nunique()
n_items = len(items)



#matrice user-item : 1 si le user a emprunté un livre , 0 sinon
#(csrmatrix au lieu de np.zeros sinon la matrice est tropgrosse en memoire)

def create_data_matrix(data, n_users, n_items):
    data = data.drop_duplicates(["u", "i"])
    values = np.ones(len(data))
    return csr_matrix((values, (data["u"], data["i"])), shape=(n_users, n_items))

data_matrix = create_data_matrix(interactions, n_users, n_items)

item_similarity = cosine_similarity(data_matrix.T, dense_output=False) #similarité cosinus entre les livres



#cette fois on ajoute des poids pour chaque paire (user,ivre)
# plus le user a emprunté le libvre souvent plus il compte
#plus il l'a emprunté recement plus il compte(il perds la moitie de son poids tous les 180 jours car les donnes couvres environ 21 mois et un semestre dure 6 mois donc 6x30, les etudiants changent de livre a chque semestre )
#un emprunt perd de son importance apres un semestre 

demi_vie = 180

nb_emprunts = interactions.groupby(["u","i"])["t"].count() #combine de fois le user a emprunté
dernier = interactions.groupby(["u","i"])["t"].max() #date du dernier emprunt
paires = pd.DataFrame({"nb_emprunts":nb_emprunts,"dernier":dernier}).reset_index()

date_fin = interactions["t"].max()
paires["age_jours"] = (date_fin - paires["dernier"]) / 86400 #(nombre de secondes dans une hournne comme t est un timestamps unix le nombre de secondes ecoullees depuis le 1er janvier 1970, on convertit en jorus car demi_vie est en jours )
paires["poids"]= paires["nb_emprunts"]*0.5 ** (paires["age_jours"]/ demi_vie)

user_matrix = csr_matrix((paires["poids"], ( paires["u"], paires["i"])), shape= ( n_users,n_items))


top_populaires = interactions["i"].value_counts().index[:10].tolist() #10 livres les plus populaires

#10 recommandations pour chaque user

recommandations = []

for user in submission["user_id"]:
    scores = (user_matrix[user].dot(item_similarity)).toarray()[0]#score de chaque livre pour le user
    top_10 = np.argsort(-scores)[:10] #classement des livres par score
    reco = [] 

    for i in top_10:
        if scores[i] > 0:
            reco.append(i)

    #complter avec les populaires si pas assez de reco
    for i in top_populaires:
        if len(reco) < 10 and i not in reco:
            reco.append(i)
    recommandations.append(" ".join(str(i) for i in reco))

submission["recommendation"] = recommandations


os.makedirs("submission", exist_ok=True)
submission.to_csv("submission/item_knn_v2.csv", index=False)
print(submission.head())