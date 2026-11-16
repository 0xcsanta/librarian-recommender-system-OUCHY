#nettoyage des données data/raw to data/cleaned

import os
import pandas as pd

interactions = pd.read_csv("data/raw/interactions.csv")
items= pd.read_csv("data/raw/items.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")

print("interactions avant:", len(interactions))



 #interactions

 #supprimer les doubles scans : meme user, meme livre. moins d'1 jours d'ecart
un_jour = 86400 #en secondes

interactions["t"] = interactions["t"].astype(int) #le temps est en float

interactions = interactions.sort_values(["u", "i", "t"])
interactions["ecart_t"] = interactions.groupby(["u", "i"])["t"].diff()
interactions = interactions[~(interactions["ecart_t"] < un_jour)]

interactions = interactions.drop(columns=["ecart_t"])
interactions = interactions.sort_values(["u", "t"]).reset_index(drop=True)

print("interaction apres : ", len(interactions))


#ITEM
invisible = "[\u200e\u200f]" #caractères invisibles
#titre : enlever le "/"final la ponctuation et les espaces
items["Title"] = items["Title"].str.removesuffix(" /")
items["Title"] = items["Title"].str.strip(" /:;,")
items["Title"] = items["Title"].str.replace(r"\s+", " ", regex=True)

#auteur enlever les chiffres, les espaces et les ponctuations en début et fin de chaine
items["Author"] = items["Author"].str.replace(invisible, "", regex=True)
items["Author"] = items["Author"].str.split(r"\d",n=1).str[0]
items["Author"] = items["Author"].str.strip(" ,(.-)")
items["Author"] = items["Author"].str.removesuffix(", ca")
items["Author"] = items["Author"].str.replace(r"\s+", " ", regex=True)
items["Author"] = items["Author"].fillna("")

items["Publisher"] = items["Publisher"].str.replace(invisible, "", regex=True)
items["Publisher"] = items["Publisher"].str.strip().fillna("")

def clean_subjects(texte):
    if  pd.isna(texte):
        return ""

    resultat = []
    for n in texte.replace("--",";").split(";"):
        n = n.replace("[","").replace("]","")
        n = n.strip(" .*").lower()
        if n != "" and n not in resultat:
            resultat.append(n)

    return " | ".join(resultat)

def clean_isbn(texte):
    if pd.isna(texte):
        return ""

    resultat = []
    for n in texte.split(";"):
        n = n.strip()
        if n != "":
            resultat.append(n)
    return " | ".join(resultat)


items["Subjects"] = items["Subjects"].map(clean_subjects)
items["ISBN Valid"] = items["ISBN Valid"].map(clean_isbn)

items["text"] = items["Title"] + " " + items["Author"] + " " + items["Subjects"] 
items["text"] = items["text"].str.replace(r"\s+", " ", regex=True).str.strip()




os.makedirs("data/cleaned",exist_ok=True)
interactions.to_csv("data/cleaned/interactions.csv",index= False)
items.to_csv("data/cleaned/items.csv",index=False)
print("fichiers saved")