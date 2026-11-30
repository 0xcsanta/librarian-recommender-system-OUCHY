# Préparation des données : ajouter des sujets et des résumés aux livres avec Open Library
# - on utilise Internet seulement ici, une seule fois
# - le modèle lit ensuite le fichier créé : il tourne 100 % hors ligne
# - étape 1 : pour chaque ISBN, on récupère la fiche "édition" du livre
# - étape 2 : pour chaque édition, on récupère la fiche "œuvre" (c'est là que sont les sujets et les résumés)
# - étape 3 : on crée data/enrichi/items_enrichis.csv
# - on sauvegarde au fur et à mesure : si le script s'arrête, il reprend là où il en était
# à lancer depuis la racine du projet : python src/enrichir_open_library.py (quelques heures)

import os
import json
import time
import requests
import pandas as pd

items = pd.read_csv("data/cleaned/items.csv")
os.makedirs("data/enrichi", exist_ok=True)

entete = {"User-Agent": "student-recsys-project/1.0"}


# lire un fichier de sauvegarde (s'il existe déjà)
def charger(chemin):
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return {}

# écrire un fichier de sauvegarde
def sauver(dico, chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(dico, f, ensure_ascii=False)

# télécharger une page (on réessaie 3 fois si ça ne marche pas)
def telecharger(url):
    for essai in range(3):
        try:
            reponse = requests.get(url, headers=entete, timeout=60)
            if reponse.status_code == 200:
                return reponse.json()
        except Exception:
            print("  problème de connexion, on réessaie")
        time.sleep(10)
    return None

# la description est parfois un texte, parfois {"type": ..., "value": "le texte"}
def lire_description(fiche):
    description = fiche.get("description", "")
    if type(description) == dict:
        description = description.get("value", "")
    if type(description) != str:  # parfois la case existe mais est vide (None)
        description = ""
    return description


# liste des ISBN de chaque livre : "x | y" devient ["x", "y"]
isbns_du_livre = {}
tous_les_isbns = []
for i, texte in zip(items["i"], items["ISBN Valid"]):
    if type(texte) == str:  # les cases vides sont des NaN, pas du texte
        liste = []
        for x in texte.split("|"):
            liste.append(x.strip())
            tous_les_isbns.append(x.strip())
        isbns_du_livre[i] = liste

print("livres avec un ISBN :", len(isbns_du_livre), "| ISBN à chercher :", len(tous_les_isbns))


# 1. FICHES "ÉDITION" (on demande 50 ISBN à la fois)

editions = charger("data/enrichi/editions.json")

a_faire = []
for x in tous_les_isbns:
    if x not in editions:
        a_faire.append(x)
print("\nÉtape 1 : ISBN restants :", len(a_faire))

for debut in range(0, len(a_faire), 50):
    paquet = a_faire[debut:debut + 50]
    url = "https://openlibrary.org/api/books?format=json&jscmd=details&bibkeys="
    for x in paquet:
        url = url + "ISBN:" + x + ","

    reponse = telecharger(url)
    if reponse is None:
        continue  # ce paquet sera refait au prochain lancement

    for x in paquet:
        if "ISBN:" + x not in reponse:
            editions[x] = None  # Open Library ne connaît pas ce livre
        else:
            details = reponse["ISBN:" + x]["details"]
            oeuvre = None
            if "works" in details:
                oeuvre = details["works"][0]["key"]  # par exemple "/works/OL123W"
            editions[x] = {
                "sujets": details.get("subjects", []),
                "description": lire_description(details),
                "oeuvre": oeuvre,
            }

    sauver(editions, "data/enrichi/editions.json")
    print("  ISBN traités :", min(debut + 50, len(a_faire)), "/", len(a_faire))
    time.sleep(1)  # on attend 1 seconde pour ne pas surcharger Open Library


# 2. FICHES "ŒUVRE" (une par une)

oeuvres = charger("data/enrichi/oeuvres.json")

a_faire = []
for edition in editions.values():
    if edition is not None and edition["oeuvre"] is not None:
        if edition["oeuvre"] not in oeuvres and edition["oeuvre"] not in a_faire:
            a_faire.append(edition["oeuvre"])
print("\nÉtape 2 : œuvres restantes :", len(a_faire), "(environ", round(len(a_faire) / 3600, 1), "h)")

for n in range(len(a_faire)):
    cle = a_faire[n]
    reponse = telecharger("https://openlibrary.org" + cle + ".json")
    if reponse is not None:
        oeuvres[cle] = {
            "sujets": reponse.get("subjects", []),
            "description": lire_description(reponse),
        }
    if n % 50 == 0:  # on sauvegarde toutes les 50 œuvres
        sauver(oeuvres, "data/enrichi/oeuvres.json")
        print("  œuvres traitées :", n, "/", len(a_faire))
    time.sleep(1)

sauver(oeuvres, "data/enrichi/oeuvres.json")


# 3. UNE LIGNE PAR LIVRE : tous les sujets et le plus long résumé trouvés

lignes = []
for i in items["i"]:
    sujets = []
    resume = ""
    for x in isbns_du_livre.get(i, []):  # on regarde tous les ISBN du livre
        edition = editions.get(x)
        if edition is None:
            continue
        fiches = [edition]
        if edition["oeuvre"] in oeuvres:
            fiches.append(oeuvres[edition["oeuvre"]])
        for fiche in fiches:
            for s in fiche["sujets"]:
                s = str(s).lower().strip()
                if s != "" and s not in sujets:  # pas de doublons
                    sujets.append(s)
            if len(fiche["description"]) > len(resume):
                resume = fiche["description"]
    lignes.append({"i": i, "ol_sujets": " | ".join(sujets), "ol_description": resume.strip()})

enrichis = pd.DataFrame(lignes)
enrichis.to_csv("data/enrichi/items_enrichis.csv", index=False)


# BILAN

avec_sujets = enrichis["ol_sujets"] != ""
avec_resume = enrichis["ol_description"] != ""
sans_sujets_au_depart = items["Subjects"].isna()

print("\nRésultat :")
print("  livres avec des sujets Open Library :", avec_sujets.sum(), "/", len(enrichis))
print("  livres avec un résumé :", avec_resume.sum(), "/", len(enrichis))
print("  livres SANS sujets au départ qui ont maintenant quelque chose :",
      (sans_sujets_au_depart & (avec_sujets | avec_resume)).sum(), "/", sans_sujets_au_depart.sum())
print("sauvegardé dans data/enrichi/items_enrichis.csv")
