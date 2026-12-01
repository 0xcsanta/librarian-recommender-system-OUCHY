# Enrichissement avec un LLM local (Ollama, gemma4:12b) : genre + thèmes des livres sans info



import os
import json
import time
import requests
import pandas as pd

items = pd.read_csv("data/cleaned/items.csv")
open_library = pd.read_csv("data/enrichi/items_enrichis.csv").fillna("")

modele = "gemma4:12b"
adresse = "http://localhost:11434/api/chat"  # Ollama en local

quels_livres = "sans_info"

# genres repris de la colonne Subjects (mêmes mots pour le TF-IDF)
genres = [
    "roman", "roman policier", "thriller (roman)", "roman historique", "science-fiction", "fantasy",
    "roman d'amour", "roman psychologique", "roman d'aventures", "roman pour la jeunesse",
    "ouvrages pour la jeunesse", "livres d'images", "bandes dessinées", "mangas", "poésie", "théâtre",
    "contes", "nouvelles", "récits personnels", "biographie", "correspondance", "essai", "histoire",
    "philosophie", "sciences sociales", "psychologie", "sciences", "art", "guides pratiques", "manuel",
    "dictionnaire", "droit", "autre",
]

consigne = (
    "Tu aides une bibliothèque à classer ses livres. On te donne le titre, l'auteur et l'éditeur d'un livre.\n"
    "Réponds en JSON avec :\n"
    "- genre : un seul genre, choisi dans cette liste : " + ", ".join(genres) + "\n"
    "- themes : 3 à 5 thèmes en français, en minuscules, courts et simples comme dans le catalogue "
    "d'une bibliothèque (par exemple : famille, amour, guerre mondiale (1939-1945), moyen âge, suisse, enquête, voyage)\n"
    "Si tu ne connais pas le livre, déduis le genre et les thèmes du titre, de l'auteur et de l'éditeur. "
    "N'invente pas d'histoire."
)

# format JSON imposé à la réponse
forme_reponse = {
    "type": "object",
    "properties": {
        "genre": {"type": "string", "enum": genres},
        "themes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["genre", "themes"],
}


def charger(chemin):
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return {}

def sauver(dico, chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(dico, f, ensure_ascii=False)

# NaN -> "inconnu"
def texte(valeur):
    if type(valeur) == str:
        return valeur
    return "inconnu"

# question au LLM, 3 essais max
def demander(question):
    for essai in range(3):
        try:
            reponse = requests.post(adresse, timeout=300, json={
                "model": modele,
                "messages": [
                    {"role": "system", "content": consigne},
                    {"role": "user", "content": question},
                ],
                "format": forme_reponse,
                "think": False,           # pas de mode réflexion (plus rapide)
                "stream": False,
                "options": {"temperature": 0, "seed": 42},  # reproductible
            })
            if reponse.status_code == 200:
                return reponse.json()
        except Exception:
            print("retry")
        time.sleep(10)
    return None


try:
    requests.get("http://localhost:11434/api/version", timeout=10)
except Exception:
    print("Ollama crash")
    exit()


# GENRE + THÈMES, livre par livre

reponses = charger("data/enrichi/llm.json")  # clé = numéro du livre

a_faire = []
for i, sujets, ol_sujets, ol_resume in zip(items["i"], items["Subjects"],
                                           open_library["ol_sujets"], open_library["ol_description"]):
    sans_info = type(sujets) != str and ol_sujets == "" and ol_resume == ""
    if (quels_livres == "tous" or sans_info) and str(i) not in reponses:
        a_faire.append(i)
print("à faire :", len(a_faire))

debut = time.time()
for n in range(len(a_faire)):
    i = a_faire[n]
    question = ("Titre : " + texte(items.loc[i, "Title"]) +
                "\nAuteur : " + texte(items.loc[i, "Author"]) +
                "\nÉditeur : " + texte(items.loc[i, "Publisher"]))
    reponse = demander(question)
    if reponse is None:
        print("pas de réponse", i)
        continue

    try:
        contenu = json.loads(reponse["message"]["content"])
    except Exception:
        print("skip", i)
        continue

    themes = []
    for t in contenu["themes"]:
        themes.append(t.lower().strip())
    reponses[str(i)] = {
        "genre": contenu["genre"],
        "themes": themes,
        "tokens_lus": reponse["prompt_eval_count"],
        "tokens_ecrits": reponse["eval_count"],
        "secondes": reponse["total_duration"] / 1000000000,  # nanosecondes -> secondes
    }

    if n % 50 == 0:
        sauver(reponses, "data/enrichi/llm.json")
        print(n, "/", len(a_faire))

sauver(reponses, "data/enrichi/llm.json")


# CSV : une ligne par livre

lignes = []
for i in items["i"]:
    genre = ""
    themes = ""
    if str(i) in reponses:
        genre = reponses[str(i)]["genre"]
        themes = " | ".join(reponses[str(i)]["themes"])
        if genre == "autre":
            genre = ""
    lignes.append({"i": i, "llm_genre": genre, "llm_themes": themes})

llm = pd.DataFrame(lignes)
llm.to_csv("data/enrichi/items_llm.csv", index=False)


# coûts pour le README

tokens_lus = 0
tokens_ecrits = 0
secondes = 0
for r in reponses.values():
    tokens_lus = tokens_lus + r["tokens_lus"]
    tokens_ecrits = tokens_ecrits + r["tokens_ecrits"]
    secondes = secondes + r["secondes"]

print("livres :", len(reponses))
print("tokens lus :", tokens_lus, "| écrits :", tokens_ecrits)
print("temps :", round(secondes / 60), "min")
print(llm["llm_genre"][llm["llm_genre"] != ""].value_counts().head(15))
