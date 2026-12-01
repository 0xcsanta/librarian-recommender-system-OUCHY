# Application Streamlit : le libraire va chercher 10 livres pour un lecteur
# - les recommandations sont lues dans les CSV faits par nos modèles (dossier submission/) : l'app tourne hors ligne
# - pour chaque livre on dit si c'est un livre à reprendre ou un nouveau livre, et pourquoi il est proposé
# - les couvertures viennent d'Open Library (internet) : sans internet, l'app marche mais sans couvertures
# - scène et animation du libraire : Nathan
# lancer depuis la racine du projet : streamlit run app/app.py

from base64 import b64encode
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Librairie Ouchy", layout="wide")

dossier_app = Path(__file__).resolve().parent
projet = dossier_app.parent
assets = dossier_app / "assets"

decor = assets / "decor librairie.png"
libraire_face = assets / "libraire face.png"
libraire_dos = assets / "libraire dos.png"
avant_plan = assets / "avant_plan.png"

catalogue_csv = projet / "data" / "cleaned" / "items.csv"
interactions_csv = projet / "data" / "cleaned" / "interactions.csv"
dossier_soumission = projet / "submission"

# notre modèle final (src/merge user item/fusion_user_item.py)
recommandations_csv = dossier_soumission / "fusion_user_item.csv"
ancien_csv = dossier_soumission / "fusion_nathan_user_item.csv"
if not recommandations_csv.is_file() and ancien_csv.is_file():
    recommandations_csv = ancien_csv
nom_modele = "Final hybrid: user-user CF + item-item CF + TF-IDF + embeddings"
score_kaggle = "0.17462"

DUREE_TRAJET = 3


def image_locale(chemin):
    """Intègre une image locale à la scène."""
    mime = "image/png" if chemin.suffix == ".png" else "image/jpeg"
    contenu = b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{contenu}"


# les dates de modification des fichiers servent seulement à recharger les données si un CSV change
@st.cache_resource
def charger_donnees(date_catalogue, date_interactions):
    """Charge le catalogue et l'historique des lecteurs (une seule fois)."""
    items = pd.read_csv(catalogue_csv, usecols=["i", "Title", "Author", "ISBN Valid", "Subjects"],
                        dtype=str, keep_default_na=False)

    # livres[i] = titre, auteur, premier ISBN, liste des sujets
    livres = {}
    nb_livres_par_sujet = {}
    for i, titre, auteur, isbn, sujets in zip(items["i"], items["Title"], items["Author"],
                                              items["ISBN Valid"], items["Subjects"]):
        liste_sujets = []
        for s in sujets.split(" | "):
            if s != "":
                liste_sujets.append(s)
                nb_livres_par_sujet[s] = nb_livres_par_sujet.get(s, 0) + 1
        livres[int(i)] = {
            "titre": titre,
            "auteur": auteur,
            "isbn": isbn.split(" | ")[0],
            "sujets": liste_sujets,
        }

    # historique[user][livre] = (nombre d'emprunts, date du dernier emprunt)
    # lecteurs[livre] = ensemble des lecteurs qui l'ont emprunté
    interactions = pd.read_csv(interactions_csv)
    paires = interactions.groupby(["u", "i"])["t"].agg(["count", "max"]).reset_index()
    historique = {}
    lecteurs = {}
    for u, i, nb, dernier in zip(paires["u"], paires["i"], paires["count"], paires["max"]):
        u = int(u)
        i = int(i)
        if u not in historique:
            historique[u] = {}
        historique[u][i] = (int(nb), int(dernier))
        if i not in lecteurs:
            lecteurs[i] = set()
        lecteurs[i].add(u)

    # livres classés du plus populaire au moins populaire (nombre de lecteurs différents)
    populaires = paires["i"].value_counts().index.tolist()

    return livres, nb_livres_par_sujet, historique, lecteurs, populaires


@st.cache_data
def charger_recommandations(chemin, date_modification):
    """Lit un fichier de soumission : reco[user] = liste des 10 livres."""
    table = pd.read_csv(chemin)
    reco = {}
    for user, texte in zip(table["user_id"], table["recommendation"]):
        ids = []
        for x in str(texte).split():
            ids.append(int(x))
        reco[int(user)] = ids
    return reco


def lecteurs_demo(historique):
    """Choisit quelques lecteurs intéressants à montrer."""
    gros_lecteur = None
    relecteur = None
    nouveau = None
    typique = None
    max_livres = 0
    max_relectures = 0
    for u in sorted(historique):
        nb_livres = len(historique[u])
        nb_relectures = 0
        for livre in historique[u]:
            if historique[u][livre][0] >= 2:  # emprunté au moins 2 fois
                nb_relectures += 1
        if nb_livres > max_livres:
            max_livres = nb_livres
            gros_lecteur = u
        if nb_relectures > max_relectures:
            max_relectures = nb_relectures
            relecteur = u
        if nouveau is None and nb_livres == 1:
            nouveau = u
        if typique is None and nb_livres == 6 and nb_relectures >= 1:
            typique = u

    demo = {}
    demo[f"Reader {typique} - typical reader (6 books)"] = typique
    demo[f"Reader {relecteur} - loves re-reading ({max_relectures} books borrowed again)"] = relecteur
    demo[f"Reader {gros_lecteur} - big reader ({max_livres} books)"] = gros_lecteur
    demo[f"Reader {nouveau} - new reader (1 book)"] = nouveau
    return demo


def date_lisible(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%d %b %Y")


def court(titre):
    if len(titre) > 55:
        return titre[:52] + "..."
    return titre


def expliquer(user, livre, livres, nb_livres_par_sujet, historique, lecteurs, populaires):
    """Dit si le livre est à reprendre ou nouveau, et pourquoi il est proposé."""
    deja_lus = historique[user]

    # 1. livre déjà emprunté par le lecteur
    if livre in deja_lus:
        nb, dernier = deja_lus[livre]
        if nb == 1:
            return "again", f"You borrowed it on {date_lisible(dernier)}. Time to borrow it again?"
        return "again", f"You borrowed it {nb} times, last on {date_lisible(dernier)}."

    # 2. nouveau livre : on cherche le livre de l'historique qui lui ressemble le plus
    raisons = []
    info = livres[livre]

    # même auteur
    for h in deja_lus:
        if info["auteur"] != "" and livres[h]["auteur"] == info["auteur"]:
            raisons.append(f"Same author as “{court(livres[h]['titre'])}”, which you borrowed.")
            break

    # sujet en commun : on prend le sujet le plus rare (le plus précis)
    if len(raisons) == 0:
        meilleur_sujet = None
        meilleur_livre = None
        for h in deja_lus:
            for s in info["sujets"]:
                if s in livres[h]["sujets"]:
                    if meilleur_sujet is None or nb_livres_par_sujet[s] < nb_livres_par_sujet[meilleur_sujet]:
                        meilleur_sujet = s
                        meilleur_livre = h
        if meilleur_sujet is not None:
            raisons.append(f"Same subject as “{court(livres[meilleur_livre]['titre'])}”: {meilleur_sujet}.")

    # lecteurs en commun (c'est le filtrage collaboratif)
    meilleur_nb = 0
    meilleur_livre = None
    for h in deja_lus:
        nb_communs = len(lecteurs.get(livre, set()) & lecteurs.get(h, set()))
        if nb_communs > meilleur_nb:
            meilleur_nb = nb_communs
            meilleur_livre = h
    if meilleur_nb == 1:
        raisons.append(f"A reader who borrowed “{court(livres[meilleur_livre]['titre'])}” also borrowed this one.")
    elif meilleur_nb > 1:
        raisons.append(f"{meilleur_nb} readers who borrowed “{court(livres[meilleur_livre]['titre'])}” "
                       "also borrowed this one.")

    if len(raisons) == 0:
        if livre in populaires[:100]:
            raisons.append("One of the most borrowed books of the library.")
        else:
            raisons.append("Borrowed by readers with tastes similar to yours.")

    return "new", " ".join(raisons)


def couverture(livre_id, isbn, avec_couvertures):
    """Couverture locale si elle existe, sinon Open Library (avec internet)."""
    for extension in (".jpg", ".png"):
        chemin = projet / "data" / "covers" / f"{livre_id}{extension}"
        if chemin.is_file():
            return f'<img src="{image_locale(chemin)}" alt="">'
    if avec_couvertures and isbn != "":
        # sans couverture, Open Library renvoie une image vide : on voit alors le fond de la case
        return f'<img src="https://covers.openlibrary.org/b/isbn/{escape(isbn)}-M.jpg" alt="" loading="lazy">'
    return ""


def afficher_livres(numero, ids, filtre, avec_couvertures,
                    livres, nb_livres_par_sujet, historique, lecteurs, populaires):
    """Prépare le panneau : modèle utilisé, 10 livres avec étiquette et explication, derniers emprunts."""
    lignes = []
    # on met les nouveaux livres en premier, puis les livres à reprendre (chaque groupe garde l'ordre du modèle)
    nouveaux = []
    a_reprendre = []
    for livre in ids:
        sorte, pourquoi = expliquer(numero, livre, livres, nb_livres_par_sujet, historique, lecteurs, populaires)
        if sorte == "new":
            nouveaux.append((livre, sorte, pourquoi))
        else:
            a_reprendre.append((livre, sorte, pourquoi))
    nb_nouveaux = len(nouveaux)
    nb_reprendre = len(a_reprendre)
    ordre = nouveaux + a_reprendre

    for rang in range(len(ordre)):
        livre, sorte, pourquoi = ordre[rang]
        if sorte == "again":
            etiquette = '<span class="badge again">↺ Borrow again</span>'
        else:
            etiquette = '<span class="badge new">✦ New for you</span>'

        if filtre == "Borrow again" and sorte != "again":
            continue
        if filtre == "New for you" and sorte != "new":
            continue

        info = livres[livre]
        titre = escape(info["titre"] or "Untitled")
        auteur = escape(info["auteur"] or "Unknown author")
        lignes.append(
            f'<li class="livre">'
            f'<div class="rang">{rang + 1}</div>'
            f'<div class="cover">{couverture(livre, info["isbn"], avec_couvertures)}</div>'
            f'<div class="infos">{etiquette}<strong>{titre}</strong>'
            f'<span class="auteur">{auteur}</span>'
            f'<span class="pourquoi">{escape(pourquoi)}</span></div>'
            f'</li>'
        )

    if len(lignes) == 0:
        lignes.append('<li class="vide">No book in this list for this reader.</li>')

    # les 5 derniers livres empruntés par le lecteur
    deja_lus = historique[numero]
    par_date = []
    for i in deja_lus:
        par_date.append((deja_lus[i][1], i))
    par_date.sort(reverse=True)  # du plus récent au plus ancien
    lignes_historique = []
    for dernier, i in par_date[:5]:
        lignes_historique.append(f"<li>{escape(court(livres[i]['titre']))} "
                                 f"<span>({date_lisible(dernier)})</span></li>")

    return (
        '<div class="resultats">'
        f"<h2>Top 10 books for reader {numero}</h2>"
        f'<p class="modele"><b>Model:</b> {escape(nom_modele)}<br>'
        f"Kaggle MAP@10: {score_kaggle} · computed offline</p>"
        f'<p class="resume">✦ {nb_nouveaux} new for you · ↺ {nb_reprendre} to borrow again</p>'
        f'<ul class="liste">{"".join(lignes)}</ul>'
        f'<details><summary>Last books borrowed by this reader ({len(deja_lus)} in total)</summary>'
        f'<ul class="historique">{"".join(lignes_historique)}</ul></details>'
        "</div>"
    )


# CHARGEMENT

erreur_donnees = None
try:
    livres, nb_livres_par_sujet, historique, lecteurs, populaires = charger_donnees(
        catalogue_csv.stat().st_mtime_ns, interactions_csv.stat().st_mtime_ns)
    demo = lecteurs_demo(historique)
except FileNotFoundError as erreur:
    erreur_donnees = f"Missing file: {Path(erreur.filename).name}. Run src/cleaning.py first."
    demo = {}

if erreur_donnees is None and not recommandations_csv.is_file():
    erreur_donnees = ("Missing file: submission/fusion_user_item.csv. "
                      "Run python \"src/merge user item/fusion_user_item.py\" first.")

noms_demo = ["-"]
for nom in demo:
    noms_demo.append(nom)


# FORMULAIRE

animer = False

with st.container(key="commande"):
    with st.form("recherche", border=False):
        saisie = st.text_input("Reader ID", placeholder="e.g. 56")
        choix_demo = st.selectbox("…or pick a demo reader", noms_demo)
        avec_couvertures = st.checkbox("Show covers (Open Library, needs internet)", value=True)
        chercher = st.form_submit_button("Find my books")

    filtre = st.radio("Show", ["All", "Borrow again", "New for you"], horizontal=True)

    if erreur_donnees is not None:
        st.error(erreur_donnees)
    elif chercher:
        texte = saisie.strip()
        numero = None
        if texte != "":
            if texte.isdecimal():
                numero = int(texte)
            else:
                st.error("A reader ID is a number, e.g. 56.")
        elif choix_demo != "-":
            numero = demo[choix_demo]
        else:
            st.error("Enter a reader ID or pick a demo reader.")

        if numero is not None:
            if numero not in historique:
                st.error("Reader ID not found (IDs go from 0 to 7837).")
            else:
                # on garde le choix en mémoire pour que le filtre marche sans refaire la recherche
                st.session_state.numero = numero
                st.session_state.couvertures = avec_couvertures
                st.session_state.trajet = st.session_state.get("trajet", 0) + 1
                animer = True


# RÉSULTATS

resultats = ""

if erreur_donnees is None and "numero" in st.session_state:
    numero = st.session_state.numero
    reco = charger_recommandations(recommandations_csv, recommandations_csv.stat().st_mtime_ns)
    ids = reco.get(numero, [])
    resultats = afficher_livres(numero, ids, filtre, st.session_state.couvertures,
                                livres, nb_livres_par_sujet, historique, lecteurs, populaires)

# l'animation du libraire est jouée seulement après une nouvelle recherche (pas quand on change le filtre)
trajet = st.session_state.get("trajet", 0)
classe_ecran = "ecran en-recherche" if animer else "ecran"

st.html(f"""
<style>
    [data-testid="stHeader"] {{ display: none; }}
    [data-testid="stMainBlockContainer"] {{ max-width: none; padding: 0; }}

    .st-key-commande {{
        position: fixed;
        left: 1rem;
        bottom: 1rem;
        z-index: 10;
        width: min(20rem, calc(100vw - 2rem));
        padding: .75rem;
        border-radius: .75rem;
        background: #fff;
        color: #222;
        box-shadow: 0 3px 15px #29160865;
    }}

    .st-key-commande [data-testid="stWidgetLabel"] p,
    .st-key-commande label p {{
        color: #222;
    }}

    .st-key-commande [data-testid="InputInstructions"] {{
        display: none;
    }}

    /* bouton bien visible, aux couleurs de la librairie */
    .st-key-commande button {{
        width: 100%;
        background: #8a5a2b;
        border: none;
        color: #fff;
        font-weight: bold;
    }}

    .st-key-commande button:hover {{
        background: #6e4520;
        color: #fff;
    }}

    .st-key-commande button p {{
        color: #fff;
    }}

    .ecran {{
        position: fixed;
        inset: 0;
        width: 100%;
        height: 100dvh;
        overflow: hidden;
    }}

    .scene {{
        position: absolute;
        left: 50%;
        top: 50%;
        width: max(100%, 133.34dvh);
        transform: translate(-50%, -50%);
    }}

    .scene-decor {{
        display: block;
        width: 100%;
    }}

    .scene-libraire {{
        position: absolute;
        left: 28%;
        bottom: 10%;
        width: 42%;
        transform-origin: center bottom;
        z-index: 1;
    }}

    .vue-face, .vue-dos {{
        display: block;
        width: 100%;
        image-rendering: pixelated;
    }}

    .vue-dos {{
        position: absolute;
        inset: 0;
        height: 100%;
        object-fit: contain;
        opacity: 0;
    }}

    .scene-avant-plan {{
        position: absolute;
        left: 49.5%;
        bottom: 10%;
        width: 55%;
        height: auto;
        transform: translateX(-50%);
        z-index: 2;
        pointer-events: none;
    }}

    /* Le libraire se retourne, attend devant les livres et revient. */
    .en-recherche .scene-libraire {{
        animation: trajet-{trajet} {DUREE_TRAJET}s ease-in-out both;
    }}

    .en-recherche .vue-face {{
        animation: face-{trajet} {DUREE_TRAJET}s step-end both;
    }}

    .en-recherche .vue-dos {{
        animation: dos-{trajet} {DUREE_TRAJET}s step-end both;
    }}

    @keyframes trajet-{trajet} {{
        0%, 5%, 100% {{ transform: translateY(0) scale(1); }}
        28%, 72% {{ transform: translateY(-8%) scale(.92); }}
    }}

    @keyframes face-{trajet} {{
        0%, 72%, 100% {{ opacity: 1; }}
        5% {{ opacity: 0; }}
    }}

    @keyframes dos-{trajet} {{
        0%, 72%, 100% {{ opacity: 0; }}
        5% {{ opacity: 1; }}
    }}

    /* Panneau des résultats : il apparaît quand le libraire est de retour. */
    .resultats {{
        position: absolute;
        z-index: 3;
        top: 1rem;
        right: 1rem;
        width: min(30rem, calc(100% - 2rem));
        max-height: calc(100dvh - 2rem);
        overflow: auto;
        padding: 1rem;
        border-radius: .75rem;
        background: #fff;
        color: #222;
        box-shadow: 0 3px 15px #29160865;
        font-size: .9rem;
    }}

    .en-recherche .resultats {{
        animation: afficher-{trajet} .2s {DUREE_TRAJET}s both;
    }}

    @keyframes afficher-{trajet} {{
        from {{ opacity: 0; visibility: hidden; }}
        to {{ opacity: 1; visibility: visible; }}
    }}

    .resultats h2 {{
        margin: 0 0 .4rem;
        font-size: 1.15rem;
    }}

    .resultats .modele {{
        margin: 0 0 .4rem;
        font-size: .8rem;
        color: #555;
    }}

    .resultats .resume {{
        margin: 0 0 .6rem;
        font-weight: bold;
    }}

    .liste {{
        list-style: none;
        margin: 0;
        padding: 0;
    }}

    .livre {{
        display: flex;
        gap: .6rem;
        padding: .55rem 0;
        border-top: 1px solid #eee;
    }}

    .rang {{
        width: 1.3rem;
        flex-shrink: 0;
        font-weight: bold;
        color: #8a5a2b;
    }}

    /* case de la couverture : le fond reste visible s'il n'y a pas de couverture */
    .cover {{
        width: 2.8rem;
        height: 4rem;
        flex-shrink: 0;
        border-radius: .2rem;
        background: linear-gradient(135deg, #c9a27a, #8a5a2b);
        overflow: hidden;
    }}

    .cover img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }}

    .infos {{
        display: flex;
        flex-direction: column;
        gap: .15rem;
        min-width: 0;
    }}

    .auteur {{
        color: #555;
    }}

    .pourquoi {{
        font-size: .8rem;
        color: #444;
        font-style: italic;
    }}

    .badge {{
        align-self: flex-start;
        padding: .05rem .45rem;
        border-radius: 1rem;
        font-size: .72rem;
        font-weight: bold;
    }}

    .badge.again {{
        background: #fdeccf;
        color: #8a4b00;
    }}

    .badge.new {{
        background: #d9f2e1;
        color: #1d6b3a;
    }}

    .vide {{
        padding: .5rem 0;
        color: #555;
    }}

    .resultats details {{
        margin-top: .6rem;
        font-size: .8rem;
    }}

    .resultats summary {{
        cursor: pointer;
        font-weight: bold;
    }}

    .historique {{
        margin: .3rem 0 0;
        padding-left: 1.1rem;
    }}

    .historique span {{
        color: #777;
    }}
</style>

<div class="{classe_ecran}">
    <div class="scene">
        <img class="scene-decor" src="{image_locale(decor)}" alt="Bookshop interior">

        <div class="scene-libraire" role="img" aria-label="Bookseller behind the counter">
            <img class="vue-face" src="{image_locale(libraire_face)}" alt="">
            <img class="vue-dos" src="{image_locale(libraire_dos)}" alt="">
        </div>

        <img class="scene-avant-plan" src="{image_locale(avant_plan)}" alt="">
    </div>

    {resultats}
</div>
""")
