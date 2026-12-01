from base64 import b64encode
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
dossier_soumission = projet / "submission"
recommandations_csv = dossier_soumission / "fusion_user_item.csv"
ancien_csv = dossier_soumission / "fusion_nathan_user_item.csv"

if not recommandations_csv.is_file() and ancien_csv.is_file():
    recommandations_csv = ancien_csv

DUREE_TRAJET = 3


def image_locale(chemin):
    """Intègre une image locale à la scène ou à la liste des livres."""
    mime = "image/png" if chemin.suffix == ".png" else "image/jpeg"
    contenu = b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{contenu}"


@st.cache_data
def charger_donnees(chemin_catalogue, chemin_rec, dates_modification):
    """Charge le catalogue et les listes de livres pour la recherche."""
    catalogue = pd.read_csv(
        chemin_catalogue,
        usecols=["i", "Title", "Author"],
        keep_default_na=False,
        dtype={"Title": str, "Author": str},
    ).set_index("i", verify_integrity=True)

    predictions = pd.read_csv(
        chemin_rec,
        usecols=["user_id", "recommendation"],
    ).set_index("user_id", verify_integrity=True)

    return catalogue, predictions


def livres_du_lecteur(numero):
    """Retrouve les dix livres dans l'ordre des recommandations."""
    # Les dates de modification actualisent les données si un CSV change.
    dates = (
        catalogue_csv.stat().st_mtime_ns,
        recommandations_csv.stat().st_mtime_ns,
    )
    catalogue, predictions = charger_donnees(
        catalogue_csv, recommandations_csv, dates
    )

    if numero not in predictions.index:
        raise ValueError("Reader ID not found.")

    ids = [int(i) for i in str(predictions.loc[numero, "recommendation"]).split()]

    if len(ids) != 10 or len(set(ids)) != 10 or not set(ids).issubset(catalogue.index):
        raise ValueError("The recommendations do not match the book catalog.")

    return catalogue.loc[ids]


def afficher_livres(livres, numero):
    """Prépare le panneau avec les titres, les auteurs et les couvertures disponibles."""
    lignes = []

    for livre_id, livre in livres.iterrows():
        titre = escape(livre["Title"] or "Untitled")
        auteur = escape(livre["Author"] or "Unknown author")
        couverture = ""

        for extension in (".jpg", ".png"):
            chemin = projet / "data" / "covers" / f"{livre_id}{extension}"
            if chemin.is_file():
                couverture = (
                    f'<img class="couverture" src="{image_locale(chemin)}" alt="">'
                )
                break

        lignes.append(
            f"<li>{couverture}<strong>{titre}</strong><br><span>{auteur}</span></li>"
        )

    return (
        '<details class="resultats" open>'
        f"<summary>Top 10 books for reader {numero}</summary>"
        '<p class="modele">user-user + item-item + embeddings<br>'
        f"{escape(recommandations_csv.name)}</p>"
        f'<ol>{"".join(lignes)}</ol></details>'
    )


resultats = ""

with st.container(key="commande"):
    with st.form("recherche", border=False):
        saisie = st.text_input("Reader ID", placeholder="e.g. 56")
        chercher = st.form_submit_button("Find my books")

    if chercher:
        if not saisie.strip().isdecimal():
            st.error("Enter a reader ID.")
        else:
            numero = int(saisie)

            try:
                livres = livres_du_lecteur(numero)
                resultats = afficher_livres(livres, numero)
                st.session_state.trajet = st.session_state.get("trajet", 0) + 1
            except FileNotFoundError as erreur:
                st.error(f"Missing file: {Path(erreur.filename).name}")
            except ValueError as erreur:
                st.error(str(erreur))

# Le compteur rejoue le trajet à chaque recherche.
trajet = st.session_state.get("trajet", 0)
classe_ecran = "ecran en-recherche" if resultats else "ecran"

st.html(f"""
<style>
    [data-testid="stHeader"] {{ display: none; }}
    [data-testid="stMainBlockContainer"] {{ max-width: none; padding: 0; }}

    .st-key-commande {{
        position: fixed;
        left: 1rem;
        bottom: 1rem;
        z-index: 10;
        width: min(19rem, calc(100vw - 2rem));
        padding: .75rem;
        border-radius: .75rem;
        background: #fff;
        color: #222;
        box-shadow: 0 3px 15px #29160865;
    }}

    .st-key-commande [data-testid="stWidgetLabel"] p {{
        color: #222;
    }}

    .st-key-commande [data-testid="InputInstructions"] {{
        display: none;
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

    /* La liste apparaît quand le libraire est de retour. */
    .resultats {{
        position: absolute;
        z-index: 3;
        top: 1rem;
        right: 1rem;
        width: min(22rem, calc(100% - 2rem));
        max-height: calc(100dvh - 13rem);
        overflow: auto;
        padding: 1rem;
        border-radius: .75rem;
        background: #fff;
        color: #222;
        animation: afficher-{trajet} .2s {DUREE_TRAJET}s both;
    }}

    @keyframes afficher-{trajet} {{
        from {{ opacity: 0; visibility: hidden; }}
        to {{ opacity: 1; visibility: visible; }}
    }}

    .resultats summary {{
        font-weight: bold;
        cursor: pointer;
    }}

    .resultats .modele {{
        font-size: .85rem;
    }}

    .resultats li {{
        margin-bottom: .65rem;
        min-height: 2.4rem;
    }}

    .couverture {{
        float: right;
        max-width: 2rem;
        max-height: 2.4rem;
        margin-left: .5rem;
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