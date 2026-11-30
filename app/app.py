from base64 import b64encode
from pathlib import Path

import streamlit as st


st.set_page_config(page_title="Librairie Ouchy", layout="wide")

assets = Path(__file__).resolve().parent / "assets"
decor = assets / "decor librairie.png"
libraire = assets / "libraire face.png"
avant_plan = assets / "avant_plan.png"


def image_png(chemin):
    contenu = b64encode(chemin.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{contenu}"


st.html(f"""
<style>
    [data-testid="stHeader"] {{
        display: none;
    }}

    [data-testid="stMainBlockContainer"] {{
        max-width: none;
        padding: 0;
    }}

    .ecran {{
        position: relative;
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
        height: auto;
    }}

    .scene-libraire {{
        position: absolute;
        left: 28%;
        bottom: 10%;
        width: 42%;
        height: auto;
        image-rendering: pixelated;
        z-index: 1;
    }}

    .scene-avant-plan {{
        position: absolute;
        left: 50%;
        bottom: 10%;
        width: 57%;
        height: auto;
        transform: translateX(-50%);
        z-index: 2;
        pointer-events: none;
    }}
</style>

<div class="ecran">
    <div class="scene">
        <img class="scene-decor" src="{image_png(decor)}" alt="Décor de la librairie">
        <img class="scene-libraire" src="{image_png(libraire)}" alt="Libraire">
        <img class="scene-avant-plan" src="{image_png(avant_plan)}" alt="">
    </div>
</div>
""")