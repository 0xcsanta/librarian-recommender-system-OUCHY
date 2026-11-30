# Sonde Kaggle : recommander seulement l'historique du user, du plus récent au plus ancien
# - ce n'est pas un modèle : ça sert à comprendre ce que Kaggle récompense
# - en local (validation) : MAP@10 = 0.161
#   * si Kaggle donne ~0.15-0.16 : Kaggle ressemble à notre validation
#   * si Kaggle donne beaucoup plus : Kaggle récompense plus les relectures que notre validation

import os
import pandas as pd

interactions = pd.read_csv("data/cleaned/interactions.csv")
submission = pd.read_csv("data/raw/sample_submission.csv")

# date du dernier emprunt de chaque paire (user, livre), du plus récent au plus ancien
dernier = interactions.groupby(["u", "i"])["t"].max().reset_index()
dernier = dernier.sort_values("t", ascending=False)
historique = dernier.groupby("u")["i"].apply(list).to_dict()

top_populaires = interactions["i"].value_counts().index[:10].tolist()

recommandations = []
for user in submission["user_id"]:
    reco = historique.get(user, [])[:10]
    for i in top_populaires:  # compléter avec les populaires si l'historique a moins de 10 livres
        if len(reco) < 10 and i not in reco:
            reco.append(i)
    recommandations.append(" ".join(str(i) for i in reco))

submission["recommendation"] = recommandations

os.makedirs("submission", exist_ok=True)
submission.to_csv("submission/sonde_historique.csv", index=False)
print(submission.head())
