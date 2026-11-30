# Calculer les embeddings des livres avec Sentence-Transformers (cours TextEmbeddings)
# à lancer UNE seule fois : le résultat est sauvegardé dans data/embeddings.npy

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

items = pd.read_csv("data/cleaned/items.csv")
items["text"] = items["text"].fillna("")  # les cases vides redeviennent NaN à la lecture

# modèle multilingue (les livres sont en français, allemand et anglais)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

embeddings = model.encode(items["text"].tolist(), normalize_embeddings=True, show_progress_bar=True)

print("taille :", embeddings.shape)  
np.save("data/embeddings.npy", embeddings)
print("sauvegardé dans data/embeddings.npy")