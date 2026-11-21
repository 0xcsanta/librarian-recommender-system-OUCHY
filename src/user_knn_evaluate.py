# Validation locale du user-user CF
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def create_data_matrix(data, user_ids, item_ids, weight_column=None):
    pairs = data.drop_duplicates(["u", "i"])
    rows = user_ids.get_indexer(pairs["u"])
    columns = item_ids.get_indexer(pairs["i"])
    values = (np.ones(len(pairs), dtype=np.float32)
        if weight_column is None
        else pairs[weight_column].to_numpy(dtype=np.float32))
    return csr_matrix((values, (rows, columns)),shape=(len(user_ids), len(item_ids)))


def user_based_predict(data_matrix, similarity_row, epsilon=1e-9):
    scores = similarity_row.dot(data_matrix).toarray().ravel()
    return scores / (abs(similarity_row).sum() + epsilon)


def recommend(scores, item_ids, popular_items, k=10):
    positions = np.argsort(-scores, kind="stable")[:k]
    reco = [int(item_ids[p]) for p in positions if scores[p] > 0]
    for item_id in popular_items:
        if len(reco) == k:
            break
        if item_id not in reco:
            reco.append(int(item_id))
    return reco


def average_precision_at_k(actual, predicted, k=10):
    """AP@K : somme des précisions aux bonnes positions / min(K, nb de cibles)."""
    actual = set(actual)
    if not actual:
        return 0.0

    hits, score = 0, 0.0
    seen = set()
    for rank, item_id in enumerate(predicted[:k], start=1):
        if item_id in actual and item_id not in seen:
            hits += 1
            score += hits / rank
        seen.add(item_id)

    return score / min(k, len(actual))


interactions = pd.read_csv("data/cleaned/interactions.csv")
items = pd.read_csv("data/cleaned/items.csv")

n_neighbors = 100
demi_vie = 180

# Coupure temporelle propre à chaque utilisateur, comme dans Week_06.
ordered = interactions.sort_values(["u", "t", "i"]).copy()
time_rank = ordered.groupby("u")["t"].rank(method="dense", pct=True)
n_timestamps = ordered.groupby("u")["t"].transform("nunique")

# Garder les historiques à un seul instant uniquement dans l'apprentissage.
train_mask = (time_rank <= 0.8) | (n_timestamps == 1)
train_data = ordered.loc[train_mask, ["u", "i", "t"]].copy()
validation_data = ordered.loc[~train_mask, ["u", "i", "t"]].copy()

# Une cible est un livre distinct observé dans la validation de l'utilisateur.
ground_truth = validation_data.groupby("u")["i"].agg(set).to_dict()
if not ground_truth:
    raise ValueError("Aucun utilisateur ne possède de cible de validation.")

# Vérifier que chaque validation commence après l'apprentissage de son utilisateur.
first_validation = validation_data.groupby("u")["t"].min()
last_training = train_data.groupby("u")["t"].max().reindex(first_validation.index)
if not (last_training < first_validation).all():
    raise ValueError("La séparation ne respecte pas l'ordre temporel par utilisateur.")

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items["i"].unique()))

# Calculer les fréquences et les dernières dates uniquement sur l'apprentissage.
pairs = train_data.groupby(["u", "i"]).agg(frequence=("t", "size"),dernier=("t", "max")).reset_index()
pairs["age_jours"] = (train_data["t"].max() - pairs["dernier"]) / 86400
pairs["recence"] = 0.5 ** (pairs["age_jours"] / demi_vie)

matrices = {
    "Binaire_100": create_data_matrix(train_data, user_ids, item_ids),
    "Recence_180j_100": create_data_matrix(pairs, user_ids, item_ids, "recence"),
    "Frequence_100": create_data_matrix(pairs, user_ids, item_ids, "frequence")
}

# Les trois variantes partagent la même similarité binaire et les mêmes voisins.
similarity = cosine_similarity(matrices["Binaire_100"], dense_output=False)
similarity.setdiag(0)
similarity.eliminate_zeros()

popular_items = train_data["i"].value_counts().head(10).index.tolist()
totals = {"Popularite": 0.0, **{name: 0.0 for name in matrices}}

# Les livres déjà présents dans l'apprentissage restent candidats, comme en V1-V4.
for user_id, actual in ground_truth.items():
    totals["Popularite"] += average_precision_at_k(actual, popular_items)
    similarity_row = similarity.getrow(user_ids.get_loc(user_id))

    if similarity_row.nnz > n_neighbors:
        positions = np.argsort(-similarity_row.data, kind="stable")[n_neighbors:]
        similarity_row.data[positions] = 0
        similarity_row.eliminate_zeros()

    for name, matrix in matrices.items():
        scores = user_based_predict(matrix, similarity_row)
        predicted = recommend(scores, item_ids, popular_items)
        totals[name] += average_precision_at_k(actual, predicted)

results = pd.DataFrame([{"modele": name, "MAP@10": total / len(ground_truth)} for name, total in totals.items()]).sort_values("MAP@10", ascending=False)
print(results.round(5).to_string(index=False))