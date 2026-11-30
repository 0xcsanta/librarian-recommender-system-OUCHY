# Evaluation commune : coupures temporelles globales 70 / 10 / 20
# Reglages sur la validation ; comparaison finale sur le test

import os
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def create_data_matrix(data, weight_column=None):
    pairs = data.drop_duplicates(["u", "i"])

    values = (
        np.ones(len(pairs), dtype=np.float32)
        if weight_column is None
        else pairs[weight_column].to_numpy(dtype=np.float32)
    )

    return csr_matrix(
        (
            values,
            (
                user_ids.get_indexer(pairs["u"]),
                item_ids.get_indexer(pairs["i"])
            )
        ),
        shape=(len(user_ids), len(item_ids))
    )


def create_user_matrix(data, demi_vie):
    pairs = data.groupby(["u", "i"]).agg(
        frequence=("t", "size"),
        dernier=("t", "max")
    ).reset_index()

    age = (data["t"].max() - pairs["dernier"]) / 86400
    pairs["poids"] = pairs["frequence"] * 0.5 ** (age / demi_vie)

    return create_data_matrix(pairs, "poids")


def recommander(scores, populaires, k=10):
    positions = np.flatnonzero(scores > 0)
    order = np.argsort(-scores[positions], kind="stable")[:k]
    reco = [int(item_ids[p]) for p in positions[order]]

    for item_id in populaires:
        if len(reco) == k:
            break
        if item_id not in reco:
            reco.append(int(item_id))

    return reco


def metriques_user(predits, vrais, k=10):
    vrais = set(vrais)

    if not vrais:
        return np.zeros(5)

    bons, somme_precision, premier_bon = 0, 0.0, 0
    seen = set()

    for rang, livre in enumerate(predits[:k], start=1):
        if livre in vrais and livre not in seen:
            bons += 1
            somme_precision += bons / rang

            if premier_bon == 0:
                premier_bon = rang

        seen.add(livre)

    return np.array([
        somme_precision / min(len(vrais), k),
        bons / k,
        bons / len(vrais),
        float(bons > 0),
        1 / premier_bon if premier_bon else 0.0
    ])


def evaluer(reco, verite):
    values = np.mean([
        metriques_user(reco[user], vrais)
        for user, vrais in verite.items()
    ], axis=0)

    return dict(zip(metric_names, values))


def normalize_scores(scores):
    values = np.maximum(
        np.asarray(scores, dtype=np.float64), 0
    )
    maximum = values.max(axis=-1, keepdims=True)

    return values / np.where(maximum > 0, maximum, 1)


def save_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    os.replace(temporary, path)


# Item-item : conserver les trois composantes de Clement
def tester_item(
    apprentissage, cible, item_similarity,
    demi_vie=None, beta=1.0, gamma=0
):
    similarity = (
        beta * item_similarity
        + (1 - beta) * text_similarity
    )

    user_matrix = (
        create_data_matrix(apprentissage)
        if demi_vie is None
        else create_user_matrix(apprentissage, demi_vie)
    )

    profils = (
        user_matrix.dot(embeddings)
        if gamma > 0
        else None
    )

    populaires = (
        apprentissage["i"].value_counts().head(10).index.tolist()
    )
    verite = cible.groupby("u")["i"].agg(set).to_dict()
    reco = {}

    for user in verite:
        position = user_ids.get_loc(user)

        scores = (
            user_matrix.getrow(position)
            .dot(similarity).toarray().ravel()
        )

        if gamma > 0:
            scores = scores + gamma * embeddings.dot(
                profils[position]
            )

        reco[user] = recommander(scores, populaires)

    return evaluer(reco, verite)


def keep_neighbors(similarity, n_neighbors):
    result = similarity.copy()

    for row in range(result.shape[0]):
        start, end = result.indptr[row:row + 2]

        if end - start > n_neighbors:
            remove = np.argsort(
                -result.data[start:end], kind="stable"
            )[n_neighbors:]

            result.data[start + remove] = 0

    result.eliminate_zeros()
    return result


def user_results(configs, totals, n_users):
    return pd.DataFrame([
        {
            **config,
            **dict(zip(metric_names, totals[index] / n_users))
        }
        for index, config in enumerate(configs)
    ])


# Evaluer plusieurs configurations user-user dans le meme passage
def tester_users(apprentissage, cible, configs, checkpoint):
    verite = cible.groupby("u")["i"].agg(set).to_dict()
    users = list(verite)

    if not users:
        raise ValueError("Aucun utilisateur evaluable.")

    totals = np.zeros(
        (len(configs), len(metric_names)),
        dtype=np.float64
    )
    done = 0

    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            totals = saved["totals"]
            done = int(saved["done"])

        if (
            totals.shape != (len(configs), len(metric_names))
            or not 0 <= done <= len(users)
        ):
            raise ValueError("Sauvegarde de progression incompatible.")

    print(
        f"User-user : {len(configs)} configurations | "
        f"{done}/{len(users)} utilisateurs traites"
    )

    if done == len(users):
        return user_results(configs, totals, len(users))

    binary = create_data_matrix(apprentissage)

    # L'IDF utilise seulement les utilisateurs presents dans l'apprentissage
    active_rows = np.flatnonzero(np.diff(binary.indptr) > 0)
    idf = TfidfTransformer(norm=None).fit(
        binary[active_rows].copy()
    )

    # Exposant IDF alpha fixe a 1
    profiles = binary.multiply(idf.idf_).tocsr()
    similarity = cosine_similarity(profiles, dense_output=False)
    similarity.setdiag(1.0)
    similarity.eliminate_zeros()

    matrices = {
        half_life: create_user_matrix(apprentissage, half_life)
        for half_life in {
            config["demi_vie_user"] for config in configs
        }
    }

    neighbor_cache = {}

    for n in sorted({config["n_voisins"] for config in configs}):
        nearest = keep_neighbors(similarity, n)

        for power in sorted({
            config["puissance"] for config in configs
        }):
            weights = nearest.copy()
            weights.data = weights.data ** float(power)
            neighbor_cache[(n, power)] = weights

    use_embeddings = any(
        config["avec_embeddings"] for config in configs
    )

    # Profil contenu fixe a 180 jours, comme notre V11
    content_profiles = (
        create_user_matrix(apprentissage, 180).dot(embeddings)
        if use_embeddings
        else None
    )

    populaires = (
        apprentissage["i"].value_counts().head(10).index.tolist()
    )
    positions = user_ids.get_indexer(users)

    for start in range(done, len(users), 64):
        stop = min(start + 64, len(users))

        content_scores = (
            normalize_scores(
                content_profiles[positions[start:stop]].dot(
                    embeddings.T
                )
            )
            if use_embeddings
            else None
        )

        for offset, user in enumerate(users[start:stop]):
            user_index = positions[start + offset]
            score_cache = {}

            for index, config in enumerate(configs):
                key = (
                    config["demi_vie_user"],
                    config["n_voisins"],
                    config["puissance"],
                    config["poids_soi"]
                )

                if key not in score_cache:
                    half_life, n, power, own_weight = key
                    row = neighbor_cache[(n, power)].getrow(
                        user_index
                    )

                    own = row.indices == user_index
                    row.data[own] *= own_weight
                    row.eliminate_zeros()

                    scores = row.dot(
                        matrices[half_life]
                    ).toarray().ravel()

                    score_cache[key] = (
                        scores / (abs(row).sum() + 1e-9)
                    )

                scores = score_cache[key]

                if config["avec_embeddings"]:
                    scores = (
                        0.9 * normalize_scores(scores)
                        + 0.1 * content_scores[offset]
                    )

                predits = recommander(scores, populaires)
                totals[index] += metriques_user(
                    predits, verite[user]
                )

        temporary = checkpoint.with_suffix(".tmp")

        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle, totals=totals, done=stop
            )

        os.replace(temporary, checkpoint)

        if stop % 1024 == 0 or stop == len(users):
            print(
                f"  {stop}/{len(users)} utilisateurs "
                "traites et sauvegardes"
            )

    return user_results(configs, totals, len(users))


metric_names = [
    "MAP@10", "Precision@10", "Recall@10",
    "HitRate@10", "MRR@10"
]

interactions_path = Path("data/cleaned/interactions.csv")
items_path = Path("data/cleaned/items.csv")
embeddings_path = Path("data/embeddings.npy")
ids_path = Path("data/embeddings_item_ids.npy")

interactions = pd.read_csv(interactions_path).sort_values(
    ["u", "t"]
)
items_raw = pd.read_csv(items_path)

if not items_raw["i"].is_unique:
    raise ValueError("Les identifiants des livres doivent etre uniques.")

user_ids = pd.Index(sorted(interactions["u"].unique()))
item_ids = pd.Index(sorted(items_raw["i"].unique()))

items = items_raw.iloc[
    pd.Index(items_raw["i"]).get_indexer(item_ids)
].reset_index(drop=True)

items["text"] = items["text"].fillna("")

embeddings = None

if embeddings_path.exists():
    vectors = np.load(embeddings_path, allow_pickle=False)

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(items)
        or vectors.shape[1] == 0
    ):
        raise ValueError(
            "Taille des embeddings incompatible avec le catalogue."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Les embeddings contiennent des valeurs non finies."
        )

    source_ids = pd.Index(
        np.load(ids_path, allow_pickle=False)
        if ids_path.exists()
        else items_raw["i"].to_numpy()
    )

    if (
        len(source_ids) != len(items)
        or not source_ids.is_unique
    ):
        raise ValueError("Identifiants des embeddings incorrects.")

    order = source_ids.get_indexer(item_ids)

    if (order < 0).any():
        raise ValueError(
            "Certains livres manquent dans les embeddings."
        )

    embeddings = vectors[order].astype(np.float32, copy=False)

signature = hashlib.sha256()

for path in [Path(__file__), interactions_path, items_path]:
    signature.update(path.read_bytes())

for path in [embeddings_path, ids_path]:
    if path.exists():
        signature.update(path.read_bytes())

output_dir = (
    Path("data/evaluation")
    / f"evaluation_commune_{signature.hexdigest()[:12]}"
)
output_dir.mkdir(parents=True, exist_ok=True)

# Meme split global que Clement : pas de groupby ici
rank = interactions["t"].rank(pct=True)

train = interactions.loc[rank <= 0.7].copy()
validation = interactions.loc[
    (rank > 0.7) & (rank <= 0.8)
].copy()
test = interactions.loc[rank > 0.8].copy()
train_et_validation = interactions.loc[rank <= 0.8].copy()

if any(data.empty for data in [train, validation, test]):
    raise ValueError("Une des trois periodes est vide.")

if not (
    train["t"].max() < validation["t"].min()
    and validation["t"].max() < test["t"].min()
):
    raise ValueError(
        "Les periodes ne sont pas strictement chronologiques."
    )

for name, data in [
    ("train", train),
    ("validation", validation),
    ("test", test)
]:
    dates = pd.to_datetime(data["t"], unit="s", utc=True)
    print(
        f"{name} : {len(data)} lignes | "
        f"{dates.min()} -> {dates.max()}"
    )

for name, learning, target in [
    ("validation", train, validation),
    ("test", train_et_validation, test)
]:
    cold = (
        target["u"].nunique()
        - target.loc[
            target["u"].isin(learning["u"]), "u"
        ].nunique()
    )

    print(
        f"{name} : {target['u'].nunique()} utilisateurs, "
        f"dont {cold} sans historique"
    )

print(f"Dossier des sauvegardes : {output_dir}")

mots_vides = [
    "de", "la", "le", "les", "des", "du", "et", "en", "un", "une", "au", "aux",
    "dans", "pour", "sur", "par", "avec", "sans", "ou", "qui", "que", "ce", "ces",
    "cette", "son", "sa", "ses", "leur", "leurs", "est", "sont", "il", "elle",
    "ils", "elles", "on", "nous", "vous", "je", "tu", "ne", "pas", "plus",
    "comme", "entre", "sous", "chez", "se", "the", "and", "of", "in", "to",
    "for", "with", "an", "by", "from", "at", "is", "und", "der", "die", "das",
    "den", "dem", "ein", "eine", "im", "zu", "von", "mit", "für", "auf",
    "aus", "zur", "zum"
]

tfidf = TfidfVectorizer(stop_words=mots_vides, min_df=2)

text_similarity = cosine_similarity(
    tfidf.fit_transform(items["text"]),
    dense_output=False
)

item_similarity_train = cosine_similarity(
    create_data_matrix(train).T,
    dense_output=False
)

# 1. Reglages item-item sur la validation
resultats_validation = []

for demi_vie, beta in product(
    [30, 90, 180, 365, 730],
    [1.0, 0.7, 0.5, 0.3]
):
    metrics = tester_item(
        train, validation, item_similarity_train,
        demi_vie, beta
    )

    resultats_validation.append({
        "demi_vie": demi_vie,
        "beta": beta,
        **metrics
    })

    print(
        f"Item-item validation : demi-vie={demi_vie}, "
        f"beta={beta}, MAP@10={metrics['MAP@10']:.5f}"
    )

resultats_validation = pd.DataFrame(resultats_validation)

meilleur_item = resultats_validation.sort_values(
    "MAP@10", ascending=False, kind="stable"
).iloc[0]

meilleure_demi_vie = int(meilleur_item["demi_vie"])
meilleur_beta = float(meilleur_item["beta"])

meilleur_gamma = 0.0
resultats_gamma = []

if embeddings is not None:
    for gamma in [0, 0.1, 0.25, 0.5, 1.0]:
        metrics = tester_item(
            train, validation, item_similarity_train,
            meilleure_demi_vie, meilleur_beta, gamma
        )

        resultats_gamma.append({"gamma": gamma, **metrics})

    meilleur_gamma = float(
        max(
            resultats_gamma,
            key=lambda row: row["MAP@10"]
        )["gamma"]
    )

# 2. Grille user-user : 72 reglages, avec et sans embeddings
user_configs = []

for half_life, n, power, own in product(
    [90, 180, 365, 730],
    [100, 300, 500],
    [1, 2, 3],
    [1, 3]
):
    modes = (
        [False, True]
        if embeddings is not None
        else [False]
    )

    for use_embeddings in modes:
        user_configs.append({
            "modele": (
                "user-user + embeddings"
                if use_embeddings
                else "user-user"
            ),
            "demi_vie_user": half_life,
            "n_voisins": n,
            "puissance": power,
            "poids_soi": own,
            "avec_embeddings": use_embeddings
        })

resultats_user_validation = tester_users(
    train,
    validation,
    user_configs,
    output_dir / "user_validation.npz"
).sort_values("MAP@10", ascending=False, kind="stable")

print("\n20 meilleurs reglages user-user sur la validation :")
print(
    resultats_user_validation.head(20)
    .round(5).to_string(index=False)
)

best_cf = resultats_user_validation.loc[
    ~resultats_user_validation["avec_embeddings"]
].iloc[0]

selected_users = [{
    key: best_cf[key]
    for key in user_configs[0]
}]
selected_users[0]["modele"] = "user-user regle sur validation"

if embeddings is not None:
    best_hybrid = resultats_user_validation.loc[
        resultats_user_validation["avec_embeddings"]
    ].iloc[0]

    selected_users.append({
        key: best_hybrid[key]
        for key in user_configs[0]
    })

    selected_users[-1]["modele"] = (
        "user-user + embeddings regle sur validation"
    )

selected_users.append({
    "modele": "V10 fixe",
    "demi_vie_user": 730,
    "n_voisins": 500,
    "puissance": 3,
    "poids_soi": 3,
    "avec_embeddings": False
})

if embeddings is not None:
    selected_users.append({
        **selected_users[-1],
        "modele": "V11 fixe",
        "avec_embeddings": True
    })

# 3. Test final : aucune selection de parametres sur ces scores
print("\nReglages user-user figes avant le test :")
print(pd.DataFrame(selected_users).to_string(index=False))

print("\nComparaison sur le TEST :")

populaires = (
    train_et_validation["i"].value_counts().head(10).index.tolist()
)
verite = test.groupby("u")["i"].agg(set).to_dict()

resultats_test = [{
    "modele": "popularite",
    **evaluer(
        {user: populaires for user in verite},
        verite
    )
}]

item_similarity_test = cosine_similarity(
    create_data_matrix(train_et_validation).T,
    dense_output=False
)

item_models = [
    ("v1 item-item (0/1)", None, 1.0, 0),
    ("v2 + poids", meilleure_demi_vie, 1.0, 0),
    ("v3 + TF-IDF", meilleure_demi_vie, meilleur_beta, 0)
]

if embeddings is not None:
    item_models.append((
        "v4 + embeddings",
        meilleure_demi_vie,
        meilleur_beta,
        meilleur_gamma
    ))

for name, half_life, beta, gamma in item_models:
    metrics = tester_item(
        train_et_validation, test, item_similarity_test,
        half_life, beta, gamma
    )

    resultats_test.append({
        "modele": name,
        **metrics
    })

user_test = tester_users(
    train_et_validation,
    test,
    selected_users,
    output_dir / "user_test.npz"
)

resultats_test = pd.concat(
    [pd.DataFrame(resultats_test), user_test],
    ignore_index=True
)[["modele", *metric_names]]

print(resultats_test.round(5).to_string(index=False))

save_csv(
    resultats_validation,
    Path("experiments_validation.csv")
)

save_csv(
    pd.DataFrame(
        resultats_gamma,
        columns=["gamma", *metric_names]
    ),
    Path("experiments_embeddings_validation.csv")
)

save_csv(
    resultats_user_validation,
    Path("experiments_user_validation.csv")
)

save_csv(
    resultats_test,
    Path("experiments.csv")
)

print(
    "\nResultats enregistres dans experiments.csv "
    "et les tableaux de validation."
)