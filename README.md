# The Lazy Librarian  recommander des livres


**But :** recommander 10 livres à chacun des 7 838 lecteurs d'une bibliothèque, à partir de leurs emprunts passés. Le score est la **MAP@10** sur Kaggle.

| | |
|---|---|
| Meilleur score Kaggle (public) | **0.17462**, avec la fusion user-user + item-item (`src/merge user item/fusion_user_item.py`) |

| Vidéo | _lien YouTube à ajouter_ |
| Équipe | Clément SANTACREU, Nathan Marchand |

---

## Sommaire

1. [Comment on a travaillé](#1-comment-on-a-travaillé)
2. [Les données](#2-les-données)
3. [Exploration (EDA)](#3-exploration-eda)
4. [Nettoyage](#4-nettoyage)
5. [Validation locale](#5-validation-locale)
6. [Item-item : de la v1 à la version finale](#6-item-item--de-la-v1-à-la-version-finale)
7. [User-user](#7-user-user)
8. [Hybride : item-item + user-user](#8-hybride--item-item--user-user)
9. [Enrichir les livres : Open Library et LLM](#9-enrichir-les-livres--open-library-et-llm)
10. [Autres pistes testées](#10-autres-pistes-testées)
11. [Ce qui n'a pas marché](#11-ce-qui-na-pas-marché)
12. [Résultats](#12-résultats)
13. [Coûts et temps de calcul](#13-coûts-et-temps-de-calcul)
14. [Limites](#14-limites)
15. [Application Streamlit](#15-application-streamlit)
16. [Lancer le projet](#16-lancer-le-projet)
17. [Organisation du dépôt](#17-organisation-du-dépôt)
18. [Utilisation de l'IA](#18-utilisation-de-lia)

---

## 1. Comment on a travaillé

On s'est partagé le travail en deux, une méthode chacun :
- **Nathan : le user-user.** Il est parti de la version du cours, puis il l'a améliorée version après version (v1 à v12) pour obtenir le meilleur score possible : nombre de voisins, IDF, récence, embeddings… (section 7).
- **Clément : l'item-item.** Il a fait le nettoyage, la validation locale, l'item-item de la v1 à la v4 (section 6) et l'enrichissement des livres (section 9).
- **Ensuite, on a fusionné les deux méthodes.** Chacun a fait sa propre fusion, avec le meilleur user-user de Nathan et le meilleur item-item de Clément : `hybride_v2.py` pour Clément, `fusion_user_item.py` pour Nathan. Les deux donnent presque le même score, et c'est la fusion de Nathan qui a le meilleur score Kaggle (section 8).


---

## 2. Les données

| Fichier | Contenu |
|---|---|
| `interactions.csv` | `u` (lecteur), `i` (livre), `t` (date de l'emprunt en secondes Unix). 87 047 lignes, du 2 janvier 2023 au 14 octobre 2024 |
| `items.csv` | `Title`, `Author`, `ISBN Valid`, `Publisher`, `Subjects`, `i`. 15 291 livres |
| `sample_submission.csv` | `user_id`, `recommendation` (10 ids séparés par des espaces). 7 838 lecteurs |

Les ids sont continus : de 0 à 7 837 pour les lecteurs, de 0 à 15 290 pour les livres. On les utilise donc directement comme numéros de ligne et de colonne de la matrice lecteur × livre.


---

## 3. Exploration (EDA)

Avant de coder un modèle, on a analysé les données étape par étape, dans `notebooks/01_eda.ipynb` :
- regarder les trois fichiers et le sens de chaque colonne ;
- compter les valeurs manquantes et les doublons ;
- vérifier que les ids des livres et des lecteurs correspondent entre les fichiers ;
- convertir les dates et regarder la période couverte ;
- mesurer l'activité des lecteurs et la popularité des livres ;
- étudier les emprunts répétés et le texte des livres (titres, auteurs, ISBN) ;
- vérifier le format de soumission (10 livres par lecteur, ids qui existent dans le catalogue).

Pour chaque étape, on a noté dans `docs/eda journal` ce qu'on a fait, ce qu'on a trouvé et ce qu'on a décidé. À ce stade, on n'a rien supprimé : on a seulement observé. Les décisions de nettoyage viennent ensuite (section 4). Voici les résultats principaux.

### Les lecteurs ont peu d'historique
- La médiane est de 6 emprunts par lecteur (moyenne 11, maximum 385).
- La médiane est de 4 livres **différents** par lecteur.
- 40 % des lecteurs ont 3 livres différents ou moins.

### La plupart des livres sont peu empruntés
- La médiane est de 3 lecteurs par livre.
- 15 % des livres n'ont qu'un seul lecteur, et 182 livres n'ont jamais été empruntés.
- Les 1 000 livres les plus empruntés (6.5 % du catalogue) font 27 % des emprunts. La popularité seule ne suffit donc pas.

### La matrice est presque vide
- Il y a 64 003 paires lecteur–livre observées, sur 120 millions possibles, soit 0.053 %.
- On utilise donc des matrices creuses (`csr_matrix`). Une matrice pleine prendrait environ 1 Go.

### Les métadonnées sont incomplètes
| Colonne | Valeurs manquantes |
|---|---|
| Author | 2 653 (17.4 %) |
| Subjects | 2 223 (14.5 %) |
| ISBN Valid | 723 (4.7 %) |
| Publisher | 25 (0.2 %) |

Il manque aussi des choses de présentation :
- 97 % des titres finissent par ` /` ;
- 25 % des auteurs contiennent des dates (« Dupont, Jean, 1950- ») ;
- les sujets sont séparés par `;` ou `--`.

### Beaucoup d'emprunts sont répétés
- 10 376 paires lecteur–livre apparaissent plusieurs fois.
- Parmi les écarts entre deux emprunts du même livre par le même lecteur :
  - 23 % font 5 secondes ou moins : c'est le même livre scanné deux fois ;
  - la médiane est de 38 jours : ce sont de vrais ré-emprunts.
- En regardant plus loin, l'écart le plus fréquent entre deux ré-emprunts est de **112 jours** (16 semaines, sans doute la durée d'un prêt). Un lecteur prolonge environ 4 fois au maximum.

### L'activité baisse en 2024
Le nombre d'emprunts par mois baisse à partir de février 2024. Il y a aussi des vagues selon la saison (juillet, fin août, décembre, janvier–février). Il faut en tenir compte pour la validation (section 5).

---

## 4. Nettoyage

Script : `src/cleaning.py` (de `data/raw/` vers `data/cleaned/`). Les choix ont été faits dans `notebooks/cleam_interactions.ipynb` et `notebooks/clean_items.ipynb`.

### Interactions
| Décision | Pourquoi |
|---|---|
| Supprimer les **doubles scans** : même lecteur, même livre, moins d'1 jour d'écart. On passe de 87 047 à **78 478** lignes | Ce sont des doublons techniques. Vérifié sur Kaggle : sans ce nettoyage, 0.16881 ; avec, 0.16915. Après reflexion nous nous sommes rendues comptes que ce n'etais pas la bonne jsutification (le score kaggle) mais que il fallait supprimer ces doubles scans car ca faussés les datas  |
| **Garder** les ré-emprunts (1 jour d'écart ou plus) | Environ 30 % des emprunts futurs sont des livres déjà empruntés. (section 10.1) |
| Convertir `t` en entier | Les dates étaient en float |

### Livres
- **Titre :** on enlève le ` /` final et la ponctuation en fin de titre.
- **Auteur :** on enlève les dates, les caractères invisibles et la ponctuation autour du nom.
  - Il y avait un piège : `strip(",(.-)")` sans espace ne marchait pas, on l'a corrigé en `strip(" ,(.-)")`.
- **Sujets :** on découpe sur `;` et `--`, on passe en minuscules, on enlève les doublons. Le résultat est écrit `"a | b | c"`.
- **ISBN :** on les écrit `"x | y"`, en texte pour garder les zéros du début.
- **Nouvelle colonne `text`** = titre + auteur + sujets. C'est le texte utilisé par le TF-IDF et les embeddings.

### Volontairement non nettoyé
- **933 livres en double** (même titre et même auteur, mais des `i` différents) : ce sont des exemplaires différents.
- **182 livres jamais empruntés :** on les garde, le TF-IDF peut quand même les recommander.
- **Lecteurs avec un seul emprunt :** on les garde. Leur liste est complétée par les livres les plus populaires.

À la relecture des CSV, les cases vides redeviennent des `NaN`. On fait donc toujours `items["text"] = items["text"].fillna("")`.

---

## 5. Validation locale

Script : `src/evaluation.py`. Nathan a aussi un script d'évaluation pour le user-user : `src/user-user/evaluation.py`.

### La méthode
- **Découpage dans le temps, avec la même date de coupure pour tout le monde :**

  | Partie | Part des emprunts | Période | Lignes |
  |---|---|---|---|
  | Train | 70 % les plus anciens | 02/01/2023 → 11/01/2024 | 54 934 |
  | Validation | 10 % suivants | 11/01/2024 → 25/02/2024 (45 jours) | 7 848 |
  | Test | 20 % les plus récents | 25/02/2024 → 14/10/2024 (231 jours) | 15 696 |

- On choisit les réglages sur la **validation**, en apprenant sur le train.
- On compare les modèles sur le **test**, en apprenant sur train + validation.
- On calcule les 5 métriques du cours : MAP@10, Precision@10, Recall@10, HitRate@10, MRR@10.


### Pourquoi une date commune et pas un découpage par lecteur
- **Notre première version** découpait l'historique de chaque lecteur, comme dans le lab.
  - Elle choisissait une demi-vie de 365 jours (0.17116).
  - En regardant les dates, 29 % de ce « test » tombait en 2023. Or Kaggle prédit le futur de **tout le monde**, après octobre 2024.
- **Avec une date de coupure commune :**
  - la validation (environ 0.18) ressemble à Kaggle (environ 0.17) ;
  - les gains se retrouvent sur Kaggle : de l'item-item v1 à la v2, +0.0100 en validation et +0.0097 sur Kaggle.


### Ce que la validation ne voit pas
La validation ne dure que 45 jours, mais le test en dure 231. Une fois (piste A, section 10.2), un gain en validation n'a pas tenu sur le test ni sur Kaggle. Depuis, on vérifie aussi le test avant de croire un gain.

---

## 6. Item-item : de la v1 à la version finale

Idée : si tu as emprunté le livre A, et que les lecteurs de A empruntent aussi B, on te propose B.

Les scripts sont dans `src/item-item/` (v1, v2) et `src/Embeddings/` (v3, v4, version finale).

### v1 : filtrage collaboratif simple (comme la Task 3 du lab)
- Matrice lecteur × livre en 0/1.
- Similarité entre livres : `cosine_similarity(data_matrix.T)`.
- Score d'un livre pour un lecteur : `user_matrix[user].dot(similarity)`. On garde les 10 meilleurs, et on complète avec les livres populaires si besoin.
- **Différence avec le lab :** on ne divise **pas** par la somme des similarités. On l'a testé : 0.135 avec la division, 0.149 sans. La division donne trop de poids aux livres qui n'ont qu'un voisin.
- **Kaggle : 0.15948.**

### v2 : on pondère le profil du lecteur
- `poids = nb_emprunts × 0.5 ** (age_jours / demi_vie)`
  - Un livre emprunté souvent compte plus.
  - Un vieil emprunt compte moins : son poids est divisé par 2 tous les `demi_vie` jours.
- La similarité entre livres reste calculée en 0/1. La pondérer aussi faisait moins bien.
- **Kaggle : 0.16915** (demi-vie de 180 jours).

### v3 : on ajoute le texte avec TF-IDF
- `TfidfVectorizer(stop_words=mots_vides, min_df=2)` sur la colonne `text`, puis la similarité cosinus. Le notebook est `notebooks/tfidf.ipynb`.
  - `mots_vides` est une liste qu'on a écrite nous-mêmes en français, anglais et allemand. sklearn n'a que l'anglais.
  - `min_df=2` enlève les mots présents dans un seul livre : on passe de 33 488 à 14 727 mots.
- Mélange : `similarite = beta × emprunts + (1 − beta) × texte`.
- Le texte aide surtout pour les livres peu empruntés : deux livres avec le même sujet (« roman policier », « Suisse ») se ressemblent même si personne ne les a lus ensemble.
- **Kaggle : 0.17374** (demi-vie 90, beta 0.5) et **0.17318** (demi-vie 180, beta 0.7, réglages choisis par la validation).

Grille sur la validation (MAP@10), extrait de `experiments/experiments_item_validation.csv` :

| demi_vie \ beta | 1.0 (emprunts seuls) | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| 180 | 0.1773 | 0.1784 | 0.1796 | 0.1793 | 0.1794 |
| 210 | 0.1774 | 0.1790 | 0.1796 | 0.1791 | 0.1797 |
| 240 | 0.1775 | 0.1791 | **0.1798** | 0.1795 | 0.1794 |
| 270 | 0.1765 | 0.1785 | 0.1795 | 0.1796 | 0.1795 |

On a gardé **demi-vie 240, beta 0.7**. Toutes ces valeurs sont très proches : le modèle n'est pas sensible à ces réglages autour de 180–270 jours.

### v4 : on ajoute les embeddings (Sentence-Transformers)
- Script : `src/Embeddings/embeddings.py`. Modèle `paraphrase-multilingual-MiniLM-L12-v2`, multilingue car les livres sont en français, en allemand et en anglais. On obtient 384 nombres par livre, sauvés dans `data/embeddings.npy`.
- Mélange : `similarite = v3 + gamma × embeddings`. On a testé aussi de garder seulement les k plus proches voisins.

| k voisins \ gamma | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| tous | 0.1798 | 0.1797 | 0.1795 | 0.1789 | 0.1763 |
| 20 | **0.1802** | 0.1794 | 0.1791 | 0.1778 | 0.1728 |
| 100 | 0.1794 | 0.1788 | 0.1773 | 0.1760 | 0.1687 |

(sans embeddings : 0.1798)

- **Gain : +0.0004 seulement.** Seuls, les embeddings font beaucoup moins bien que le TF-IDF (environ 0.08 contre 0.11 sur le test). Pourquoi :
  - les sujets sont un vocabulaire contrôlé (« roman policier », « Suisse -- histoire ») que le TF-IDF retrouve mot pour mot ;
  - les textes sont très courts (titre + auteur + sujets) ;
  - avec les embeddings, tous les livres se ressemblent un peu (similarité moyenne de 0.31).
- Pour l'item-item, on garde donc la **v3**. Les embeddings servent mieux dans le user-user (section 7).

---

## 7. User-user

Partie de Nathan. Les scripts sont dans `src/user-user/` et la v12 avec embeddings dans `src/Embeddings/user_knn_v12_embeddings.py`.

L'idée est de trouver les lecteurs qui ont emprunté les mêmes livres que toi. On regarde ensuite ce qu'ils ont emprunté, en donnant plus de poids aux lecteurs qui te ressemblent le plus. On mesure cette ressemblance avec la similarité cosinus, comme dans le cours.

### De la v1 à la v12

| Version | Ce qui change | Kaggle (MAP@10) |
|---|---|---:|
| v1 | Matrice lecteur × livre avec des 0 et des 1. On fait une somme pondérée des emprunts des voisins. | 0.11075 |
| v2 | On garde seulement les lecteurs les plus proches. On teste plusieurs nombres de voisins. | 0.11142 |
| v3 – v4 | On teste séparément la récence et le nombre d'emprunts. À ce stade, ces deux essais donnent un score plus bas. | 0.10152 / 0.10338 |
| v5 | On ajoute l'**IDF**. Deux lecteurs qui partagent un livre rare se ressemblent davantage que s'ils partagent un best-seller. | 0.11586 |
| v6 | On inclut aussi les emprunts du lecteur lui-même, car il peut reprendre un livre. On teste une puissance sur les similarités pour donner plus de poids aux voisins les plus proches. | 0.14753 |
| v7 | On reteste la **fréquence**, avec l'historique propre inclus. Un livre emprunté plusieurs fois compte davantage. | 0.16189 |
| v8 – v9 | On combine fréquence et récence. Le poids d'un livre diminue quand son dernier emprunt est ancien. On ajuste ensuite l'IDF et la puissance des similarités. | 0.16756 → 0.16822 |
| v10 | On teste 648 combinaisons de réglages sur les deux découpages par lecteur. Les gains deviennent petits, donc on garde cette version comme référence avant d'ajouter les embeddings. | 0.16837 |
| v11 | On ajoute les **embeddings** de Clément. Le score final combine 90 % de user-user et 10 % de contenu, après normalisation. | 0.17184 |
| **v12** | On reprend le mélange de la v11 et on règle le user-user avec une date de coupure commune (section 5). | **0.17229** |

L'IDF de la v5 est calculé sur les **emprunts**. Dans le calcul, chaque lecteur joue le rôle d'un document et chaque livre celui d'un mot. Les embeddings de la v11 utilisent le **texte** des notices. On combine les vecteurs des livres déjà empruntés pour représenter les goûts du lecteur, puis on cherche des livres proches de ce profil.

### Le réglage de la v12

On a testé 72 jeux de paramètres, chacun avec et sans embeddings, soit **144 essais** sur la validation commune (`experiments/experiments_user_validation.csv`). On a retenu 100 voisins, une puissance de 3, un poids propre de 1 et une demi-vie de 180 jours. Le score de contenu garde un poids de 0.10.

| Modèle | Validation MAP@10 | Test MAP@10 |
|---|---:|---:|
| user-user sans embeddings (meilleur réglage) | 0.1778 | – |
| **user-user v12 + embeddings** | **0.1803** | 0.1114 |

Sur la validation, le meilleur user-user avec embeddings gagne environ **0.0025** sur le meilleur sans embeddings. On garde la v12 pour la fusion avec l'item-item.

---

## 8. Hybride : item-item + user-user

Scripts dans `src/merge user item/` : `hybride.py` et `hybride_v2.py` (Clément), et la version finale `fusion_user_item.py` (Nathan).

```
score = alpha × normaliser(score item-item) + (1 − alpha) × normaliser(score user-user)
```
`normaliser` divise chaque score par son maximum, pour que les deux soient entre 0 et 1.

Les deux méthodes ne se trompent pas sur les mêmes lecteurs. Le mélange gagne donc un peu sur les deux.

### Choix de alpha sur la validation (`experiments/experiments_hybride.csv`)
| alpha (poids de l'item-item) | 0 | 0.1 | 0.2 | **0.3** | 0.5 | 0.7 | 1 |
|---|---|---|---|---|---|---|---|
| hybride v1 (user-user v10) | 0.1771 | **0.1821** | 0.1821 | 0.1814 | 0.1810 | 0.1812 | 0.1798 |
| hybride v2 (user-user v12) | 0.1803 | 0.1814 | 0.1819 | **0.1820** | 0.1818 | 0.1819 | 0.1798 |

### Les versions
| Version | Contenu | Validation | Test | Kaggle |
|---|---|---|---|---|
| hybride v1 | item v3 + user-user v10, alpha 0.1 à 0.2 | 0.1821 | 0.1109 | 0.17323 |
| hybride v2 | item v3 + user-user v12 (embeddings), alpha 0.3 | 0.1820 | 0.1129 | 0.17448 |
| **fusion finale** | 70 % user-user v12 + 30 % item-item v3, avec une demi-vie de 180 jours pour l'item-item. Poids choisi sur la validation parmi 21 valeurs | **0.1821** | – | **0.17462** |

La fusion finale et l'hybride v2 sont presque le même modèle. L'écart sur Kaggle (+0.00014) est du même ordre que le bruit du classement public.

---

## 9. Enrichir les livres : Open Library et LLM

Nous avons ensuite compléter les métadonnées avec des API publiques et des LLM (seulement pour préparer les données). On l'a fait pour les livres qui n'ont pas de sujets.

**Le problème :** 14.5 % des livres n'ont pas de sujets, surtout des romans. Pour eux, le TF-IDF n'a que le titre et l'auteur, et il les classe presque au hasard. Le rang médian d'un livre réellement emprunté est de 8 189 pour ces livres, contre 1 256 pour les autres.

### 9.1 Open Library (API publique gratuite)
Script : `src/enrichissement_data/enrichir_open_library.py`.
1. Pour chaque ISBN, on récupère la fiche « édition », en demandant 50 ISBN par requête.
2. Pour chaque édition, on récupère la fiche « œuvre ». C'est là que sont les sujets et les résumés.
3. On écrit `data/enrichi/items_enrichis.csv` (colonnes `ol_sujets` et `ol_description`).

Le script attend 1 seconde entre deux requêtes. Il sauvegarde au fur et à mesure et reprend là où il s'est arrêté. Il n'envoie que des ISBN, avec un User-Agent générique.

| Résultat | |
|---|---|
| ISBN cherchés | 35 918 |
| ISBN trouvés | 15 369 |
| Œuvres récupérées | 7 066 |
| Livres qui gagnent des sujets ou un résumé | 4 457 / 15 291 |
| … dont des livres qui n'avaient pas de sujets | 590 / 2 223 |
| Livres toujours sans aucune info | 1 633 |

### 9.2 LLM local (Ollama, gemma4:12b)
Script : `src/enrichissement_data/enrichir_llm.py`. Il traite les 1 633 livres restés sans info.
- On envoie seulement le titre, l'auteur et l'éditeur.
- Le LLM répond en JSON :
  - un **genre** choisi dans une liste fixe de 33 genres, tirés des sujets du catalogue pour parler le même vocabulaire que le TF-IDF ;
  - 3 à 5 **thèmes** courts.
- Réglages : `temperature 0` et `seed 42`, pour avoir le même résultat à chaque fois.
- Le modèle tourne **sur notre ordinateur**. 
- Résultat dans `data/enrichi/items_llm.csv`.

### 9.3 Résultat : pas de gain sur le score
On ajoute le texte enrichi à la colonne `text` du TF-IDF, et on relance l'hybride v2 (`experiments/experiments_texte.csv`) :

| Texte du TF-IDF | Validation | Test |
|---|---|---|
| texte de base | 0.18200 | 0.1129 |
| + sujets Open Library | 0.18205 | 0.1133 |
| + sujets et résumés Open Library | 0.18187 | 0.1132 |
| + sujets Open Library + LLM | 0.18203 | 0.1130 |

**Pourquoi ça ne change rien :** environ 90 % du score vient des livres déjà empruntés (section 10.1), pas du texte. Et les livres enrichis sont surtout des romans connus, que le filtrage collaboratif retrouve déjà grâce aux emprunts. On a donc gardé le texte de base pour Kaggle. L'enrichissement reste utile pour expliquer les recommandations dans l'application.

---

## 10. Autres pistes testées

### 10.1 Les livres déjà empruntés : d'où vient le score
Analyse faite sur la validation :
- 31 % des emprunts de la validation sont des livres que le lecteur avait **déjà** empruntés.
- Si on interdit de recommander un livre déjà lu, la MAP passe de 0.182 à **0.017**. Environ 90 % du score vient donc des relectures.
- 67.5 % des lecteurs n'empruntent que des livres nouveaux. Pour eux, l'AP est d'environ 0.005 : prédire un livre jamais lu parmi 15 000 est très dur.
- Un « oracle » qui mettrait parfaitement en tête les bons livres déjà lus ferait 0.2457 en validation. C'est le plafond de cette approche.

On a testé un poids sur les livres déjà lus (`src/merge user item/hybride_v3.py`, `poids_relecture`). Le baisser fait toujours moins bien, et le monter ne change rien. On garde donc 1.

### 10.2 Piste A : un taux de ré-emprunt appris
Idée : un livre emprunté il y a 112 jours a plus de chances d'être ré-emprunté qu'un livre emprunté il y a 2 ans.
- On apprend une table de taux selon l'âge du dernier emprunt (30, 60, 90, 130, 180, 365, 730 jours) et le nombre d'emprunts (1 à 4).
- Pour cela, on coupe les 45 derniers jours du train, et on compte qui a ré-emprunté quoi.
- Le taux est ajouté comme un bonus : `score + poids_taux × taux`. On avait d'abord essayé de le multiplier, mais ça cassait le classement (0.07).

| | Validation | Test | Kaggle |
|---|---|---|---|
| hybride v2 | 0.1820 | 0.1129 | 0.17448 |
| hybride v4 (+ table de taux) | **0.1876** | 0.1107 | 0.174 |

En validation, le meilleur réglage est poids_taux 2 et alpha 0.3 (celui soumis sur Kaggle). Le test a été calculé avec le réglage choisi par `evaluation.py` (poids_taux 5, alpha 0.2).

Le gain en validation ne tient ni sur le test ni sur Kaggle, même en apprenant la table sur une fenêtre de 231 jours. Le classement public est sans doute calculé sur une longue période, comme notre test. On n'a pas gardé cette version (`src/merge user item/hybride_v4.py`, `experiments/experiments_hybride_v4.csv`).

### 10.3 Règles d'association (vues en cours)
Script : `src/evaluation_association.py`. On remplace la similarité cosinus entre livres par :
- la **confiance** : `nb(X et Y) / nb(X)` ;
- un **lift doux** : `confiance / racine(nb(Y))`. Le vrai lift favorise trop les livres rares ;
- les **paniers du jour** : les livres empruntés par un même lecteur le même jour.

| Similarité entre livres | Item seul (val.) | Hybride (val.) | Item seul (test) | Hybride (test) |
|---|---|---|---|---|
| **cosinus (gardé)** | 0.1798 | 0.1820 | 0.1081 | 0.1129 |
| confiance | 0.1627 | 0.1766 | 0.1030 | 0.1109 |
| lift doux | 0.1788 | 0.1818 | 0.1063 | 0.1117 |
| paniers du jour | 0.1751 | 0.1804 | 0.1085 | 0.1125 |
| cosinus + paniers du jour | 0.1794 | 0.1823 | 0.1101 | 0.1129 |

Aucun gain : la confiance pousse les livres très populaires, et le cosinus fait déjà le travail du lift.

### 10.4 Validation longue (5 mois)
On a refait les réglages avec une validation de 5 mois au lieu de 45 jours, pour qu'elle ressemble plus au test. L'item-item seul préfère alors une demi-vie de 120 jours et un beta de 0.5, mais l'hybride ne change pas. On a gardé les réglages de départ.

### 10.5 Clustering
Non testé pour le score : un groupe de lecteurs est plus grossier que leurs 100 plus proches voisins. Il peut servir à décrire des profils de lecteurs dans l'application.

### 10.6 Des modèles d'embeddings plus gros
Scripts : `src/Embeddings/embeddings_grand.py` (calcul) et `src/evaluation_embeddings.py` (comparaison).

On a remplacé MiniLM par deux modèles multilingues plus gros. Le reste de l'hybride v2 ne change pas, on teste seulement le poids des embeddings dans le user-user. Version « enrichie » : on ajoute au texte les sujets et résumés Open Library et les thèmes du LLM. Les embeddings comprennent mieux les phrases que le TF-IDF, donc c'est là que les résumés avaient une chance de servir.

| Embeddings | Nombres par livre | Taille du modèle | Hybride (val.) | Hybride (test) |
|---|---|---|---|---|
| **MiniLM (gardé)** | 384 | ≈ 0.5 Go | **0.1820** | **0.1129** |
| mpnet | 768 | ≈ 1 Go | 0.1822 | 0.1127 |
| bge-m3 | 1024 | ≈ 2.3 Go | 0.1823 | 0.1128 |
| bge-m3, texte enrichi | 1024 | ≈ 2.3 Go | 0.1821 | 0.1126 |

(Tous avec un poids de 0.1. Avec des poids de 0.2 ou 0.3, les résultats sont du même ordre.)

**Aucun gain** : les écarts sont de ±0.0003, c'est du bruit. Les gros modèles gagnent un tout petit peu en validation et perdent un tout petit peu en test. Dans le user-user seul, ils font même un peu moins bien en validation : 0.1790 à 0.1799, contre 0.1803 avec MiniLM. Tous les chiffres sont dans `experiments/experiments_embeddings_modeles.csv`.

Les embeddings ne pèsent que 10 % du score user-user, et 90 % du score vient des livres déjà lus. Mieux comprendre le texte des livres ne change donc presque pas le top 10. On garde le plus petit modèle : il fait aussi bien, et il est plus rapide et plus sobre (section 13).

---

## 11. Ce qui n'a pas marché

| Essai | Résultat |
|---|---|
| Diviser par la somme des similarités (formule du lab) | 0.135 contre 0.149 |
| Pondérer la similarité entre livres (au lieu du 0/1) | moins bien |
| Demi-vie très courte (7 ou 14 jours) | pire que sans poids |
| Garder seulement les k plus proches voisins des livres (k = 20 à 200) | aucun effet |
| Réglages du TF-IDF (min_df 3 ou 5, max_df, sublinear_tf, bigrammes, ajout de l'éditeur) | ±0.0005, rien de net |
| Titre seul ou sujets seuls dans le TF-IDF | moins bien que le texte complet |
| Embeddings seuls (item-item) | environ 0.08 contre 0.11 |
| Garder les doubles scans | 0.16881 contre 0.16915 sur Kaggle |
| Découpage par lecteur pour la validation | mauvais réglages, 0.17116 sur Kaggle |
| Enrichissement Open Library et LLM | pas de gain (section 9.3) |
| Table de taux de ré-emprunt (piste A) | gain en validation seulement (section 10.2) |
| Règles d'association | pas de gain (section 10.3) |
| Modèles d'embeddings plus gros (mpnet, bge-m3), avec ou sans texte enrichi | pas de gain (section 10.6) |

---

## 12. Résultats

### Sur le test local (231 jours, appris sur train + validation)
Fichier : `experiments/experiments_item.csv`.

| Modèle | MAP@10 | Precision@10 | Recall@10 | HitRate@10 | MRR@10 |
|---|---|---|---|---|---|
| Popularité | 0.0114 | 0.0043 | 0.0223 | 0.0412 | 0.0166 |
| item-item v1 (0/1) | 0.0993 | 0.0466 | 0.1496 | 0.2571 | 0.1580 |
| item-item v2 + poids | 0.1048 | 0.0479 | 0.1511 | 0.2599 | 0.1672 |
| item-item v3 + TF-IDF | 0.1081 | 0.0493 | 0.1571 | 0.2664 | 0.1714 |
| item-item v4 + embeddings | 0.1084 | 0.0498 | 0.1583 | 0.2679 | 0.1718 |
| user-user v10 | 0.1080 | 0.0499 | 0.1583 | 0.2697 | 0.1726 |
| user-user v12 + embeddings | 0.1114 | 0.0512 | 0.1632 | 0.2775 | 0.1776 |
| hybride v1 | 0.1109 | 0.0509 | 0.1619 | 0.2752 | 0.1763 |
| **hybride v2** | **0.1129** | 0.0515 | 0.1636 | 0.2793 | 0.1790 |

Le test est plus bas que la validation parce qu'il couvre 231 jours au lieu de 45 : prédire loin dans le futur est plus dur. Chaque étape améliore les 5 métriques.


---

## 13. Coûts et temps de calcul

Tout a tourné sur un MacBook (puce M5, 24 Go). Aucun GPU loué, aucune API payante.

| Étape | Quand | Temps | Coût |
|---|---|---|---|
| Nettoyage (`cleaning.py`) | une fois | quelques secondes | 0 $ |
| Embeddings (`embeddings.py`) | une fois | environ 5 min | 0 $ |
| Embeddings plus gros (`embeddings_grand.py`) | une fois par modèle | environ 3 min par modèle sur la puce du Mac, plus le téléchargement (≈ 1 Go pour mpnet, ≈ 2.3 Go pour bge-m3) | 0 $ |
| Open Library | une fois | environ 7 800 requêtes (≈ 720 paquets de 50 ISBN + 7 066 œuvres), 1 s d'attente entre chaque, quelques heures | 0 $ |
| LLM local (gemma4:12b) | une fois | 1 633 livres, 54 min, 482 368 tokens lus et 75 334 tokens écrits | 0 $ (électricité seulement) |
| Évaluation complète (`evaluation.py`) | à chaque essai | quelques minutes ; un passage validation + test de l'hybride ≈ 27 s | 0 $ |
| Faire les recommandations pour Kaggle | à chaque soumission | de quelques secondes à quelques minutes | 0 $ |

**Choix pour la sobriété :**
- On utilise des matrices creuses.
- On garde le petit modèle d'embeddings (MiniLM, 384 dimensions) : il tourne sur le processeur, et des modèles 2 à 4 fois plus gros ne font pas mieux (section 10.6).
- On calcule une seule fois tout ce qui coûte cher (embeddings, API, LLM), et on le sauve dans un fichier.
- Pour recommander, il ne faut ni Internet ni LLM.
- Avec un LLM payant par API, les 482 000 tokens auraient coûté quelques centimes à quelques dollars selon le modèle. Mais le gain sur le score était nul, donc le local gratuit suffisait.

---

## 14. Limites

- **On recommande surtout des livres déjà lus.** Environ la moitié de nos recommandations sont des livres déjà empruntés par le lecteur. C'est ce que récompense la MAP (section 10.1), donc on ne peut pas les retirer de la soumission Kaggle sans perdre presque tout le score. Mais pour un vrai lecteur, c'est peu utile. Dans l'application, on sépare donc les livres « Borrow again » et « New for you », avec un filtre (section 15).
- **Biais de popularité :** les livres très empruntés ressortent plus souvent, et on complète avec les plus populaires quand il manque des livres.
- **Démarrage à froid :**
  - 9.6 % des livres empruntés dans le test n'avaient jamais été empruntés avant. Le filtrage collaboratif ne peut pas les trouver, seul le texte peut aider.
  - Les lecteurs avec 1 ou 2 emprunts reçoivent surtout des livres populaires.
- **Petits écarts :** au-dessus de 0.17, les différences entre nos versions sont de l'ordre de 0.001. C'est proche du bruit du classement public.
- **Plafond :** même un classement parfait des livres déjà lus ne donnerait que 0.2457 en validation.

---

## 15. Application Streamlit

Nathan a fait une librairie en pixel art dans `app/app.py`. Clément a ajouté les étiquettes, les explications et le filtre. L'interface est en anglais.

On entre un numéro de lecteur dans **Reader ID** (par exemple `112`), ou on choisit un lecteur de démo, puis on clique sur **Find my books**. Le libraire se retourne, recule vers les rayons et s'arrête un instant pour chercher les livres. Quand il revient au comptoir, on voit les 10 recommandations.

**Ce que montre le panneau :**
- **Les lecteurs de démo :** un lecteur typique, un lecteur qui relit beaucoup, un gros lecteur et un nouveau lecteur avec un seul livre.
- **Le modèle utilisé :** c'est toujours notre modèle final, la fusion user-user + item-item + embeddings. Le panneau l'indique, avec son score Kaggle.
- **Les 10 livres**, avec le titre, l'auteur et la couverture si elle est disponible. Les nouveaux livres viennent en premier, puis les livres à reprendre.
- **Une étiquette pour chaque livre :**
  - **↺ Borrow again** : le lecteur a déjà emprunté ce livre. On affiche combien de fois et quand.
  - **✦ New for you** : le lecteur ne l'a jamais emprunté.
- **Une explication pour chaque nouveau livre :**
  - « Same author as X, which you borrowed » ;
  - « Same subject as X: roman policier ». On prend le sujet commun le plus rare, donc le plus précis ;
  - « 12 readers who borrowed X also borrowed this one ». C'est l'idée du filtrage collaboratif ;
  - sinon : livre très populaire, ou lecteurs aux goûts proches.
- **Un filtre** All / Borrow again / New for you. C'est notre réponse à la limite « on recommande surtout des livres déjà lus » (section 14) : le lecteur peut ne garder que les découvertes.
- **Les 5 derniers livres** empruntés par le lecteur.

**Comment ça marche :**
- Streamlit lit les listes déjà calculées dans `submission/fusion_user_item.csv`.
- Il retrouve les titres, les auteurs et les sujets dans `data/cleaned/items.csv`, et l'historique des lecteurs dans `data/cleaned/interactions.csv`. C'est ce qui permet de calculer les étiquettes et les explications.
- Les images du décor sont dans `app/assets/`.
- L'application tourne en local et hors ligne. Seules les couvertures viennent d'Internet (Open Library), et on peut les désactiver avec une case à cocher. Sans Internet, une case de couleur remplace la couverture.

Pour lancer l'application, voir la section 16.

_Captures d'écran à ajouter._

---

## 16. Lancer le projet

```bash
git clone https://github.com/0xcsanta/Project-DATA-ML-OUCHY.git
cd Project-DATA-ML-OUCHY
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mettre `interactions.csv`, `items.csv` et `sample_submission.csv` (téléchargés sur Kaggle) dans `data/raw/`. Ensuite, toujours depuis la racine du projet :

```bash
python src/cleaning.py                                   # data/cleaned/  (quelques secondes)
python src/Embeddings/embeddings.py                      # data/embeddings.npy  (~5 min)

# facultatif : enrichissement (Internet + Ollama, une seule fois)
python src/enrichissement_data/enrichir_open_library.py  # quelques heures
ollama pull gemma4:12b
python src/enrichissement_data/enrichir_llm.py           # ~1 h

# évaluation locale
python src/evaluation.py                                 # tableaux de résultats
python src/evaluation_association.py                     # règles d'association (~3 min)
python src/Embeddings/embeddings_grand.py                # facultatif : embeddings plus gros (~3 min par modèle)
python src/evaluation_embeddings.py                      # comparaison des embeddings (~10 min)

# soumission finale
python "src/merge user item/fusion_user_item.py"         # submission/fusion_user_item.csv
python "src/merge user item/hybride_v2.py"               # submission/hybride_v2.csv

# application
python -m pip install streamlit
python -m streamlit run app/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Ouvrir [127.0.0.1:8501](http://127.0.0.1:8501) dans le navigateur. Pour tester uniquement le site, il suffit d'avoir le catalogue nettoyé, le CSV de la fusion et les images de `app/assets/`.

---

## 17. Organisation du dépôt

```
data/                         (pas sur GitHub)
  raw/                        fichiers Kaggle
  cleaned/                    sortie de cleaning.py
  enrichi/                    sortie d'Open Library et du LLM
  embeddings.npy
docs/eda journal              journal détaillé de l'exploration
notebooks/                    01_eda, cleam_interactions, clean_items, tfidf
experiments/                  tous les tableaux de résultats (CSV)
src/
  cleaning.py                 nettoyage
  evaluation.py               validation locale (item-item, hybrides, texte, piste A)
  evaluation_association.py   règles d'association
  evaluation_embeddings.py    comparaison des modèles d'embeddings
  item-item/                  item-item v1, v2 et variantes de demi-vie
  Embeddings/                 v3 TF-IDF, v4 embeddings, embeddings.py, embeddings_grand.py, user-user v12
  user-user/                  user-user v1 à v11 et leurs évaluations (Nathan)
  merge user item/            fusions item-item + user-user :
                                fusion_user_item.py (finale, Nathan), hybride.py, hybride_v2.py (Clément),
                                hybride_v3.py, hybride_v4.py (essais : poids des relectures, piste A)
  enrichissement_data/        Open Library et LLM
app/                          application Streamlit
submission/                   CSV envoyés sur Kaggle (pas sur GitHub)
```

---

## 18. Utilisation de l'IA

Comme demandé, on indique où on a utilisé l'IA :
- **Préparation des données :** un LLM local (gemma4:12b avec Ollama) a donné un genre et des thèmes aux 1 633 livres sans aucune information (section 9.2). Il n'est **pas** utilisé pour recommander.
- **Aide au code :** on a utilisé un assistant IA (Claude et codex) tout au long du projet, comme un camarade à qui on pose des questions. On s'en servait surtout :
  - quand on avait une erreur qu'on ne comprenait pas ;
  - quand on bloquait sur un problème de code ;
  - quand on ne savait pas quelle librairie ou quelle fonction utiliser ;
  - pour proposer des idées d'expériences et nous aider à lire les résultats.

  On a toujours gardé la main. 
- **Rapport :** l'assistant nous a aussi aidés à mettre en forme ce README, à partir de nos notes et de nos résultats.
