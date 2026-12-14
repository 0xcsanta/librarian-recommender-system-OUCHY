# The Lazy Librarian: a book recommender


**Goal:** recommend 10 books to each of the 7,838 readers of a library, based on their past loans. The score is the **MAP@10** on Kaggle.

| | |
|---|---|
| Best Kaggle score (public) | **0.17462**, with the user-user + item-item fusion (`src/merge user item/fusion_user_item.py`) |

| Video | (<https://docs.google.com/videos/d/1nY3f4xrlogh1eWGxFnmXj5vNO5FzuM8-YP09yOffNCU/play?usp=sharing)|>)|
| Team | Clément SANTACREU, Nathan Marchand |

---

## Contents

1. [How we worked](#1-how-we-worked)
2. [The data](#2-the-data)
3. [Exploration (EDA)](#3-exploration-eda)
4. [Cleaning](#4-cleaning)
5. [Local validation](#5-local-validation)
6. [Item-item: from v1 to the final version](#6-item-item-from-v1-to-the-final-version)
7. [User-user](#7-user-user)
8. [Hybrid: item-item + user-user](#8-hybrid-item-item--user-user)
9. [Enriching the books: Open Library and LLM](#9-enriching-the-books-open-library-and-llm)
10. [Other ideas we tested](#10-other-ideas-we-tested)
11. [What did not work](#11-what-did-not-work)
12. [Results](#12-results)
13. [Costs and compute time](#13-costs-and-compute-time)
14. [Limits](#14-limits)
15. [Streamlit application](#15-streamlit-application)
16. [Running the project](#16-running-the-project)
17. [Repository layout](#17-repository-layout)
18. [Use of AI](#18-use-of-ai)

---

## 1. How we worked

We split the work in two, one method each:
- **Nathan: user-user.** He started from the version in the course, then improved it version after version (v1 to v12) to get the best possible score: number of neighbours, IDF, recency, embeddings… (section 7).
- **Clément: item-item.** He did the cleaning, the local validation, item-item from v1 to v4 (section 6) and the enrichment of the books (section 9).
- **Then we merged the two methods.** Each of us made our own fusion, with Nathan's best user-user and Clément's best item-item: `hybride_v2.py` for Clément, `fusion_user_item.py` for Nathan. Both give almost the same score, and Nathan's fusion has the best Kaggle score (section 8).


---

## 2. The data

| File | Content |
|---|---|
| `interactions.csv` | `u` (reader), `i` (book), `t` (loan date in Unix seconds). 87,047 rows, from 2 January 2023 to 14 October 2024 |
| `items.csv` | `Title`, `Author`, `ISBN Valid`, `Publisher`, `Subjects`, `i`. 15,291 books |
| `sample_submission.csv` | `user_id`, `recommendation` (10 ids separated by spaces). 7,838 readers |

The ids are continuous: from 0 to 7,837 for readers, from 0 to 15,290 for books. We therefore use them directly as row and column numbers of the reader × book matrix.


---

## 3. Exploration (EDA)

Before coding a model, we analysed the data step by step, in `notebooks/01_eda.ipynb`:
- look at the three files and the meaning of each column;
- count missing values and duplicates;
- check that book and reader ids match across files;
- convert the dates and look at the period covered;
- measure reader activity and book popularity;
- study repeated loans and the text of the books (titles, authors, ISBN);
- check the submission format (10 books per reader, ids that exist in the catalogue).

For each step, we wrote down in `docs/eda journal` what we did, what we found and what we decided. At this stage, we removed nothing: we only observed. The cleaning decisions come afterwards (section 4). Here are the main results.

### Readers have little history
- The median is 6 loans per reader (mean 11, maximum 385).
- The median is 4 **different** books per reader.
- 40% of readers have 3 different books or fewer.

### Most books are rarely borrowed
- The median is 3 readers per book.
- 15% of books have a single reader, and 182 books were never borrowed.
- The 1,000 most borrowed books (6.5% of the catalogue) account for 27% of the loans. Popularity alone is therefore not enough.

### The matrix is almost empty
- There are 64,003 observed reader–book pairs, out of 120 million possible, i.e. 0.053%.
- We therefore use sparse matrices (`csr_matrix`). A full matrix would take about 1 GB.

### The metadata is incomplete
| Column | Missing values |
|---|---|
| Author | 2,653 (17.4%) |
| Subjects | 2,223 (14.5%) |
| ISBN Valid | 723 (4.7%) |
| Publisher | 25 (0.2%) |

There are also formatting issues:
- 97% of titles end with ` /`;
- 25% of authors contain dates ("Dupont, Jean, 1950-");
- subjects are separated by `;` or `--`.

### Many loans are repeated
- 10,376 reader–book pairs appear several times.
- Among the gaps between two loans of the same book by the same reader:
  - 23% are 5 seconds or less: it is the same book scanned twice;
  - the median is 38 days: these are real re-borrows.
- Looking further, the most frequent gap between two re-borrows is **112 days** (16 weeks, probably the length of a loan). A reader renews about 4 times at most.

### Activity drops in 2024
The number of loans per month drops from February 2024. There are also seasonal waves (July, end of August, December, January–February). This has to be taken into account for the validation (section 5).

---

## 4. Cleaning

Script: `src/cleaning.py` (from `data/raw/` to `data/cleaned/`). The choices were made in `notebooks/cleam_interactions.ipynb` and `notebooks/clean_items.ipynb`.

### Interactions
| Decision | Why |
|---|---|
| Remove the **double scans**: same reader, same book, less than 1 day apart. We go from 87,047 to **78,478** rows | These are technical duplicates. Checked on Kaggle: 0.16881 without this cleaning, 0.16915 with it |
| **Keep** the re-borrows (1 day apart or more) | About 30% of future loans are books already borrowed. It is a very strong signal (section 10.1) |
| Convert `t` to an integer | The dates were floats |

### Books
- **Title:** we remove the final ` /` and the punctuation at the end of the title.
- **Author:** we remove the dates, the invisible characters and the punctuation around the name.
  - There was a trap: `strip(",(.-)")` without a space did not work, we fixed it with `strip(" ,(.-)")`.
- **Subjects:** we split on `;` and `--`, convert to lower case and remove duplicates. The result is written `"a | b | c"`.
- **ISBN:** we write them `"x | y"`, as text to keep the leading zeros.
- **New `text` column** = title + author + subjects. This is the text used by the TF-IDF and the embeddings.

### Deliberately not cleaned
- **933 duplicate books** (same title and same author, but different `i`): they are different copies.
- **182 books never borrowed:** we keep them, the TF-IDF can still recommend them.
- **Readers with a single loan:** we keep them. Their list is completed with the most popular books.

When the CSVs are read again, empty cells become `NaN` again. We therefore always do `items["text"] = items["text"].fillna("")`.

---

## 5. Local validation

Script: `src/evaluation.py`. Nathan also has an evaluation script for the user-user: `src/user-user/evaluation.py`.

### The method
- **Time split, with the same cut date for everyone:**

  | Part | Share of the loans | Period | Rows |
  |---|---|---|---|
  | Train | 70% oldest | 02/01/2023 → 11/01/2024 | 54,934 |
  | Validation | next 10% | 11/01/2024 → 25/02/2024 (45 days) | 7,848 |
  | Test | 20% most recent | 25/02/2024 → 14/10/2024 (231 days) | 15,696 |

- We choose the settings on the **validation**, learning on the train.
- We compare the models on the **test**, learning on train + validation.
- We compute the 5 metrics from the course: MAP@10, Precision@10, Recall@10, HitRate@10, MRR@10.


### Why a common date and not a split per reader
- **Our first version** split the history of each reader, as in the lab.
  - It chose a half-life of 365 days (0.17116).
  - Looking at the dates, 29% of this "test" fell in 2023. But Kaggle predicts the future of **everyone**, after October 2024.
- **With a common cut date:**
  - the validation (about 0.18) looks like Kaggle (about 0.17);
  - the gains are found again on Kaggle: from item-item v1 to v2, +0.0100 on validation and +0.0097 on Kaggle.


### What the validation does not see
The validation lasts only 45 days, but the test lasts 231. Once (idea A, “piste A” in the code, section 10.2), a gain on the validation did not hold on the test nor on Kaggle. Since then, we also check the test before believing a gain.

---

## 6. Item-item: from v1 to the final version

Idea: if you borrowed book A, and the readers of A also borrow B, we suggest B to you.

The scripts are in `src/item-item/` (v1, v2) and `src/Embeddings/` (v3, v4, final version).

### v1: simple collaborative filtering (like Task 3 of the lab)
- Reader × book matrix with 0/1.
- Similarity between books: `cosine_similarity(data_matrix.T)`.
- Score of a book for a reader: `user_matrix[user].dot(similarity)`. We keep the 10 best, and complete with popular books if needed.
- **Difference with the lab:** we do **not** divide by the sum of the similarities. We tested it: 0.135 with the division, 0.149 without. The division gives too much weight to books that have only one neighbour.
- **Kaggle: 0.15948.**

### v2: we weight the reader's profile
- `poids = nb_emprunts × 0.5 ** (age_jours / demi_vie)` (weight = number of loans × 0.5 ^ (age in days / half-life))
  - A book borrowed often counts more.
  - An old loan counts less: its weight is divided by 2 every `demi_vie` (half-life) days.
- The similarity between books is still computed with 0/1. Weighting it too did worse.
- **Kaggle: 0.16915** (half-life of 180 days).

### v3: we add the text with TF-IDF
- `TfidfVectorizer(stop_words=mots_vides, min_df=2)` on the `text` column, then the cosine similarity. The notebook is `notebooks/tfidf.ipynb`.
  - `mots_vides` (stop words) is a list we wrote ourselves in French, English and German. sklearn only has English.
  - `min_df=2` removes the words present in a single book: we go from 33,488 to 14,727 words.
- Mix: `similarite = beta × emprunts + (1 − beta) × texte` (similarity = beta × loans + (1 − beta) × text).
- The text mostly helps for the rarely borrowed books: two books with the same subject ("roman policier" = detective novel, "Suisse" = Switzerland) look alike even if nobody read them together.
- **Kaggle: 0.17374** (half-life 90, beta 0.5) and **0.17318** (half-life 180, beta 0.7, settings chosen by the validation).

Grid on the validation (MAP@10), extract from `experiments/experiments_item_validation.csv`:

| half-life \ beta | 1.0 (loans only) | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| 180 | 0.1773 | 0.1784 | 0.1796 | 0.1793 | 0.1794 |
| 210 | 0.1774 | 0.1790 | 0.1796 | 0.1791 | 0.1797 |
| 240 | 0.1775 | 0.1791 | **0.1798** | 0.1795 | 0.1794 |
| 270 | 0.1765 | 0.1785 | 0.1795 | 0.1796 | 0.1795 |

We kept **half-life 240, beta 0.7**. All these values are very close: the model is not sensitive to these settings around 180–270.

### v4: we add embeddings (Sentence-Transformers)
- Script: `src/Embeddings/embeddings.py`. Model `paraphrase-multilingual-MiniLM-L12-v2`, multilingual because the books are in French, German and English. We get 384 numbers per book, saved in `data/embeddings.npy`.
- Mix: `similarite = v3 + gamma × embeddings` (similarity = v3 + gamma × embeddings). We also tested keeping only the k nearest neighbours.

| k neighbours \ gamma | 0.05 | 0.1 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| all | 0.1798 | 0.1797 | 0.1795 | 0.1789 | 0.1763 |
| 20 | **0.1802** | 0.1794 | 0.1791 | 0.1778 | 0.1728 |
| 100 | 0.1794 | 0.1788 | 0.1773 | 0.1760 | 0.1687 |

(without embeddings: 0.1798)

- **Gain: only +0.0004.** Alone, the embeddings do much worse than the TF-IDF (about 0.08 against 0.11 on the test). Why:
  - the subjects are a controlled vocabulary ("roman policier", "Suisse -- histoire") that the TF-IDF finds word for word;
  - the texts are very short (title + author + subjects);
  - with the embeddings, all books look a bit alike (mean similarity of 0.31).
- For item-item, we therefore keep **v3**. The embeddings are more useful in the user-user (section 7).

---

## 7. User-user

Nathan's part. The scripts are in `src/user-user/` and v12 with embeddings is in `src/Embeddings/user_knn_v12_embeddings.py`.

The idea is to find the readers who borrowed the same books as you. We then look at what they borrowed, giving more weight to the readers who look most like you. We measure this resemblance with the cosine similarity, as in the course.

### From v1 to v12

| Version | What changes | Kaggle (MAP@10) |
|---|---|---:|
| v1 | Reader × book matrix with 0s and 1s. Weighted sum of the neighbours' loans. | 0.11075 |
| v2 | We keep only the closest readers. We test several numbers of neighbours. | 0.11142 |
| v3 – v4 | We test recency and the number of loans separately. At this stage, these two tests give a lower score. | 0.10152 / 0.10338 |
| v5 | We add the **IDF**. Two readers who share a rare book look more alike than if they share a best-seller. | 0.11586 |
| v6 | We also include the reader's own loans, because they may borrow a book again. We test a power on the similarities to give more weight to the closest neighbours. | 0.14753 |
| v7 | We test the **frequency** again, with the own history included. A book borrowed several times counts more. | 0.16189 |
| v8 – v9 | We combine frequency and recency. The weight of a book decreases when its last loan is old. We then adjust the IDF and the power of the similarities. | 0.16756 → 0.16822 |
| v10 | We test 648 combinations of settings on the two per-reader splits. The gains become small, so we keep this version as a reference before adding the embeddings. | 0.16837 |
| v11 | We add Clément's **embeddings**. The final score combines 90% user-user and 10% content, after normalisation. | 0.17184 |
| **v12** | We take the mix of v11 and tune the user-user with a common cut date (section 5). | **0.17229** |

The IDF of v5 is computed on the **loans**. In the computation, each reader plays the role of a document and each book that of a word. The embeddings of v11 use the **text** of the records. We combine the vectors of the books already borrowed to represent the reader's tastes, then look for books close to this profile.

### Tuning of v12

We tested 72 sets of parameters, each with and without embeddings, i.e. **144 trials** on the common validation (`experiments/experiments_user_validation.csv`). We kept 100 neighbours, a power of 3, an own weight of 1 and a half-life of 180 days. The content score keeps a weight of 0.10.

| Model | Validation MAP@10 | Test MAP@10 |
|---|---:|---:|
| user-user without embeddings (best setting) | 0.1778 | – |
| **user-user v12 + embeddings** | **0.1803** | 0.1114 |

On the validation, the best user-user with embeddings gains about **0.0025** over the best one without. We keep v12 for the fusion with item-item.

---

## 8. Hybrid: item-item + user-user

Scripts in `src/merge user item/`: `hybride.py` and `hybride_v2.py` (Clément), and the final version `fusion_user_item.py` (Nathan).

```
score = alpha × normalise(item-item score) + (1 − alpha) × normalise(user-user score)
```
`normalise` divides each score by its maximum, so that both are between 0 and 1.

The two methods do not make mistakes on the same readers. The mix therefore gains a little on both.

### Choice of alpha on the validation (`experiments/experiments_hybride.csv`)
| alpha (weight of item-item) | 0 | 0.1 | 0.2 | **0.3** | 0.5 | 0.7 | 1 |
|---|---|---|---|---|---|---|---|
| hybrid v1 (user-user v10) | 0.1771 | **0.1821** | 0.1821 | 0.1814 | 0.1810 | 0.1812 | 0.1798 |
| hybrid v2 (user-user v12) | 0.1803 | 0.1814 | 0.1819 | **0.1820** | 0.1818 | 0.1819 | 0.1798 |

### The versions
| Version | Content | Validation | Test | Kaggle |
|---|---|---|---|---|
| hybrid v1 | item v3 + user-user v10, alpha 0.1 to 0.2 | 0.1821 | 0.1109 | 0.17323 |
| hybrid v2 | item v3 + user-user v12 (embeddings), alpha 0.3 | 0.1820 | 0.1129 | 0.17448 |
| **final fusion** | 70% user-user v12 + 30% item-item v3, with a half-life of 180 days for item-item. Weight chosen on the validation among 21 values | **0.1821** | – | **0.17462** |

The final fusion and hybrid v2 are almost the same model. The gap on Kaggle (+0.00014) is of the same order as the noise of the public leaderboard.

---

## 9. Enriching the books: Open Library and LLM

We then completed the metadata with public APIs and LLMs (only to prepare the data). We did it for the books that have no subjects.

**The problem:** 14.5% of the books have no subjects, mostly novels. For them, the TF-IDF only has the title and the author, and it ranks them almost at random. The median rank of a book that was really borrowed is 8,189 for these books, against 1,256 for the others.

### 9.1 Open Library (free public API)
Script: `src/enrichissement_data/enrichir_open_library.py`.
1. For each ISBN, we get the "edition" record, asking for 50 ISBNs per request.
2. For each edition, we get the "work" record. This is where the subjects and the summaries are.
3. We write `data/enrichi/items_enrichis.csv` (columns `ol_sujets` and `ol_description`).

The script waits 1 second between two requests. It saves as it goes and resumes where it stopped. It only sends ISBNs, with a generic User-Agent.

| Result | |
|---|---|
| ISBNs searched | 35,918 |
| ISBNs found | 15,369 |
| Works retrieved | 7,066 |
| Books that gain subjects or a summary | 4,457 / 15,291 |
| … of which books that had no subjects | 590 / 2,223 |
| Books still without any information | 1,633 |

### 9.2 Local LLM (Ollama, gemma4:12b)
Script: `src/enrichissement_data/enrichir_llm.py`. It processes the 1,633 books that were left without information.
- We only send the title, the author and the publisher.
- The LLM answers in JSON:
  - a **genre** chosen from a fixed list of 33 genres, taken from the catalogue subjects to speak the same vocabulary as the TF-IDF;
  - 3 to 5 short **themes**.
- Settings: `temperature 0` and `seed 42`, to get the same result every time.
- The model runs **on our computer**.
- Result in `data/enrichi/items_llm.csv`.

### 9.3 Result: no gain on the score
We add the enriched text to the `text` column of the TF-IDF, and run hybrid v2 again (`experiments/experiments_texte.csv`):

| TF-IDF text | Validation | Test |
|---|---|---|
| base text | 0.18200 | 0.1129 |
| + Open Library subjects | 0.18205 | 0.1133 |
| + Open Library subjects and summaries | 0.18187 | 0.1132 |
| + Open Library subjects + LLM | 0.18203 | 0.1130 |

**Why it changes nothing:** about 90% of the score comes from the books already borrowed (section 10.1), not from the text. And the enriched books are mostly well-known novels, which collaborative filtering already finds thanks to the loans. We therefore kept the base text for Kaggle. The enrichment is still useful to explain the recommendations in the application.

---

## 10. Other ideas we tested

### 10.1 Books already borrowed: where the score comes from
Analysis done on the validation:
- 31% of the validation loans are books that the reader had **already** borrowed.
- If we forbid recommending a book already read, the MAP goes from 0.182 to **0.017**. About 90% of the score therefore comes from rereads.
- 67.5% of readers only borrow new books. For them, the AP is about 0.005: predicting a never-read book among 15,000 is very hard.
- An "oracle" that would perfectly rank the right books already read would score 0.2457 on the validation. This is the ceiling of this approach.

We tested a weight on the books already read (`src/merge user item/hybride_v3.py`, `poids_relecture`). Lowering it always does worse, and raising it changes nothing. We therefore keep 1.

### 10.2 Idea A (“piste A”): a learned re-borrow rate
Idea: a book borrowed 112 days ago is more likely to be borrowed again than a book borrowed 2 years ago.
- We learn a table of rates according to the age of the last loan (30, 60, 90, 130, 180, 365, 730 days) and the number of loans (1 to 4).
- To do so, we cut the last 45 days of the train, and count who borrowed what again.
- The rate is added as a bonus: `score + poids_taux × taux` (score + rate weight × rate). We first tried to multiply it, but it broke the ranking (0.07).

| | Validation | Test | Kaggle |
|---|---|---|---|
| hybrid v2 | 0.1820 | 0.1129 | 0.17448 |
| hybrid v4 (+ rate table) | **0.1876** | 0.1107 | 0.174 |

On the validation, the best setting is `poids_taux` 2 and alpha 0.3 (the one submitted to Kaggle). The test was computed with the setting chosen by `evaluation.py` (`poids_taux` 5, alpha 0.2).

The gain on the validation holds neither on the test nor on Kaggle, even when learning the table on a 231-day window. The public leaderboard is probably computed on a long period, like our test. We did not keep this version (`src/merge user item/hybride_v4.py`, `experiments/experiments_hybride_v4.csv`).

### 10.3 Association rules (seen in class)
Script: `src/evaluation_association.py`. We replace the cosine similarity between books with:
- the **confidence**: `nb(X and Y) / nb(X)`;
- a **soft lift**: `confidence / sqrt(nb(Y))`. The real lift favours rare books too much;
- the **same-day baskets**: the books borrowed by the same reader on the same day.

| Similarity between books | Item alone (val.) | Hybrid (val.) | Item alone (test) | Hybrid (test) |
|---|---|---|---|---|
| **cosine (kept)** | 0.1798 | 0.1820 | 0.1081 | 0.1129 |
| confidence | 0.1627 | 0.1766 | 0.1030 | 0.1109 |
| soft lift | 0.1788 | 0.1818 | 0.1063 | 0.1117 |
| same-day baskets | 0.1751 | 0.1804 | 0.1085 | 0.1125 |
| cosine + same-day baskets | 0.1794 | 0.1823 | 0.1101 | 0.1129 |

No gain: the confidence pushes very popular books, and the cosine already does the work of the lift.

### 10.4 Long validation (5 months)
We redid the settings with a 5-month validation instead of 45 days, so that it looks more like the test. Item-item alone then prefers a half-life of 120 days and a beta of 0.5, but the hybrid does not change. We kept the starting settings.

### 10.5 Clustering
Not tested for the score: a group of readers is coarser than their 100 nearest neighbours. It can be used to describe reader profiles in the application.

### 10.6 Larger embedding models
Scripts: `src/Embeddings/embeddings_grand.py` (computation) and `src/evaluation_embeddings.py` (comparison).

We replaced MiniLM with two larger multilingual models. The rest of hybrid v2 does not change, we only test the weight of the embeddings in the user-user. "Enriched" version: we add to the text the Open Library subjects and summaries and the LLM themes. The embeddings understand sentences better than the TF-IDF, so this is where the summaries had a chance to help.

| Embeddings | Numbers per book | Model size | Hybrid (val.) | Hybrid (test) |
|---|---|---|---|---|
| **MiniLM (kept)** | 384 | ≈ 0.5 GB | **0.1820** | **0.1129** |
| mpnet | 768 | ≈ 1 GB | 0.1822 | 0.1127 |
| bge-m3 | 1024 | ≈ 2.3 GB | 0.1823 | 0.1128 |
| bge-m3, enriched text | 1024 | ≈ 2.3 GB | 0.1821 | 0.1126 |

(All with a weight of 0.1. With weights of 0.2 or 0.3, the results are of the same order.)

**No gain**: the gaps are ±0.0003, which is noise. The big models gain a tiny bit on the validation and lose a tiny bit on the test. In the user-user alone, they even do a bit worse on the validation: 0.1790 to 0.1799, against 0.1803 with MiniLM. All the figures are in `experiments/experiments_embeddings_modeles.csv`.

The embeddings only weigh 10% of the user-user score, and 90% of the score comes from the books already read. Understanding the text of the books better therefore hardly changes the top 10. We keep the smallest model: it does as well, and it is faster and more frugal (section 13).

---

## 11. What did not work

| Trial | Result |
|---|---|
| Divide by the sum of the similarities (lab formula) | 0.135 against 0.149 |
| Weight the similarity between books (instead of 0/1) | worse |
| Very short half-life (7 or 14 days) | worse than no weighting |
| Keep only the k nearest neighbours of books (k = 20 to 200) | no effect |
| TF-IDF settings (min_df 3 or 5, max_df, sublinear_tf, bigrams, adding the publisher) | ±0.0005, nothing clear |
| Title only or subjects only in the TF-IDF | worse than the full text |
| Embeddings alone (item-item) | about 0.08 against 0.11 |
| Keep the double scans | 0.16881 against 0.16915 on Kaggle |
| Per-reader split for the validation | wrong settings, 0.17116 on Kaggle |
| Open Library and LLM enrichment | no gain (section 9.3) |
| Re-borrow rate table (idea A) | gain on the validation only (section 10.2) |
| Association rules | no gain (section 10.3) |
| Larger embedding models (mpnet, bge-m3), with or without enriched text | no gain (section 10.6) |

---

## 12. Results

### On the local test (231 days, learned on train + validation)
File: `experiments/experiments_item.csv`.

| Model | MAP@10 | Precision@10 | Recall@10 | HitRate@10 | MRR@10 |
|---|---|---|---|---|---|
| Popularity | 0.0114 | 0.0043 | 0.0223 | 0.0412 | 0.0166 |
| item-item v1 (0/1) | 0.0993 | 0.0466 | 0.1496 | 0.2571 | 0.1580 |
| item-item v2 + weights | 0.1048 | 0.0479 | 0.1511 | 0.2599 | 0.1672 |
| item-item v3 + TF-IDF | 0.1081 | 0.0493 | 0.1571 | 0.2664 | 0.1714 |
| item-item v4 + embeddings | 0.1084 | 0.0498 | 0.1583 | 0.2679 | 0.1718 |
| user-user v10 | 0.1080 | 0.0499 | 0.1583 | 0.2697 | 0.1726 |
| user-user v12 + embeddings | 0.1114 | 0.0512 | 0.1632 | 0.2775 | 0.1776 |
| hybrid v1 | 0.1109 | 0.0509 | 0.1619 | 0.2752 | 0.1763 |
| **hybrid v2** | **0.1129** | 0.0515 | 0.1636 | 0.2793 | 0.1790 |

The test is lower than the validation because it covers 231 days instead of 45: predicting far into the future is harder. Each step improves the 5 metrics.


---

## 13. Costs and compute time

Everything ran on a MacBook (M5 chip, 24 GB). No rented GPU, no paid API.

| Step | When | Time | Cost |
|---|---|---|---|
| Cleaning (`cleaning.py`) | once | a few seconds | $0 |
| Embeddings (`embeddings.py`) | once | about 5 min | $0 |
| Larger embeddings (`embeddings_grand.py`) | once per model | about 3 min per model on the Mac chip, plus the download (≈ 1 GB for mpnet, ≈ 2.3 GB for bge-m3) | $0 |
| Open Library | once | about 7,800 requests (≈ 720 batches of 50 ISBNs + 7,066 works), 1 s wait between each, a few hours | $0 |
| Local LLM (gemma4:12b) | once | 1,633 books, 54 min, 482,368 tokens read and 75,334 tokens written | $0 (electricity only) |
| Full evaluation (`evaluation.py`) | at each trial | a few minutes; one validation + test run of the hybrid ≈ 27 s | $0 |
| Making the recommendations for Kaggle | at each submission | from a few seconds to a few minutes | $0 |

**Choices for frugality:**
- We use sparse matrices.
- We keep the small embedding model (MiniLM, 384 dimensions): it runs on the CPU, and models 2 to 4 times larger do not do better (section 10.6).
- We compute everything expensive (embeddings, API, LLM) only once, and save it in a file.
- To recommend, we need neither Internet nor an LLM.
- With a paid LLM through an API, the 482,000 tokens would have cost a few cents to a few dollars depending on the model. But the gain on the score was zero, so the free local one was enough.

---

## 14. Limits

- **We mostly recommend books already read.** About half of our recommendations are books already borrowed by the reader. This is what the MAP rewards (section 10.1), so we cannot remove them from the Kaggle submission without losing almost the whole score. But for a real reader, it is not very useful. In the application, we therefore separate the "Borrow again" and "New for you" books, with a filter (section 15).
- **Popularity bias:** the most borrowed books come up more often, and we complete with the most popular ones when books are missing.
- **Cold start:**
  - 9.6% of the books borrowed in the test had never been borrowed before. Collaborative filtering cannot find them, only the text can help.
  - Readers with 1 or 2 loans mostly receive popular books.
- **Small gaps:** above 0.17, the differences between our versions are of the order of 0.001. This is close to the noise of the public leaderboard.
- **Ceiling:** even a perfect ranking of the books already read would only give 0.2457 on the validation.

---

## 15. Streamlit application

Nathan made a pixel-art bookshop in `app/app.py`. Clément added the labels, the explanations and the filter. The interface is in English.

We enter a reader number in **Reader ID** (for example `112`), or pick a demo reader, then click **Find my books**. The bookseller turns around, walks back to the shelves and stops for a moment to look for the books. When he comes back to the counter, we see the 10 recommendations.

**What the panel shows:**
- **The demo readers:** a typical reader, a reader who rereads a lot, a big reader and a new reader with a single book.
- **The model used:** it is always our final model, the user-user + item-item + embeddings fusion. The panel says so, with its Kaggle score.
- **The 10 books**, with the title, the author and the cover if available. The new books come first, then the books to borrow again.
- **A label for each book:**
  - **↺ Borrow again**: the reader already borrowed this book. We show how many times and when.
  - **✦ New for you**: the reader never borrowed it.
- **An explanation for each new book:**
  - "Same author as X, which you borrowed";
  - "Same subject as X: roman policier". We take the rarest common subject, i.e. the most precise one;
  - "12 readers who borrowed X also borrowed this one". This is the idea of collaborative filtering;
  - otherwise: very popular book, or readers with similar tastes.
- **A filter** All / Borrow again / New for you. This is our answer to the limit "we mostly recommend books already read" (section 14): the reader can keep only the discoveries.
- **The last 5 books** borrowed by the reader.

**How it works:**
- Streamlit reads the lists already computed in `submission/fusion_user_item.csv`.
- It finds the titles, authors and subjects in `data/cleaned/items.csv`, and the reader history in `data/cleaned/interactions.csv`. This is what allows computing the labels and the explanations.
- The background images are in `app/assets/`.
- The application runs locally and offline. Only the covers come from the Internet (Open Library), and they can be turned off with a checkbox. Without Internet, a coloured box replaces the cover.

To launch the application, see section 16.

_Screenshots to add._

---

## 16. Running the project

```bash
git clone https://github.com/0xcsanta/Project-DATA-ML-OUCHY.git
cd Project-DATA-ML-OUCHY
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Put `interactions.csv`, `items.csv` and `sample_submission.csv` (downloaded from Kaggle) in `data/raw/`. Then, always from the root of the project:

```bash
python src/cleaning.py                                   # data/cleaned/  (a few seconds)
python src/Embeddings/embeddings.py                      # data/embeddings.npy  (~5 min)

# optional: enrichment (Internet + Ollama, only once)
python src/enrichissement_data/enrichir_open_library.py  # a few hours
ollama pull gemma4:12b
python src/enrichissement_data/enrichir_llm.py           # ~1 h

# local evaluation
python src/evaluation.py                                 # result tables
python src/evaluation_association.py                     # association rules (~3 min)
python src/Embeddings/embeddings_grand.py                # optional: larger embeddings (~3 min per model)
python src/evaluation_embeddings.py                      # embeddings comparison (~10 min)

# final submission
python "src/merge user item/fusion_user_item.py"         # submission/fusion_user_item.csv
python "src/merge user item/hybride_v2.py"               # submission/hybride_v2.csv

# application
python -m pip install streamlit
python -m streamlit run app/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [127.0.0.1:8501](http://127.0.0.1:8501) in the browser. To test only the website, the cleaned catalogue, the fusion CSV and the images in `app/assets/` are enough.

---

## 17. Repository layout

```
data/                         (not on GitHub)
  raw/                        Kaggle files
  cleaned/                    output of cleaning.py
  enrichi/                    output of Open Library and the LLM
  embeddings.npy
docs/eda journal              detailed journal of the exploration
notebooks/                    01_eda, cleam_interactions, clean_items, tfidf
experiments/                  all the result tables (CSV)
src/
  cleaning.py                 cleaning
  evaluation.py               local validation (item-item, hybrids, text, idea A)
  evaluation_association.py   association rules
  evaluation_embeddings.py    comparison of the embedding models
  item-item/                  item-item v1, v2 and half-life variants
  Embeddings/                 v3 TF-IDF, v4 embeddings, embeddings.py, embeddings_grand.py, user-user v12
  user-user/                  user-user v1 to v11 and their evaluations (Nathan)
  merge user item/            item-item + user-user fusions:
                                fusion_user_item.py (final, Nathan), hybride.py, hybride_v2.py (Clément),
                                hybride_v3.py, hybride_v4.py (trials: weight of rereads, idea A)
  enrichissement_data/        Open Library and LLM
app/                          Streamlit application
submission/                   CSVs sent to Kaggle (not on GitHub)
```

---

## 18. Use of AI

As requested, we state where we used AI:
- **Data preparation:** a local LLM (gemma4:12b with Ollama) gave a genre and themes to the 1,633 books with no information at all (section 9.2). It is **not** used to recommend.
- **Code help:** we used an AI assistant (Claude and codex) throughout the project, like a classmate we ask questions to. We mostly used it:
  - when we had an error we did not understand;
  - when we were stuck on a code problem;
  - when we did not know which library or function to use;
  - to suggest ideas for experiments and help us read the results.

  We always kept control.
- **Report:** the assistant also helped us format this README, from our notes and results.
