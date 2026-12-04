# Agent de Veille Scientifique avec Citations Vérifiées

Agent de veille scientifique sur arXiv qui collecte, classe, regroupe et **synthétise** des articles de recherche, avec une **garantie anti-hallucination** : chaque citation produite par le LLM est vérifiée de façon déterministe.

**Domaine de veille :** Intelligence Ambiante (AmI) × Machine Learning, à l'intersection de trois catégories arXiv (`cs.LG`, `cs.AI`, `cs.HC`).

Projet — *LLM in Data Science*, Master 2 Data Science, Aix-Marseille Université.
Auteurs : **Omar Benihya** & **Yassine Bel-khsiry**.

---

## Idée en deux temps

1. **Générer** : un LLM local (Mistral-7B) produit une synthèse multi-documents avec des citations `[DOC_i]`, à partir des seuls documents fournis.
2. **Vérifier** : un contrôle indépendant du LLM valide que chaque citation existe réellement. Une citation inventée est détectée puis neutralisée avant affichage.

> Le LLM propose, un garde-fou déterministe dispose.

---

## Architecture (pipeline de bout en bout)

1. **Collecte** — API arXiv, filtrage lexical ∩ catégoriel → base SQLite normalisée.
2. **Ranking** — TF-IDF, BM25, embeddings (`all-MiniLM-L6-v2`), puis fusion (pondérée et RRF).
3. **Clustering** — UMAP + HDBSCAN → taxonomie thématique.
4. **Synthèse** — Mistral-7B-Instruct en local (T = 0,3), prompt strict anti-hallucination.
5. **Citation grounding** — vérification programmatique (regex + ensembles) de chaque `[DOC_i]`.

---

## Résultats principaux

| Métrique | Résultat |
|---|---|
| NDCG@15 (meilleur : BM25) | **0,9417** (embeddings : 0,7138) |
| MAP@15 | 1,0000 (saturé, non discriminant) |
| Taux d'hallucination (grounding) | **0 %** (4/4 citations valides sur 5 docs) |
| Coût API | 0 € (modèle exécuté en local) |

Évaluation sur 300 articles annotés manuellement (grille 0/1/2), intervalles de confiance par bootstrap.

---

## Structure du projet

```
stage/
├── app.py                 Interface Streamlit (dashboard)
├── data/
│   ├── raw/               Données brutes arXiv (non versionnées)
│   └── processed/         Base SQLite + exports
├── src/
│   ├── collection/        Client API arXiv
│   ├── database/          Schéma SQL, accès, annotation
│   ├── ranking/           TF-IDF, BM25, embeddings, fusion, évaluation
│   ├── clustering/        UMAP + HDBSCAN
│   └── synthesis/         Résumé extractif, synthèse LLM, citation grounding
├── notebooks/             Analyse exploratoire
├── tests/                 Tests unitaires (pytest)
├── reports/               Rapport LaTeX
├── outputs/               Notes de veille générées
├── requirements.txt
└── README.md
```

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

> Pour lancer **uniquement le dashboard** (ranking + synthèse + grounding), le sous-ensemble suffit :
> ```bash
> pip install streamlit rank_bm25 sentence-transformers scikit-learn networkx numpy pandas
> ```
> `hdbscan` / `umap-learn` (clustering) et `torch` / `transformers` (LLM local, GPU) ne sont nécessaires que pour ces étapes-là.

---

## Utilisation

### Pipeline en ligne de commande

```bash
# 1. Collecte + base SQLite
python -m src.database.database

# 2. Évaluation comparée du ranking (NDCG@15, MAP@15)
python -m src.ranking.run_full_evaluation

# 3. Clustering thématique
python -m src.clustering.topic_clustering

# 4. Synthèse LLM + vérification des citations (GPU recommandé)
python -m src.synthesis.llm_synthesis
```

### Dashboard Streamlit

```bash
streamlit run app.py
```

Deux modes :
- **Demo (sans GPU)** : illustre la boucle de grounding sans charger le modèle.
- **LLM local (Mistral-7B)** : synthèse réelle (nécessite un GPU + `torch`, `transformers`, `accelerate`).

---

## Tests

```bash
pytest tests/
```
