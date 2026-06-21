# Agent de Veille Scientifique et Technologique avec Citations

Projet de stage M1 Data Science — Aix-Marseille Université
Domaine de veille : Intelligence Ambiante (AmI) × Machine Learning
Soutenance : 30 juin 2026

## Organisation du projet

```
stage/
├── data/
│   ├── raw/            Données brutes issues de l'API arXiv (jamais modifiées)
│   └── processed/      Base SQLite et exports nettoyés
├── src/
│   ├── collection/     Client API arXiv (filtrage lexical ∩ catégoriel)
│   ├── database/       Schéma relationnel et accès SQL
│   ├── ranking/        TF-IDF, BM25, embeddings, fusion de score
│   ├── clustering/     HDBSCAN, UMAP, taxonomie thématique
│   └── synthesis/      Agent LangChain/LangGraph, citation grounding
├── notebooks/          Analyse exploratoire (Jupyter / Colab)
├── tests/               Tests unitaires (pytest)
├── reports/             Rapport LaTeX
└── outputs/             Notes de veille générées (livrable final)
```

## Installation

```bash
python3 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation rapide du module de collecte

```python
from src.collection.arxiv_client import ArxivClient, ArxivQuerySpec, ArxivCategory

spec = ArxivQuerySpec(
    keywords=("ambient intelligence", "context-aware", "smart environment"),
    categories=(ArxivCategory.CS_LG, ArxivCategory.CS_AI, ArxivCategory.CS_HC),
    max_results=300,
)
client = ArxivClient()
articles = client.fetch_articles(spec)
```

## Tests

```bash
pytest tests/
```
