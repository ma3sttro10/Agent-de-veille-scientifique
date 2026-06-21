"""
exploratory_analysis.py

Analyse exploratoire du corpus de veille (chapitre 3 du rapport) :
distribution temporelle, cooccurrence d'auteurs, fréquences de termes.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # rendu sans affichage interactif, adapté à l'exécution batch
import matplotlib.pyplot as plt
import networkx as nx

logger = logging.getLogger(__name__)

# Mots vides anglais minimaux, sans dépendance externe (nltk, spacy).
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "with",
        "is", "are", "was", "were", "be", "been", "being", "this", "that",
        "these", "those", "we", "our", "their", "its", "as", "by", "at",
        "from", "into", "than", "such", "can", "could", "may", "might",
        "will", "would", "shall", "should", "have", "has", "had", "do",
        "does", "did", "but", "not", "no", "it", "which", "who", "what",
        "where", "when", "how", "while", "also", "more", "most", "other",
        "using", "use", "used", "based", "propose", "proposed", "approach",
        "method", "methods", "results", "show", "shows", "shown", "paper",
        "model", "models", "data", "study", "between", "over", "via",
        "us", "i", "you", "they", "he", "she", "if", "then", "so",
    }
)

TOKEN_PATTERN: re.Pattern[str] = re.compile(r"[a-zA-Z][a-zA-Z\-]+")


class ExploratoryAnalysisError(Exception):
    """Exception de base pour toute erreur liée à l'analyse exploratoire."""


@dataclass(frozen=True, slots=True)
class PublicationRecord:
    """Représentation minimale d'une publication pour l'analyse exploratoire."""

    arxiv_id: str
    title: str
    abstract: str
    published_at: datetime


def load_publications(db_path: str | Path) -> list[PublicationRecord]:
    """
    Charge l'ensemble des publications depuis la base SQL (section 2.2).

    Raises
    ------
    ExploratoryAnalysisError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise ExploratoryAnalysisError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT arxiv_id, title, abstract, published_at FROM publications"
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise ExploratoryAnalysisError(f"Échec de la requête SQL : {exc}") from exc

    return [
        PublicationRecord(
            arxiv_id=row[0],
            title=row[1],
            abstract=row[2],
            published_at=datetime.fromisoformat(row[3]),
        )
        for row in rows
    ]


def load_publication_authors(db_path: str | Path) -> dict[str, list[str]]:
    """
    Charge l'association arxiv_id -> liste d'auteurs (ordonnée par position),
    nécessaire à l'analyse de cooccurrence.

    Raises
    ------
    ExploratoryAnalysisError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise ExploratoryAnalysisError(f"Base de données introuvable : {path}")

    query = """
        SELECT pa.arxiv_id, a.full_name
        FROM publication_authors pa
        JOIN authors a ON a.author_id = pa.author_id
        ORDER BY pa.arxiv_id, pa.author_position;
    """
    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(query).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise ExploratoryAnalysisError(f"Échec de la requête SQL : {exc}") from exc

    authors_by_publication: dict[str, list[str]] = {}
    for arxiv_id, author_name in rows:
        authors_by_publication.setdefault(arxiv_id, []).append(author_name)

    return authors_by_publication



def plot_temporal_distribution(
    publications: list[PublicationRecord], output_path: str | Path
) -> None:
    """
    Trace l'histogramme du nombre de publications par mois.

    Raises
    ------
    ExploratoryAnalysisError
        Si la liste de publications est vide ou si l'écriture échoue.
    """
    if not publications:
        raise ExploratoryAnalysisError(
            "Impossible de tracer la distribution temporelle : corpus vide."
        )

    month_keys = [p.published_at.strftime("%Y-%m") for p in publications]
    counts = Counter(month_keys)
    sorted_months = sorted(counts.keys())
    sorted_counts = [counts[m] for m in sorted_months]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(sorted_months, sorted_counts, color="#4472C4")
    ax.set_xlabel("Mois de publication")
    ax.set_ylabel("Nombre de publications")
    ax.set_title("Distribution temporelle des publications du corpus")
    ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output_path, dpi=150)
    except OSError as exc:
        raise ExploratoryAnalysisError(
            f"Échec de l'écriture du graphique : {exc}"
        ) from exc
    finally:
        plt.close(fig)

    logger.info("Distribution temporelle sauvegardée vers %s", output_path)



def build_coauthorship_graph(
    authors_by_publication: dict[str, list[str]], min_collaborations: int = 1
) -> nx.Graph:
    """
    Construit le graphe de coécriture pondéré par le nombre de publications
    cosignées (section 3.2 du rapport).
    """
    graph = nx.Graph()

    for arxiv_id, authors in authors_by_publication.items():
        for i in range(len(authors)):
            for j in range(i + 1, len(authors)):
                a, b = authors[i], authors[j]
                if graph.has_edge(a, b):
                    graph[a][b]["weight"] += 1
                else:
                    graph.add_edge(a, b, weight=1)

    if min_collaborations > 1:
        edges_to_remove = [
            (u, v)
            for u, v, data in graph.edges(data=True)
            if data["weight"] < min_collaborations
        ]
        graph.remove_edges_from(edges_to_remove)
        graph.remove_nodes_from(list(nx.isolates(graph)))

    return graph


def plot_coauthorship_graph(graph: nx.Graph, output_path: str | Path) -> None:
    """
    Trace une visualisation du graphe de coécriture.

    Raises
    ------
    ExploratoryAnalysisError
        Si le graphe est vide ou si l'écriture échoue.
    """
    if graph.number_of_nodes() == 0:
        raise ExploratoryAnalysisError(
            "Impossible de tracer le graphe de coécriture : aucun nœud."
        )

    fig, ax = plt.subplots(figsize=(10, 10))
    pos = nx.spring_layout(graph, seed=42, k=0.3)
    weights = [graph[u][v]["weight"] for u, v in graph.edges()]

    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=30, node_color="#4472C4")
    nx.draw_networkx_edges(
        graph, pos, ax=ax, width=[0.5 + 0.5 * w for w in weights], alpha=0.4
    )
    ax.set_title("Graphe de coécriture (cooccurrence d'auteurs)")
    ax.axis("off")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output_path, dpi=150)
    except OSError as exc:
        raise ExploratoryAnalysisError(
            f"Échec de l'écriture du graphique : {exc}"
        ) from exc
    finally:
        plt.close(fig)

    logger.info("Graphe de coécriture sauvegardé vers %s", output_path)



def tokenize(text: str) -> list[str]:
    """Tokenise un texte en mots minuscules, hors mots vides et tokens courts."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if t not in ENGLISH_STOPWORDS and len(t) > 2]


def compute_term_frequencies(
    publications: list[PublicationRecord], top_n: int = 30
) -> list[tuple[str, int]]:
    """
    Calcule la fréquence des unigrammes dans titres et résumés concatenés.

    Returns
    -------
    list[tuple[str, int]]
        Les `top_n` termes les plus fréquents, triés par fréquence décroissante.

    Raises
    ------
    ExploratoryAnalysisError
        Si le corpus est vide.
    """
    if not publications:
        raise ExploratoryAnalysisError(
            "Impossible de calculer les fréquences : corpus vide."
        )

    counter: Counter[str] = Counter()
    for pub in publications:
        combined = f"{pub.title} {pub.abstract}"
        counter.update(tokenize(combined))

    return counter.most_common(top_n)


def plot_term_frequencies(
    frequencies: list[tuple[str, int]], output_path: str | Path
) -> None:
    """
    Trace un graphique en barres horizontales des termes les plus fréquents.

    Raises
    ------
    ExploratoryAnalysisError
        Si la liste de fréquences est vide ou si l'écriture échoue.
    """
    if not frequencies:
        raise ExploratoryAnalysisError(
            "Impossible de tracer les fréquences : liste vide."
        )

    terms, counts = zip(*reversed(frequencies))

    fig, ax = plt.subplots(figsize=(8, max(6, len(terms) * 0.3)))
    ax.barh(terms, counts, color="#ED7D31")
    ax.set_xlabel("Fréquence")
    ax.set_title("Termes les plus fréquents (titres et résumés)")
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output_path, dpi=150)
    except OSError as exc:
        raise ExploratoryAnalysisError(
            f"Échec de l'écriture du graphique : {exc}"
        ) from exc
    finally:
        plt.close(fig)

    logger.info("Fréquences de termes sauvegardées vers %s", output_path)



def compute_bigram_frequencies(
    publications: list[PublicationRecord], top_n: int = 20
) -> list[tuple[str, int]]:
    """
    Calcule la fréquence des bigrammes dans titres et résumés.

    Raises
    ------
    ExploratoryAnalysisError
        Si le corpus est vide.
    """
    if not publications:
        raise ExploratoryAnalysisError(
            "Impossible de calculer les bigrammes : corpus vide."
        )

    counter: Counter[str] = Counter()
    for pub in publications:
        tokens = tokenize(f"{pub.title} {pub.abstract}")
        bigrams = (f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1))
        counter.update(bigrams)

    return counter.most_common(top_n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"
    OUTPUT_DIR = Path("data/processed/exploratory_analysis")

    try:
        publications = load_publications(DB_PATH)
        authors_by_pub = load_publication_authors(DB_PATH)
    except ExploratoryAnalysisError as error:
        logger.error("Échec du chargement des données : %s", error)
    else:
        print(f"Corpus chargé : {len(publications)} publications.")

        # 1. Distribution temporelle
        plot_temporal_distribution(
            publications, OUTPUT_DIR / "distribution_temporelle.png"
        )

        # 2. Cooccurrence d'auteurs (filtré : au moins 2 collaborations communes)
        graph_raw = build_coauthorship_graph(authors_by_pub)
        graph = build_coauthorship_graph(authors_by_pub, min_collaborations=2)
        print(
            f"Graphe brut : {graph_raw.number_of_nodes()} auteurs, "
            f"{graph_raw.number_of_edges()} collaborations."
        )
        print(
            f"Graphe filtré (>= 2 collaborations) : {graph.number_of_nodes()} "
            f"auteurs, {graph.number_of_edges()} collaborations."
        )
        if graph.number_of_nodes() > 0:
            plot_coauthorship_graph(graph, OUTPUT_DIR / "graphe_coecriture.png")
        else:
            logger.warning(
                "Graphe filtré vide : aucune paire d'auteurs avec 2+ "
                "collaborations communes. Le graphe brut sera tracé à la "
                "place, à titre indicatif."
            )
            plot_coauthorship_graph(graph_raw, OUTPUT_DIR / "graphe_coecriture.png")

        # 3. Fréquences de termes (unigrammes)
        term_freqs = compute_term_frequencies(publications, top_n=30)
        plot_term_frequencies(term_freqs, OUTPUT_DIR / "frequences_termes.png")
        print("Top 10 termes :", term_freqs[:10])

        # 4. Bigrammes
        bigram_freqs = compute_bigram_frequencies(publications, top_n=20)
        plot_term_frequencies(
            bigram_freqs, OUTPUT_DIR / "frequences_bigrammes.png"
        )
        print("Top 10 bigrammes :", bigram_freqs[:10])

        print(f"\nGraphiques sauvegardés dans : {OUTPUT_DIR}")