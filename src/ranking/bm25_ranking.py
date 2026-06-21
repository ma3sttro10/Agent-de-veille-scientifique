"""
bm25_ranking.py

Moteur de ranking lexical probabiliste par BM25/Okapi (section 4.2 du rapport).

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Mots vides anglais minimaux, cohérents avec les autres modules du pipeline.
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

DEFAULT_K1: float = 1.5
DEFAULT_B: float = 0.75


class Bm25RankingError(Exception):
    """Exception de base pour toute erreur liée au moteur de ranking BM25."""


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """Résultat de ranking pour un document : identifiant et score de pertinence."""

    arxiv_id: str
    score: float


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """Document minimal du corpus pour l'indexation BM25."""

    arxiv_id: str
    text: str  # titre + résumé concaténés


def load_corpus(db_path: str | Path) -> list[CorpusDocument]:
    """
    Charge le corpus depuis la base SQL (titre + résumé concaténés par document).

    Raises
    ------
    Bm25RankingError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise Bm25RankingError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT arxiv_id, title, abstract FROM publications"
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise Bm25RankingError(f"Échec de la requête SQL : {exc}") from exc

    return [
        CorpusDocument(arxiv_id=row[0], text=f"{row[1]} {row[2]}")
        for row in rows
    ]


def tokenize(text: str) -> list[str]:
    """Tokenise un texte en mots minuscules, hors mots vides et tokens courts."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if t not in ENGLISH_STOPWORDS and len(t) > 2]


class Bm25RankingEngine:
    """
    Moteur de ranking lexical probabiliste fondé sur BM25 (variante Okapi).

    Exemple
    -------
    >>> engine = Bm25RankingEngine(k1=1.5, b=0.75)
    >>> engine.fit(corpus)
    >>> results = engine.rank("ambient intelligence smart home elderly care")
    """

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        if k1 <= 0:
            raise ValueError("k1 doit être strictement positif.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b doit être compris entre 0 et 1.")

        self._k1 = k1
        self._b = b
        self._document_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._is_fitted: bool = False

    @property
    def k1(self) -> float:
        return self._k1

    @property
    def b(self) -> float:
        return self._b

    def fit(self, corpus: list[CorpusDocument]) -> None:
        """
        Indexe le corpus : tokenisation de chaque document et construction de
        l'index BM25 (statistiques de fréquence de terme et longueur moyenne
        de document).

        Raises
        ------
        Bm25RankingError
            Si le corpus est vide.
        """
        if not corpus:
            raise Bm25RankingError("Impossible d'indexer un corpus vide.")

        self._document_ids = [doc.arxiv_id for doc in corpus]
        tokenized_corpus = [tokenize(doc.text) for doc in corpus]

        try:
            self._bm25 = BM25Okapi(tokenized_corpus, k1=self._k1, b=self._b)
        except (ValueError, ZeroDivisionError) as exc:
            raise Bm25RankingError(
                f"Échec de l'indexation BM25 : {exc}"
            ) from exc

        self._is_fitted = True
        logger.info(
            "Moteur BM25 indexé : %d documents, k1=%.2f, b=%.2f.",
            len(corpus), self._k1, self._b,
        )

    def rank(self, query: str, top_n: int | None = None) -> list[RankedDocument]:
        """
        Classe le corpus par score BM25 décroissant pour la requête fournie.

        Raises
        ------
        Bm25RankingError
            Si le moteur n'a pas été indexé ou si la requête est vide après
            tokenisation.
        """
        if not self._is_fitted or self._bm25 is None:
            raise Bm25RankingError(
                "Le moteur doit être indexé via fit() avant tout appel à rank()."
            )

        query_tokens = tokenize(query)
        if not query_tokens:
            raise Bm25RankingError(
                "La requête est vide après tokenisation (uniquement des mots "
                "vides ou tokens trop courts)."
            )

        scores = self._bm25.get_scores(query_tokens)

        ranked = sorted(
            zip(self._document_ids, scores), key=lambda pair: pair[1], reverse=True
        )
        if top_n is not None:
            ranked = ranked[:top_n]

        return [RankedDocument(arxiv_id=doc_id, score=float(score)) for doc_id, score in ranked]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    AMI_QUERY = (
        "ambient intelligence smart home elderly assisted living context-aware "
        "sensor activity recognition wearable healthcare"
    )

    try:
        corpus = load_corpus(DB_PATH)
    except Bm25RankingError as error:
        logger.error("Échec du chargement du corpus : %s", error)
    else:
        print(f"Corpus chargé : {len(corpus)} documents.")

        engine = Bm25RankingEngine(k1=DEFAULT_K1, b=DEFAULT_B)
        engine.fit(corpus)

        results = engine.rank(AMI_QUERY, top_n=10)
        print(f"\n--- Top 10 documents BM25 (k1={engine.k1}, b={engine.b}) ---")
        for r in results:
            print(f"  [{r.arxiv_id}] score={r.score:.4f}")

        # Croisement avec les jugements de pertinence, si déjà en base
        try:
            connection = sqlite3.connect(DB_PATH)
            relevance = dict(
                connection.execute(
                    "SELECT arxiv_id, relevance_score FROM relevance_judgments"
                ).fetchall()
            )
            connection.close()
        except sqlite3.OperationalError:
            relevance = {}

        if relevance:
            all_results = engine.rank(AMI_QUERY)
            top15_relevance = [relevance.get(r.arxiv_id, 0) for r in all_results[:15]]
            all_relevance = list(relevance.values())
            print(f"\nPertinence moyenne TOP 15 BM25 : "
                  f"{sum(top15_relevance) / len(top15_relevance):.2f}")
            print(f"Pertinence moyenne corpus entier : "
                  f"{sum(all_relevance) / len(all_relevance):.2f}")
