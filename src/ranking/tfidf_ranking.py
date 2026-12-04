"""
tfidf_ranking.py

Moteur de ranking lexical par TF-IDF et similarité cosinus (section 4.1).

Auteur : Omar Benihya & BEL-KHSIRY YASSINE — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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


class TfidfRankingError(Exception):
    """Exception de base pour toute erreur liée au moteur de ranking TF-IDF."""


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """Résultat de ranking pour un document : identifiant et score de pertinence."""

    arxiv_id: str
    score: float


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """Document minimal du corpus pour la vectorisation TF-IDF."""

    arxiv_id: str
    text: str  # titre + résumé concaténés


def load_corpus(db_path: str | Path) -> list[CorpusDocument]:
    """
    Charge le corpus depuis la base SQL (titre + résumé concaténés par document).

    Raises
    ------
    TfidfRankingError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise TfidfRankingError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT arxiv_id, title, abstract FROM publications"
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise TfidfRankingError(f"Échec de la requête SQL : {exc}") from exc

    return [
        CorpusDocument(arxiv_id=row[0], text=f"{row[1]} {row[2]}")
        for row in rows
    ]


class TfidfRankingEngine:
    """
    Moteur de ranking lexical fondé sur TF-IDF et la similarité cosinus.

    Exemple
    -------
    >>> engine = TfidfRankingEngine()
    >>> engine.fit(corpus)
    >>> results = engine.rank("ambient intelligence smart home elderly care")
    """

    def __init__(self, max_features: int | None = 5000) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words=list(ENGLISH_STOPWORDS),
            lowercase=True,
            max_features=max_features,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b",
        )
        self._document_ids: list[str] = []
        self._document_matrix: np.ndarray | None = None
        self._is_fitted: bool = False

    def fit(self, corpus: list[CorpusDocument]) -> None:
        """
        Apprend le vocabulaire et les poids IDF sur le corpus, et calcule la
        matrice TF-IDF de tous les documents.

        Raises
        ------
        TfidfRankingError
            Si le corpus est vide.
        """
        if not corpus:
            raise TfidfRankingError("Impossible d'entraîner sur un corpus vide.")

        self._document_ids = [doc.arxiv_id for doc in corpus]
        texts = [doc.text for doc in corpus]

        try:
            self._document_matrix = self._vectorizer.fit_transform(texts)
        except ValueError as exc:
            raise TfidfRankingError(
                f"Échec de la vectorisation TF-IDF : {exc}"
            ) from exc

        self._is_fitted = True
        logger.info(
            "Moteur TF-IDF entraîné : %d documents, vocabulaire de %d termes.",
            len(corpus),
            len(self._vectorizer.vocabulary_),
        )

    def rank(self, query: str, top_n: int | None = None) -> list[RankedDocument]:
        """
        Classe le corpus par similarité cosinus décroissante avec la requête.

        Raises
        ------
        TfidfRankingError
            Si le moteur n'a pas été entraîné ou si la requête est vide.
        """
        if not self._is_fitted or self._document_matrix is None:
            raise TfidfRankingError(
                "Le moteur doit être entraîné via fit() avant tout appel à rank()."
            )
        if not query.strip():
            raise TfidfRankingError("La requête ne peut pas être vide.")

        query_vector = self._vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self._document_matrix)[0]

        ranked_indices = np.argsort(similarities)[::-1]
        if top_n is not None:
            ranked_indices = ranked_indices[:top_n]

        return [
            RankedDocument(
                arxiv_id=self._document_ids[i], score=float(similarities[i])
            )
            for i in ranked_indices
        ]

    def get_top_terms_by_idf(self, top_n: int = 20, ascending: bool = True) -> list[tuple[str, float]]:
        """
        Retourne les termes du vocabulaire triés par poids IDF.

        Raises
        ------
        TfidfRankingError
            Si le moteur n'a pas été entraîné.
        """
        if not self._is_fitted:
            raise TfidfRankingError(
                "Le moteur doit être entraîné via fit() avant cet appel."
            )

        feature_names = self._vectorizer.get_feature_names_out()
        idf_values = self._vectorizer.idf_

        pairs = list(zip(feature_names, idf_values))
        pairs.sort(key=lambda p: p[1], reverse=not ascending)
        return pairs[:top_n]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    AMI_QUERY = (
        "ambient intelligence smart home elderly assisted living context-aware "
        "sensor activity recognition wearable healthcare"
    )

    try:
        corpus = load_corpus(DB_PATH)
    except TfidfRankingError as error:
        logger.error("Échec du chargement du corpus : %s", error)
    else:
        print(f"Corpus chargé : {len(corpus)} documents.")

        engine = TfidfRankingEngine()
        engine.fit(corpus)

        print("\n--- Termes les moins informatifs (IDF faible) ---")
        for term, idf in engine.get_top_terms_by_idf(top_n=10, ascending=True):
            print(f"  {term:25s} IDF={idf:.3f}")

        print("\n--- Termes les plus discriminants (IDF élevé) ---")
        for term, idf in engine.get_top_terms_by_idf(top_n=10, ascending=False):
            print(f"  {term:25s} IDF={idf:.3f}")

        results = engine.rank(AMI_QUERY, top_n=10)
        print(f"\n--- Top 10 documents pour la requête de profil AmI ---")
        for r in results:
            print(f"  [{r.arxiv_id}] score={r.score:.4f}")
