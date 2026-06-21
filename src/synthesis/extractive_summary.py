"""
extractive_summary.py

Résumé extractif mono-document par TextRank/PageRank (section 6.1 du rapport).

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

DEFAULT_DAMPING_FACTOR: float = 0.85  # valeur standard PageRank/TextRank
DEFAULT_MAX_SENTENCES: int = 3

SENTENCE_SPLIT_PATTERN: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+")


class ExtractiveSummaryError(Exception):
    """Exception de base pour toute erreur liée au résumé extractif."""


@dataclass(frozen=True, slots=True)
class ExtractiveSummary:
    """Résultat du résumé extractif pour un document."""

    arxiv_id: str
    selected_sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        """Concatène les phrases sélectionnées en un résumé continu."""
        return " ".join(self.selected_sentences)


def split_into_sentences(text: str) -> list[str]:
    """
    Découpe un texte en phrases sur la ponctuation forte.

    Raises
    ------
    ExtractiveSummaryError
        Si le texte ne contient aucune phrase identifiable.
    """
    sentences = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(text) if s.strip()]
    if not sentences:
        raise ExtractiveSummaryError(
            "Aucune phrase identifiable dans le texte fourni."
        )
    return sentences


class TextRankSummarizer:
    """
    Résumeur extractif fondé sur TextRank et similarité sémantique entre phrases.

    Exemple
    -------
    >>> summarizer = TextRankSummarizer(embedding_model)
    >>> summary = summarizer.summarize("art123", abstract_text, max_sentences=3)
    """

    def __init__(self, embedding_model) -> None:
        self._model = embedding_model

    def summarize(
        self,
        arxiv_id: str,
        text: str,
        max_sentences: int = DEFAULT_MAX_SENTENCES,
        damping_factor: float = DEFAULT_DAMPING_FACTOR,
    ) -> ExtractiveSummary:
        """
        Calcule le résumé extractif d'un document par TextRank.

        Parameters
        ----------
        arxiv_id : str
            Identifiant du document, conservé pour traçabilité.
        text : str
            Texte source à résumer (typiquement le résumé/abstract original).
        max_sentences : int, default 3
            Nombre maximal de phrases à sélectionner.
        damping_factor : float, default 0.85
            Facteur d'amortissement de l'algorithme PageRank sous-jacent.

        Returns
        -------
        ExtractiveSummary
            Phrases sélectionnées, réordonnées par position d'apparition
            dans le texte source.

        Raises
        ------
        ExtractiveSummaryError
            Si le texte est vide ou ne contient pas assez de phrases.
        """
        if not text.strip():
            raise ExtractiveSummaryError("Le texte à résumer est vide.")

        sentences = split_into_sentences(text)

        if len(sentences) <= max_sentences:
            # Pas besoin de résumer si le texte est déjà suffisamment court.
            return ExtractiveSummary(
                arxiv_id=arxiv_id, selected_sentences=tuple(sentences)
            )

        try:
            sentence_embeddings = self._model.encode(
                sentences, show_progress_bar=False, convert_to_numpy=True
            )
        except Exception as exc:
            raise ExtractiveSummaryError(
                f"Échec de l'encodage des phrases : {exc}"
            ) from exc

        similarity_matrix = cosine_similarity(sentence_embeddings)
        np.fill_diagonal(similarity_matrix, 0.0)
        # PageRank requiert des poids non négatifs ; on clamp les valeurs négatives.
        similarity_matrix = np.clip(similarity_matrix, a_min=0.0, a_max=None)

        graph = nx.from_numpy_array(similarity_matrix)
        try:
            scores = nx.pagerank(graph, alpha=damping_factor)
        except nx.PowerIterationFailedConvergence:
            logger.warning(
                "Échec de convergence de TextRank pour le document %s ; "
                "repli sur une sélection par ordre d'apparition.",
                arxiv_id,
            )
            selected = tuple(sentences[:max_sentences])
            return ExtractiveSummary(arxiv_id=arxiv_id, selected_sentences=selected)

        top_indices = sorted(
            scores, key=lambda i: scores[i], reverse=True
        )[:max_sentences]
        # Reordonnancement par position d'origine pour préserver la
        # cohérence narrative du résumé (et non par score décroissant).
        top_indices_ordered = sorted(top_indices)  # ordre d'apparition dans le texte
        selected = tuple(sentences[i] for i in top_indices_ordered)
        return ExtractiveSummary(arxiv_id=arxiv_id, selected_sentences=selected)


if __name__ == "__main__":
    import sqlite3

    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    from src.ranking.embedding_ranking import EmbeddingRankingEngine

    connection = sqlite3.connect(DB_PATH)
    row = connection.execute(
        "SELECT arxiv_id, title, abstract FROM publications "
        "JOIN relevance_judgments USING(arxiv_id) "
        "WHERE relevance_score = 2 LIMIT 1"
    ).fetchone()
    connection.close()

    if row is None:
        print("Aucun document de pertinence forte trouvé en base.")
    else:
        arxiv_id, title, abstract = row
        print(f"Document test : [{arxiv_id}] {title}\n")
        print(f"Résumé original ({len(abstract)} caractères) :\n{abstract}\n")

        engine = EmbeddingRankingEngine()
        summarizer = TextRankSummarizer(embedding_model=engine.raw_model)

        summary = summarizer.summarize(arxiv_id, abstract, max_sentences=2)
        print(f"Résumé extractif (2 phrases) :\n{summary.text}")