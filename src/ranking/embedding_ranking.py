"""
embedding_ranking.py

Moteur de ranking sémantique par embeddings de phrases (section 4.3 du rapport).

Modèle : sentence-transformers/all-MiniLM-L6-v2 (dimension 384).

Auteur : Omar Benihya & BEL-KHSIRY YASSINE — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME: str = "all-MiniLM-L6-v2"


class EmbeddingRankingError(Exception):
    """Exception de base pour toute erreur liée au moteur de ranking sémantique."""


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """Résultat de ranking pour un document : identifiant et score de pertinence."""

    arxiv_id: str
    score: float


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """Document minimal du corpus pour le calcul d'embeddings."""

    arxiv_id: str
    text: str  # titre + résumé concaténés


def load_corpus(db_path: str | Path) -> list[CorpusDocument]:
    """
    Charge le corpus depuis la base SQL (titre + résumé concaténés par document).

    Raises
    ------
    EmbeddingRankingError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise EmbeddingRankingError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT arxiv_id, title, abstract FROM publications"
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise EmbeddingRankingError(f"Échec de la requête SQL : {exc}") from exc

    return [
        CorpusDocument(arxiv_id=row[0], text=f"{row[1]} {row[2]}")
        for row in rows
    ]


class EmbeddingRankingEngine:
    """
    Moteur de ranking sémantique par embeddings de phrases et similarité cosinus.

    Exemple
    -------
    >>> engine = EmbeddingRankingEngine()
    >>> engine.fit(corpus)
    >>> results = engine.rank("ambient intelligence smart home elderly care")
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:  # le chargement peut échouer de multiples façons
            # (réseau, cache HuggingFace, nom de modèle invalide)
            raise EmbeddingRankingError(
                f"Échec du chargement du modèle '{model_name}' : {exc}"
            ) from exc

        self._model_name = model_name
        self._document_ids: list[str] = []
        self._document_embeddings: np.ndarray | None = None
        self._is_fitted: bool = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    @property
    def raw_model(self):
        """Accès au modèle SentenceTransformer sous-jacent."""
        return self._model

    @property
    def document_embeddings(self) -> np.ndarray:
        """
        Matrice des embeddings du corpus (n_documents × dimension).

        Raises
        ------
        EmbeddingRankingError
            Si le moteur n'a pas été entraîné.
        """
        if not self._is_fitted or self._document_embeddings is None:
            raise EmbeddingRankingError(
                "Le moteur doit être entraîné via fit() avant cet accès."
            )
        return self._document_embeddings

    @property
    def document_ids(self) -> list[str]:
        """Identifiants des documents indexés, alignés avec document_embeddings."""
        return self._document_ids

    def fit(self, corpus: list[CorpusDocument]) -> None:
        """
        Encode l'ensemble du corpus en embeddings et les conserve en mémoire
        pour les comparaisons ultérieures.

        Raises
        ------
        EmbeddingRankingError
            Si le corpus est vide ou si l'encodage échoue.
        """
        if not corpus:
            raise EmbeddingRankingError("Impossible d'encoder un corpus vide.")

        self._document_ids = [doc.arxiv_id for doc in corpus]
        texts = [doc.text for doc in corpus]

        try:
            self._document_embeddings = self._model.encode(
                texts, show_progress_bar=False, convert_to_numpy=True
            )
        except Exception as exc:
            raise EmbeddingRankingError(
                f"Échec de l'encodage du corpus : {exc}"
            ) from exc

        self._is_fitted = True
        logger.info(
            "Moteur d'embeddings entraîné : %d documents encodés en dimension %d "
            "(modèle %s).",
            len(corpus), self.embedding_dimension, self._model_name,
        )

    def rank(self, query: str, top_n: int | None = None) -> list[RankedDocument]:
        """
        Classe le corpus par similarité cosinus avec l'embedding de la requête.

        Raises
        ------
        EmbeddingRankingError
            Si le moteur n'a pas été entraîné ou si la requête est vide.
        """
        if not self._is_fitted or self._document_embeddings is None:
            raise EmbeddingRankingError(
                "Le moteur doit être entraîné via fit() avant tout appel à rank()."
            )
        if not query.strip():
            raise EmbeddingRankingError("La requête ne peut pas être vide.")

        try:
            query_embedding = self._model.encode(
                [query], show_progress_bar=False, convert_to_numpy=True
            )
        except Exception as exc:
            raise EmbeddingRankingError(
                f"Échec de l'encodage de la requête : {exc}"
            ) from exc

        similarities = cosine_similarity(query_embedding, self._document_embeddings)[0]

        ranked_indices = np.argsort(similarities)[::-1]
        if top_n is not None:
            ranked_indices = ranked_indices[:top_n]

        return [
            RankedDocument(
                arxiv_id=self._document_ids[i], score=float(similarities[i])
            )
            for i in ranked_indices
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    AMI_QUERY = (
        "ambient intelligence smart home elderly assisted living context-aware "
        "sensor activity recognition wearable healthcare"
    )

    try:
        corpus = load_corpus(DB_PATH)
    except EmbeddingRankingError as error:
        logger.error("Échec du chargement du corpus : %s", error)
    else:
        print(f"Corpus chargé : {len(corpus)} documents.")

        try:
            engine = EmbeddingRankingEngine()
        except EmbeddingRankingError as error:
            logger.error("Échec de l'initialisation du moteur : %s", error)
        else:
            engine.fit(corpus)

            results = engine.rank(AMI_QUERY, top_n=10)
            print(
                f"\n--- Top 10 documents (embeddings, modèle={engine.model_name}, "
                f"dim={engine.embedding_dimension}) ---"
            )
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
                top15_relevance = [
                    relevance.get(r.arxiv_id, 0) for r in all_results[:15]
                ]
                all_relevance = list(relevance.values())
                print(
                    f"\nPertinence moyenne TOP 15 embeddings : "
                    f"{sum(top15_relevance) / len(top15_relevance):.2f}"
                )
                print(
                    f"Pertinence moyenne corpus entier      : "
                    f"{sum(all_relevance) / len(all_relevance):.2f}"
                )