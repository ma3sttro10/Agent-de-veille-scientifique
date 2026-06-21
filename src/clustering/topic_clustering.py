"""
topic_clustering.py

Détection de thèmes par clustering non-supervisé (section 5 du rapport) :
réduction de dimension UMAP puis clustering de densité HDBSCAN sur les
embeddings sémantiques du corpus.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import hdbscan
import numpy as np
import umap
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)

DEFAULT_UMAP_N_NEIGHBORS: int = 15
DEFAULT_UMAP_MIN_DIST_CLUSTERING: float = 0.0
DEFAULT_UMAP_MIN_DIST_VISUALIZATION: float = 0.3
DEFAULT_UMAP_N_COMPONENTS_CLUSTERING: int = 5
DEFAULT_UMAP_N_COMPONENTS_VISUALIZATION: int = 2
DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE: int = 5
DEFAULT_RANDOM_STATE: int = 42

NOISE_LABEL: int = -1  # convention HDBSCAN : -1 désigne le bruit


class TopicClusteringError(Exception):
    """Exception de base pour toute erreur liée au clustering thématique."""


@dataclass(frozen=True, slots=True)
class ClusteringResult:
    """Résultat du clustering thématique pour l'ensemble du corpus."""

    arxiv_ids: list[str]
    labels: np.ndarray
    probabilities: np.ndarray
    coordinates_2d: np.ndarray

    @property
    def n_clusters(self) -> int:
        """Nombre de clusters détectés (hors bruit)."""
        unique_labels = set(self.labels.tolist())
        unique_labels.discard(NOISE_LABEL)
        return len(unique_labels)

    @property
    def n_noise_points(self) -> int:
        """Nombre de documents classés comme bruit (non assignés à un cluster)."""
        return int(np.sum(self.labels == NOISE_LABEL))

    @property
    def noise_ratio(self) -> float:
        """Proportion de documents classés comme bruit."""
        if len(self.labels) == 0:
            return 0.0
        return self.n_noise_points / len(self.labels)


def load_document_embeddings(
    db_path: str | Path, model_name: str = "all-MiniLM-L6-v2"
) -> tuple[list[str], np.ndarray]:
    """
    Charge le corpus et calcule les embeddings sémantiques pour le clustering.

    Raises
    ------
    TopicClusteringError
        Si le chargement ou le calcul des embeddings échoue.
    """
    from src.ranking.embedding_ranking import (
        EmbeddingRankingEngine,
        EmbeddingRankingError,
    )
    from src.ranking.embedding_ranking import load_corpus as load_corpus_embed

    try:
        corpus = load_corpus_embed(db_path)
        engine = EmbeddingRankingEngine(model_name=model_name)
        engine.fit(corpus)
    except EmbeddingRankingError as exc:
        raise TopicClusteringError(
            f"Échec du calcul des embeddings pour le clustering : {exc}"
        ) from exc

    if not engine.document_ids:  # garde-fou théorique
        raise TopicClusteringError("Embeddings non disponibles après entraînement.")

    return engine.document_ids, engine.document_embeddings


def run_topic_clustering(
    arxiv_ids: list[str],
    embeddings: np.ndarray,
    umap_n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    umap_n_components_clustering: int = DEFAULT_UMAP_N_COMPONENTS_CLUSTERING,
    hdbscan_min_cluster_size: int = DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ClusteringResult:
    """
    Exécute le pipeline de clustering thématique : UMAP puis HDBSCAN.

    Deux projections UMAP distinctes : une basse dimension pour le clustering
    (min_dist=0) et une projection 2D pour la visualisation.

    Raises
    ------
    TopicClusteringError
        Si le corpus est trop petit ou si une étape du pipeline échoue.
    """
    n_documents = len(arxiv_ids)
    if n_documents != embeddings.shape[0]:
        raise TopicClusteringError(
            f"Incohérence : {n_documents} arxiv_ids pour "
            f"{embeddings.shape[0]} vecteurs d'embeddings."
        )
    if n_documents < hdbscan_min_cluster_size * 2:
        raise TopicClusteringError(
            f"Corpus trop petit ({n_documents} documents) pour un clustering "
            f"significatif avec min_cluster_size={hdbscan_min_cluster_size}."
        )

    try:
        reducer_clustering = umap.UMAP(
            n_neighbors=umap_n_neighbors,
            min_dist=DEFAULT_UMAP_MIN_DIST_CLUSTERING,
            n_components=umap_n_components_clustering,
            random_state=random_state,
        )
        embeddings_reduced = reducer_clustering.fit_transform(embeddings)
    except Exception as exc:
        raise TopicClusteringError(
            f"Échec de la réduction de dimension UMAP (clustering) : {exc}"
        ) from exc

    try:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=hdbscan_min_cluster_size,
            metric="euclidean",
            prediction_data=False,
        )
        labels = clusterer.fit_predict(embeddings_reduced)
        probabilities = clusterer.probabilities_
    except Exception as exc:
        raise TopicClusteringError(f"Échec du clustering HDBSCAN : {exc}") from exc

    try:
        reducer_viz = umap.UMAP(
            n_neighbors=umap_n_neighbors,
            min_dist=DEFAULT_UMAP_MIN_DIST_VISUALIZATION,
            n_components=DEFAULT_UMAP_N_COMPONENTS_VISUALIZATION,
            random_state=random_state,
        )
        coordinates_2d = reducer_viz.fit_transform(embeddings)
    except Exception as exc:
        raise TopicClusteringError(
            f"Échec de la réduction de dimension UMAP (visualisation) : {exc}"
        ) from exc

    logger.info(
        "Clustering terminé : %d documents, %d clusters détectés, "
        "%d points de bruit (%.1f%%).",
        n_documents,
        len(set(labels.tolist()) - {NOISE_LABEL}),
        int(np.sum(labels == NOISE_LABEL)),
        100 * np.mean(labels == NOISE_LABEL),
    )

    return ClusteringResult(
        arxiv_ids=arxiv_ids,
        labels=labels,
        probabilities=probabilities,
        coordinates_2d=coordinates_2d,
    )


def compute_silhouette(result: ClusteringResult, embeddings: np.ndarray) -> float:
    """
    Calcule le silhouette score sur les documents assignés à un cluster
    (les points de bruit sont exclus).

    Retourne float('nan') si moins de deux clusters distincts ont été détectés.

    Raises
    ------
    TopicClusteringError
        Si tous les points sont classés comme bruit.
    """
    mask = result.labels != NOISE_LABEL
    if mask.sum() == 0:
        raise TopicClusteringError(
            "Impossible de calculer le silhouette score : tous les "
            "documents sont classés comme bruit."
        )

    n_distinct_clusters = len(set(result.labels[mask].tolist()))
    if n_distinct_clusters < 2:
        logger.warning(
            "Silhouette score non défini : un seul cluster détecté (hors bruit)."
        )
        return float("nan")

    return float(silhouette_score(embeddings[mask], result.labels[mask]))


def compute_dbcv(result: ClusteringResult, embeddings: np.ndarray) -> float:
    """
    Calcule le DBCV (Density-Based Clustering Validation) via
    hdbscan.validity.validity_index, adapté aux clusters de densité variable.

    Raises
    ------
    TopicClusteringError
        Si le calcul échoue.
    """
    try:
        from hdbscan.validity import validity_index
    except ImportError as exc:
        raise TopicClusteringError(
            "Le sous-module hdbscan.validity est requis pour calculer le "
            f"DBCV : {exc}"
        ) from exc

    try:
        score = validity_index(
            embeddings.astype(np.float64), result.labels, metric="euclidean"
        )
    except Exception as exc:
        raise TopicClusteringError(f"Échec du calcul du DBCV : {exc}") from exc

    return float(score)


def persist_topics_to_database(
    result: ClusteringResult, db_path: str | Path, method_label: str
) -> None:
    """
    Persiste les clusters détectés dans les tables `topics` et
    `publication_topics` du schéma relationnel (section 2.2), en excluant les
    points de bruit (label -1) qui ne sont rattachés à aucun thème.

    Raises
    ------
    TopicClusteringError
        Si la base est introuvable ou l'insertion échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise TopicClusteringError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA foreign_keys = ON;")

        cluster_to_topic_id: dict[int, int] = {}
        for label in sorted(set(result.labels.tolist()) - {NOISE_LABEL}):
            cursor = connection.execute(
                "INSERT INTO topics (label, method) VALUES (?, ?)",
                (f"Cluster {label}", method_label),
            )
            cluster_to_topic_id[label] = cursor.lastrowid

        for arxiv_id, label, probability in zip(
            result.arxiv_ids, result.labels, result.probabilities
        ):
            if label == NOISE_LABEL:
                continue
            connection.execute(
                """
                INSERT OR IGNORE INTO publication_topics
                    (arxiv_id, topic_id, assignment_score)
                VALUES (?, ?, ?)
                """,
                (arxiv_id, cluster_to_topic_id[label], float(probability)),
            )

        connection.commit()
        connection.close()
    except sqlite3.Error as exc:
        raise TopicClusteringError(
            f"Échec de la persistance des thèmes en base : {exc}"
        ) from exc

    logger.info(
        "%d thèmes persistés, %d publications assignées.",
        len(cluster_to_topic_id),
        sum(1 for label in result.labels if label != NOISE_LABEL),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    try:
        arxiv_ids, embeddings = load_document_embeddings(DB_PATH)
    except TopicClusteringError as error:
        logger.error("Échec du chargement des embeddings : %s", error)
    else:
        print(f"Embeddings chargés : {len(arxiv_ids)} documents.")

        result = run_topic_clustering(arxiv_ids, embeddings)

        print(f"\nClusters détectés : {result.n_clusters}")
        print(f"Points de bruit : {result.n_noise_points} ({result.noise_ratio:.1%})")

        silhouette = compute_silhouette(result, embeddings)
        print(f"Silhouette score (hors bruit) : {silhouette:.4f}")

        try:
            dbcv = compute_dbcv(result, embeddings)
            print(f"DBCV (avec bruit, adapté à HDBSCAN) : {dbcv:.4f}")
        except TopicClusteringError as error:
            logger.error("Échec du calcul du DBCV : %s", error)

        persist_topics_to_database(result, DB_PATH, method_label="UMAP+HDBSCAN")