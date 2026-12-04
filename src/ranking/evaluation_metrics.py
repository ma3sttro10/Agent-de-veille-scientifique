"""
evaluation_metrics.py

Métriques d'évaluation du ranking (section 4.5 du rapport) :
NDCG@k, MAP@k et intervalles de confiance par bootstrap.

Auteur : Omar Benihya — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP_ITERATIONS: int = 1000
DEFAULT_CONFIDENCE_LEVEL: float = 0.95
DEFAULT_RANDOM_SEED: int = 42


class EvaluationMetricsError(Exception):
    """Exception de base pour toute erreur liée au calcul des métriques d'évaluation."""


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Intervalle de confiance autour d'une valeur ponctuelle."""

    point_estimate: float
    lower_bound: float
    upper_bound: float
    confidence_level: float

    def __str__(self) -> str:
        return (
            f"{self.point_estimate:.4f} "
            f"[IC {self.confidence_level:.0%} : {self.lower_bound:.4f}"
            f"–{self.upper_bound:.4f}]"
        )


def dcg_at_k(relevance_scores: list[int], k: int) -> float:
    """
    Calcule le DCG@k pour une liste de scores de pertinence ordonnée.

    Raises
    ------
    EvaluationMetricsError
        Si k n'est pas strictement positif.
    """
    if k <= 0:
        raise EvaluationMetricsError("k doit être strictement positif.")

    truncated = relevance_scores[:k]
    return sum(
        (2**rel - 1) / math.log2(i + 2)  # i+2 car i est 0-indexé, rang = i+1
        for i, rel in enumerate(truncated)
    )


def ndcg_at_k(relevance_scores: list[int], k: int) -> float:
    """Calcule le NDCG@k. Retourne 0.0 si IDCG est nul."""
    actual_dcg = dcg_at_k(relevance_scores, k)

    ideal_order = sorted(relevance_scores, reverse=True)
    ideal_dcg = dcg_at_k(ideal_order, k)

    if ideal_dcg == 0.0:
        return 0.0

    return actual_dcg / ideal_dcg


def average_precision_at_k(
    relevance_scores: list[int], k: int, relevance_threshold: int = 1
) -> float:
    """
    Calcule l'Average Precision@k avec binarisation par seuil.

    Raises
    ------
    EvaluationMetricsError
        Si k n'est pas strictement positif.
    """
    if k <= 0:
        raise EvaluationMetricsError("k doit être strictement positif.")

    truncated = relevance_scores[:k]
    binary_relevance = [1 if rel >= relevance_threshold else 0 for rel in truncated]

    n_relevant = sum(binary_relevance)
    if n_relevant == 0:
        return 0.0

    precision_sum = 0.0
    n_relevant_seen = 0
    for i, rel in enumerate(binary_relevance, start=1):
        if rel == 1:
            n_relevant_seen += 1
            precision_sum += n_relevant_seen / i

    return precision_sum / n_relevant


def bootstrap_confidence_interval(
    relevance_scores: list[int],
    metric_fn,
    k: int,
    n_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> ConfidenceInterval:
    """
    Calcule un intervalle de confiance par bootstrap pour une métrique de ranking.

    Raises
    ------
    EvaluationMetricsError
        Si la liste de scores est vide ou n_iterations non positif.
    """
    if not relevance_scores:
        raise EvaluationMetricsError(
            "Impossible de calculer un intervalle de confiance sur une liste vide."
        )
    if n_iterations <= 0:
        raise EvaluationMetricsError("n_iterations doit être strictement positif.")

    rng = np.random.default_rng(random_seed)
    n = len(relevance_scores)

    point_estimate = metric_fn(relevance_scores, k)

    bootstrap_estimates = []
    for _ in range(n_iterations):
        sampled_indices = sorted(rng.integers(0, n, size=n))
        resampled = [relevance_scores[i] for i in sampled_indices]
        bootstrap_estimates.append(metric_fn(resampled, k))

    alpha = 1 - confidence_level
    lower_bound = float(np.percentile(bootstrap_estimates, 100 * alpha / 2))
    upper_bound = float(np.percentile(bootstrap_estimates, 100 * (1 - alpha / 2)))

    return ConfidenceInterval(
        point_estimate=point_estimate,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        confidence_level=confidence_level,
    )


def evaluate_ranking(
    arxiv_ids_ranked: list[str],
    relevance_judgments: dict[str, int],
    k: int = 15,
) -> dict[str, ConfidenceInterval]:
    """
    Évalue un classement selon NDCG@k et MAP@k avec intervalles de confiance.

    Raises
    ------
    EvaluationMetricsError
        Si le classement est vide.
    """
    if not arxiv_ids_ranked:
        raise EvaluationMetricsError("Le classement à évaluer est vide.")

    relevance_scores = [
        relevance_judgments.get(arxiv_id, 0) for arxiv_id in arxiv_ids_ranked
    ]

    return {
        "ndcg": bootstrap_confidence_interval(relevance_scores, ndcg_at_k, k),
        "map": bootstrap_confidence_interval(
            relevance_scores, average_precision_at_k, k
        ),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    perfect_ranking = [2, 2, 2, 1, 1, 1, 0, 0, 0, 0]
    print("--- Validation sur classement synthétique parfait ---")
    print(f"NDCG@10 (classement parfait) : {ndcg_at_k(perfect_ranking, 10):.4f}")
    print(f"MAP@10  (classement parfait) : {average_precision_at_k(perfect_ranking, 10):.4f}")

    worst_ranking = sorted(perfect_ranking)  # 0,0,0,0,1,1,1,2,2,2 (inversé)
    print(f"\nNDCG@10 (classement inversé) : {ndcg_at_k(worst_ranking, 10):.4f}")
    print(f"MAP@10  (classement inversé) : {average_precision_at_k(worst_ranking, 10):.4f}")

    ci = bootstrap_confidence_interval(perfect_ranking, ndcg_at_k, k=10)
    print(f"\nIntervalle de confiance NDCG@10 (classement parfait) : {ci}")
