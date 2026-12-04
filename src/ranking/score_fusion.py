"""
score_fusion.py

Fusion des classements lexical et sémantique (section 4.4 du rapport).

Deux stratégies : fusion pondérée par score normalisé (min-max) et
Reciprocal Rank Fusion (RRF).

Auteur : Omar Benihya & BEL-KHSIRY YASSINE — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEFAULT_RRF_K: int = 60
DEFAULT_ALPHA: float = 0.5  # poids égal lexical/sémantique par défaut


class ScoreFusionError(Exception):
    """Exception de base pour toute erreur liée à la fusion de score."""


@dataclass(frozen=True, slots=True)
class RankedDocument:
    """Document avec son score de pertinence selon une méthode donnée."""

    arxiv_id: str
    score: float


def _min_max_normalize(
    ranked_documents: list[RankedDocument],
) -> dict[str, float]:
    """
    Normalise les scores d'une liste de documents classés sur [0, 1] par
    min-max scaling.

    Returns
    -------
    dict[str, float]
        Association arxiv_id -> score normalisé.

    Raises
    ------
    ScoreFusionError
        Si la liste est vide.
    """
    if not ranked_documents:
        raise ScoreFusionError("Impossible de normaliser une liste vide.")

    scores = [doc.score for doc in ranked_documents]
    min_score, max_score = min(scores), max(scores)
    score_range = max_score - min_score

    if score_range == 0:
        # Tous les documents ont le même score : normalisation neutre.
        return {doc.arxiv_id: 0.5 for doc in ranked_documents}

    return {
        doc.arxiv_id: (doc.score - min_score) / score_range
        for doc in ranked_documents
    }


def weighted_score_fusion(
    lexical_ranking: list[RankedDocument],
    semantic_ranking: list[RankedDocument],
    alpha: float = DEFAULT_ALPHA,
) -> list[RankedDocument]:
    """
    Fusionne deux classements par combinaison pondérée (min-max scaling).

    Raises
    ------
    ScoreFusionError
        Si alpha est hors de [0,1] ou si les classements ne couvrent pas
        le même ensemble de documents.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ScoreFusionError("alpha doit être compris entre 0 et 1.")

    lexical_ids = {doc.arxiv_id for doc in lexical_ranking}
    semantic_ids = {doc.arxiv_id for doc in semantic_ranking}
    if lexical_ids != semantic_ids:
        raise ScoreFusionError(
            "Les deux classements doivent porter exactement sur le même "
            "ensemble de documents pour être fusionnés. "
            f"Différence : {lexical_ids.symmetric_difference(semantic_ids)}"
        )

    lexical_normalized = _min_max_normalize(lexical_ranking)
    semantic_normalized = _min_max_normalize(semantic_ranking)

    fused = [
        RankedDocument(
            arxiv_id=arxiv_id,
            score=alpha * lexical_normalized[arxiv_id]
            + (1 - alpha) * semantic_normalized[arxiv_id],
        )
        for arxiv_id in lexical_ids
    ]

    return sorted(fused, key=lambda doc: doc.score, reverse=True)


def reciprocal_rank_fusion(
    lexical_ranking: list[RankedDocument],
    semantic_ranking: list[RankedDocument],
    k: int = DEFAULT_RRF_K,
) -> list[RankedDocument]:
    """
    Fusionne deux classements par Reciprocal Rank Fusion (RRF).

    Raises
    ------
    ScoreFusionError
        Si k n'est pas strictement positif ou si les classements ne couvrent
        pas le même ensemble de documents.
    """
    if k <= 0:
        raise ScoreFusionError("k doit être strictement positif.")

    lexical_ids = {doc.arxiv_id for doc in lexical_ranking}
    semantic_ids = {doc.arxiv_id for doc in semantic_ranking}
    if lexical_ids != semantic_ids:
        raise ScoreFusionError(
            "Les deux classements doivent porter exactement sur le même "
            "ensemble de documents pour être fusionnés. "
            f"Différence : {lexical_ids.symmetric_difference(semantic_ids)}"
        )

    lexical_rank = {
        doc.arxiv_id: rank for rank, doc in enumerate(lexical_ranking, start=1)
    }
    semantic_rank = {
        doc.arxiv_id: rank for rank, doc in enumerate(semantic_ranking, start=1)
    }

    fused = [
        RankedDocument(
            arxiv_id=arxiv_id,
            score=1.0 / (k + lexical_rank[arxiv_id])
            + 1.0 / (k + semantic_rank[arxiv_id]),
        )
        for arxiv_id in lexical_ids
    ]

    return sorted(fused, key=lambda doc: doc.score, reverse=True)


if __name__ == "__main__":
    import sqlite3
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"

    AMI_QUERY = (
        "ambient intelligence smart home elderly assisted living context-aware "
        "sensor activity recognition wearable healthcare"
    )

    from src.ranking.bm25_ranking import Bm25RankingEngine
    from src.ranking.bm25_ranking import load_corpus as load_corpus_bm25
    from src.ranking.embedding_ranking import EmbeddingRankingEngine
    from src.ranking.embedding_ranking import load_corpus as load_corpus_embed

    corpus_bm25 = load_corpus_bm25(DB_PATH)
    bm25_engine = Bm25RankingEngine()
    bm25_engine.fit(corpus_bm25)
    bm25_results = bm25_engine.rank(AMI_QUERY)
    bm25_ranking = [RankedDocument(r.arxiv_id, r.score) for r in bm25_results]

    corpus_embed = load_corpus_embed(DB_PATH)
    embed_engine = EmbeddingRankingEngine()
    embed_engine.fit(corpus_embed)
    embed_results = embed_engine.rank(AMI_QUERY)
    embed_ranking = [RankedDocument(r.arxiv_id, r.score) for r in embed_results]

    fusion_weighted = weighted_score_fusion(bm25_ranking, embed_ranking, alpha=0.5)
    fusion_rrf = reciprocal_rank_fusion(bm25_ranking, embed_ranking)

    print("\n--- Top 10 : Fusion pondérée (alpha=0.5) ---")
    for doc in fusion_weighted[:10]:
        print(f"  [{doc.arxiv_id}] score={doc.score:.4f}")

    print("\n--- Top 10 : Reciprocal Rank Fusion (k=60) ---")
    for doc in fusion_rrf[:10]:
        print(f"  [{doc.arxiv_id}] score={doc.score:.4f}")

    db_path = Path(DB_PATH)
    if db_path.exists():
        connection = sqlite3.connect(db_path)
        try:
            relevance = dict(
                connection.execute(
                    "SELECT arxiv_id, relevance_score FROM relevance_judgments"
                ).fetchall()
            )
        except sqlite3.OperationalError:
            relevance = {}
        connection.close()

        if relevance:
            for label, ranking in [
                ("Fusion pondérée", fusion_weighted),
                ("RRF", fusion_rrf),
            ]:
                top15 = [relevance.get(d.arxiv_id, 0) for d in ranking[:15]]
                all_rel = list(relevance.values())
                print(
                    f"\n{label} -- pertinence moyenne top 15 : "
                    f"{sum(top15)/len(top15):.2f} "
                    f"(corpus entier : {sum(all_rel)/len(all_rel):.2f})"
                )
