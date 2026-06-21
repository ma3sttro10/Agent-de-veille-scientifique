"""
run_full_evaluation.py

Orchestration finale du protocole d'évaluation (section 4.5 du rapport) :
applique NDCG@15 et MAP@15, avec intervalles de confiance par bootstrap, aux
quatre stratégies de ranking développées dans le chapitre 4 (TF-IDF, BM25,
Embeddings, Fusion pondérée, RRF), pour produire le tableau de résultats
comparé constituant le livrable "Moteur de ranking comparé".

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import sqlite3

logger = logging.getLogger(__name__)

DB_PATH = "data/processed/veille.db"

AMI_QUERY = (
    "ambient intelligence smart home elderly assisted living context-aware "
    "sensor activity recognition wearable healthcare"
)

K = 15


def main() -> None:
    from src.ranking.bm25_ranking import Bm25RankingEngine
    from src.ranking.bm25_ranking import load_corpus as load_corpus_bm25
    from src.ranking.embedding_ranking import EmbeddingRankingEngine
    from src.ranking.embedding_ranking import load_corpus as load_corpus_embed
    from src.ranking.evaluation_metrics import evaluate_ranking
    from src.ranking.score_fusion import (
        RankedDocument,
        reciprocal_rank_fusion,
        weighted_score_fusion,
    )
    from src.ranking.tfidf_ranking import TfidfRankingEngine
    from src.ranking.tfidf_ranking import load_corpus as load_corpus_tfidf

    connection = sqlite3.connect(DB_PATH)
    relevance_judgments = dict(
        connection.execute(
            "SELECT arxiv_id, relevance_score FROM relevance_judgments"
        ).fetchall()
    )
    connection.close()

    if not relevance_judgments:
        logger.error(
            "Aucun jugement de pertinence trouvé en base. "
            "Exécuter src.database.finalize_relevance_judgments au préalable."
        )
        return

    print(f"Jugements de pertinence chargés : {len(relevance_judgments)} documents.\n")

    corpus_tfidf = load_corpus_tfidf(DB_PATH)
    tfidf_engine = TfidfRankingEngine()
    tfidf_engine.fit(corpus_tfidf)
    tfidf_results = tfidf_engine.rank(AMI_QUERY)
    tfidf_ids = [r.arxiv_id for r in tfidf_results]

    corpus_bm25 = load_corpus_bm25(DB_PATH)
    bm25_engine = Bm25RankingEngine()
    bm25_engine.fit(corpus_bm25)
    bm25_results = bm25_engine.rank(AMI_QUERY)
    bm25_ids = [r.arxiv_id for r in bm25_results]
    bm25_ranked = [RankedDocument(r.arxiv_id, r.score) for r in bm25_results]

    corpus_embed = load_corpus_embed(DB_PATH)
    embed_engine = EmbeddingRankingEngine()
    embed_engine.fit(corpus_embed)
    embed_results = embed_engine.rank(AMI_QUERY)
    embed_ids = [r.arxiv_id for r in embed_results]
    embed_ranked = [RankedDocument(r.arxiv_id, r.score) for r in embed_results]

    fusion_weighted = weighted_score_fusion(bm25_ranked, embed_ranked, alpha=0.5)
    fusion_weighted_ids = [d.arxiv_id for d in fusion_weighted]

    fusion_rrf = reciprocal_rank_fusion(bm25_ranked, embed_ranked)
    fusion_rrf_ids = [d.arxiv_id for d in fusion_rrf]
    strategies = {
        "TF-IDF": tfidf_ids,
        "BM25": bm25_ids,
        "Embeddings": embed_ids,
        "Fusion pondérée": fusion_weighted_ids,
        "RRF": fusion_rrf_ids,
    }

    print(f"{'Stratégie':<20} {'NDCG@15':<30} {'MAP@15':<30}")
    print("-" * 80)
    for name, ranked_ids in strategies.items():
        results = evaluate_ranking(ranked_ids, relevance_judgments, k=K)
        print(f"{name:<20} {str(results['ndcg']):<30} {str(results['map']):<30}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # silencieux sauf erreurs
    main()