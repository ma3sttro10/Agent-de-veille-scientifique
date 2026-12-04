"""
app.py

Interface Streamlit de l'agent de veille scientifique avec citations verifiees.
S'appuie sur les modules existants du projet (ranking, synthese, grounding).

Lancement (depuis la racine du repo, pour que les imports `src...` marchent) :
    pip install streamlit
    streamlit run app.py

Deux modes :
  - "LLM local (Mistral-7B)" : synthese reelle via src.synthesis.llm_synthesis
    (necessite un GPU, torch + transformers).
  - "Demo (sans GPU)" : montre la boucle de grounding sur un exemple fabrique,
    pour capturer la trace failure / revision / completion sans charger le 7B.

Auteur : Omar Benihya
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import streamlit as st

# --- Modules du projet ---
from src.ranking.bm25_ranking import Bm25RankingEngine
from src.ranking.bm25_ranking import load_corpus as load_corpus_bm25
from src.ranking.embedding_ranking import EmbeddingRankingEngine
from src.ranking.embedding_ranking import load_corpus as load_corpus_embed
from src.ranking.score_fusion import (
    RankedDocument,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from src.synthesis.citation_grounding import (
    strip_hallucinated_citations,
    verify_grounding,
)
from src.synthesis.extractive_summary import TextRankSummarizer

DB_PATH = "data/processed/veille.db"
DEFAULT_QUERY = (
    "ambient intelligence smart home elderly assisted living context-aware "
    "sensor activity recognition wearable healthcare"
)
TOP_K_SYNTHESIS = 5  # nombre de documents envoyes a la synthese


# ----------------------------------------------------------------------------
# Chargement (mis en cache pour ne pas tout recharger a chaque interaction)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Indexation du corpus (ranking)...")
def load_engines():
    """Charge le corpus et indexe BM25 + embeddings une seule fois."""
    corpus_bm25 = load_corpus_bm25(DB_PATH)
    bm25 = Bm25RankingEngine()
    bm25.fit(corpus_bm25)

    corpus_embed = load_corpus_embed(DB_PATH)
    embed = EmbeddingRankingEngine()
    embed.fit(corpus_embed)

    return bm25, embed


@st.cache_data(show_spinner=False)
def load_metadata() -> dict[str, tuple[str, str]]:
    """arxiv_id -> (titre, resume) pour l'affichage."""
    connection = sqlite3.connect(DB_PATH)
    rows = connection.execute(
        "SELECT arxiv_id, title, abstract FROM publications"
    ).fetchall()
    connection.close()
    return {row[0]: (row[1], row[2]) for row in rows}


@st.cache_resource(show_spinner="Chargement de Mistral-7B (GPU requis)...")
def load_llm():
    """Charge le LLM local. Peut echouer sans GPU / sans transformers."""
    from src.synthesis.llm_synthesis import LocalLlmSynthesizer

    return LocalLlmSynthesizer()


# ----------------------------------------------------------------------------
# Logique de ranking (fusion)
# ----------------------------------------------------------------------------
def rank_fusion(bm25, embed, query: str, method: str):
    """Retourne le classement fusionne (liste de RankedDocument)."""
    bm25_ranked = [RankedDocument(r.arxiv_id, r.score) for r in bm25.rank(query)]
    embed_ranked = [RankedDocument(r.arxiv_id, r.score) for r in embed.rank(query)]

    if method == "Fusion RRF":
        return reciprocal_rank_fusion(bm25_ranked, embed_ranked)
    if method == "Fusion ponderee":
        return weighted_score_fusion(bm25_ranked, embed_ranked, alpha=0.5)
    if method == "BM25 seul":
        return bm25_ranked
    return embed_ranked  # "Embeddings seuls"


# ----------------------------------------------------------------------------
# Exemple fabrique pour le mode demo (montre une hallucination [DOC_7])
# ----------------------------------------------------------------------------
DEMO_PROVIDED_IDS = [1, 2, 3, 4, 5]
DEMO_GENERATED_TEXT = (
    "Plusieurs travaux recents portent sur la reconnaissance d'activite dans "
    "des environnements connectes [DOC_1], en s'appuyant sur des capteurs "
    "portables [DOC_2]. La surveillance de la sante des personnes agees est un "
    "axe majeur [DOC_3], de meme que les approches sensibles au contexte [DOC_4]. "
    "Une tendance emergente combine apprentissage profond et donnees multimodales "
    "[DOC_5]. Une etude fondatrice anterieure [DOC_7] a pose les bases theoriques "
    "du domaine."
)


# ----------------------------------------------------------------------------
# Affichage de la trace de grounding (coeur de la demo)
# ----------------------------------------------------------------------------
def render_grounding_trace(generated_text: str, provided_ids: list[int]):
    """Affiche la boucle generate -> check -> failure -> revision -> completion."""
    st.subheader("Boucle de verification (citation grounding)")

    t0 = time.perf_counter()
    report = verify_grounding(generated_text, provided_ids)
    cleaned = strip_hallucinated_citations(generated_text, provided_ids)
    grounding_latency = time.perf_counter() - t0

    c1, c2, c3 = st.columns(3)
    c1.metric("Citations emises", report.total_citations)
    c2.metric("Citations hallucinees", len(report.hallucinated_citation_ids))
    c3.metric("Taux d'hallucination", f"{report.hallucination_rate:.0%}")

    all_cited = sorted(set(report.valid_citation_ids) | set(report.hallucinated_citation_ids))
    st.markdown("**Trace de la boucle :**")
    st.markdown(
        f"1. **GENERATE** : le LLM a cite {all_cited}\n"
        f"2. **CHECK** : documents reellement fournis = {sorted(provided_ids)}\n"
        f"3. **FAILURE** : citations inventees = "
        f"{list(report.hallucinated_citation_ids) or 'aucune'}\n"
        f"4. **REVISION** : neutralisation des citations non verifiees\n"
        f"5. **COMPLETION** : nouveau taux d'hallucination = 0%"
    )

    if report.is_fully_grounded:
        st.success("Sortie initiale : 0% d'hallucination (100% ancree).")
    else:
        st.error(
            f"Hallucination detectee : {list(report.hallucinated_citation_ids)} "
            f"(cite(s) mais absent(s) des sources). Correction appliquee ci-dessous."
        )

    st.markdown("**Texte initial (brut) :**")
    st.write(generated_text)
    st.markdown("**Texte apres correction (garanti ancre) :**")
    st.info(cleaned)

    st.caption(f"Latence de la passe de grounding : {grounding_latency*1000:.1f} ms")
    return report


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Veille scientifique a citations verifiees", layout="wide")
    st.title("Agent de Veille Scientifique avec Citations Verifiees")
    st.caption("RAG sur arXiv (Intelligence Ambiante x ML) | Mistral-7B local | anti-hallucination")

    if not Path(DB_PATH).exists():
        st.error(f"Base introuvable : {DB_PATH}. Lance le pipeline de collecte d'abord.")
        return

    with st.sidebar:
        st.header("Parametres")
        mode = st.radio(
            "Mode de synthese",
            ["Demo (sans GPU)", "LLM local (Mistral-7B)"],
            help="Le mode Demo montre la boucle de grounding sans charger le 7B.",
        )
        method = st.selectbox(
            "Strategie de ranking",
            ["Fusion RRF", "Fusion ponderee", "Embeddings seuls", "BM25 seul"],
        )
        top_n = st.slider("Nombre d'articles a afficher", 3, 15, 10)

    query = st.text_area("Requete de veille", value=DEFAULT_QUERY, height=80)

    if not st.button("Lancer la veille", type="primary"):
        return

    bm25, embed = load_engines()
    metadata = load_metadata()

    # 1) Ranking
    st.header("1. Articles les plus pertinents")
    ranked = rank_fusion(bm25, embed, query, method)
    for i, doc in enumerate(ranked[:top_n], start=1):
        title, _ = metadata.get(doc.arxiv_id, ("(titre indisponible)", ""))
        st.markdown(f"**{i}. [{doc.arxiv_id}]** {title}  \n*score = {doc.score:.4f}*")

    # 2) Synthese + grounding
    st.header("2. Synthese generee et verifiee")

    if mode == "Demo (sans GPU)":
        st.info("Mode demo : exemple fabrique pour illustrer la boucle de grounding.")
        render_grounding_trace(DEMO_GENERATED_TEXT, DEMO_PROVIDED_IDS)
        return

    # Mode LLM local
    try:
        from src.synthesis.llm_synthesis import DocumentForSynthesis
    except Exception as exc:  # pragma: no cover
        st.error(f"Import de la synthese LLM impossible : {exc}")
        return

    # Prepare les documents (resume extractif des top K)
    summarizer = TextRankSummarizer(embedding_model=embed.raw_model)
    documents = []
    for local_id, doc in enumerate(ranked[:TOP_K_SYNTHESIS], start=1):
        title, abstract = metadata.get(doc.arxiv_id, ("", ""))
        if not abstract:
            continue
        extractive = summarizer.summarize(doc.arxiv_id, abstract, max_sentences=2)
        documents.append(
            DocumentForSynthesis(
                local_id=local_id,
                arxiv_id=doc.arxiv_id,
                title=title,
                extractive_summary_text=extractive.text,
            )
        )

    if not documents:
        st.warning("Aucun document exploitable pour la synthese.")
        return

    try:
        llm = load_llm()
    except Exception as exc:
        st.error(
            "Chargement de Mistral-7B impossible (GPU / transformers requis). "
            f"Utilise le mode Demo pour la capture. Detail : {exc}"
        )
        return

    with st.spinner("Generation de la synthese par Mistral-7B..."):
        t0 = time.perf_counter()
        result = llm.synthesize(documents)
        synth_latency = time.perf_counter() - t0

    st.caption(f"Latence de generation LLM : {synth_latency:.1f} s")
    render_grounding_trace(result.generated_text, list(result.provided_document_ids))


if __name__ == "__main__":
    main()