"""
llm_synthesis.py

Génération de la synthèse multi-documents par LLM local (section 6.2 du
rapport). Modèle : Mistral-7B-Instruct, exécuté sur GPU (Colab/Kaggle).

Auteur : Omar Benihya & BEL-KHSIRY YASSINE — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME: str = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_MAX_NEW_TOKENS: int = 600
DEFAULT_TEMPERATURE: float = 0.3  # faible température pour limiter les hallucinations

SYNTHESIS_SYSTEM_PROMPT: str = """Tu es un assistant de veille scientifique. \
Ta tâche est de rédiger une synthèse structurée à partir UNIQUEMENT des résumés \
d'articles fournis ci-dessous. Règles strictes à respecter impérativement :

1. N'utilise AUCUNE information extérieure aux résumés fournis. N'invente \
jamais de nom d'auteur, de date, de résultat numérique ou de référence.
2. Pour CHAQUE affirmation tirée d'un article, cite-le en utilisant \
EXACTEMENT son identifiant entre crochets, par exemple [DOC_1]. N'utilise \
JAMAIS un autre format de citation (pas de nom d'auteur, pas d'année).
3. Ne cite JAMAIS un identifiant [DOC_i] qui n'apparaît pas dans la liste \
des documents fournis ci-dessous.
4. Structure la synthèse en identifiant les convergences entre articles, \
les approches distinctes, et les tendances émergentes, plutôt que de \
juxtaposer un résumé de chaque article indépendamment.
5. Si les documents fournis ne permettent pas de conclure sur un point, \
indique-le explicitement plutôt que de combler le manque par une supposition.
"""


class LlmSynthesisError(Exception):
    """Exception de base pour toute erreur liée à la génération par LLM."""


@dataclass(frozen=True, slots=True)
class DocumentForSynthesis:
    """
    Document préparé pour la synthèse : identifiant local, métadonnées, et
    texte source (résumé extractif, pas le texte intégral).
    """

    local_id: int
    arxiv_id: str
    title: str
    extractive_summary_text: str


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Résultat brut de la génération, avant vérification de grounding."""

    generated_text: str
    provided_document_ids: tuple[int, ...]
    model_name: str


def build_synthesis_prompt(documents: list[DocumentForSynthesis]) -> str:
    """
    Construit le prompt utilisateur listant les documents balisés [DOC_i].

    Raises
    ------
    LlmSynthesisError
        Si la liste de documents est vide.
    """
    if not documents:
        raise LlmSynthesisError(
            "Impossible de construire un prompt de synthèse sans documents."
        )

    document_blocks = "\n\n".join(
        f"[DOC_{doc.local_id}] Titre : {doc.title}\n"
        f"Résumé : {doc.extractive_summary_text}"
        for doc in documents
    )

    return (
        f"Voici {len(documents)} articles scientifiques sélectionnés pour la "
        f"veille de cette semaine :\n\n{document_blocks}\n\n"
        f"Rédige la synthèse de veille en respectant strictement les règles "
        f"énoncées."
    )


class LocalLlmSynthesizer:
    """
    Générateur de synthèse multi-documents par LLM local (HuggingFace transformers).

    Exemple
    -------
    >>> synthesizer = LocalLlmSynthesizer()
    >>> result = synthesizer.synthesize(documents)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LlmSynthesisError(
                "Les bibliothèques 'torch' et 'transformers' sont requises "
                f"pour la génération par LLM local : {exc}"
            ) from exc

        self._model_name = model_name
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            logger.warning(
                "Aucun GPU détecté : la génération par LLM local sur CPU "
                "sera significativement plus lente. Exécution recommandée "
                "sur un environnement GPU (Colab, Kaggle)."
            )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto",
            )
        except Exception as exc:
            raise LlmSynthesisError(
                f"Échec du chargement du modèle '{model_name}' : {exc}"
            ) from exc

        self._device = device
        logger.info(
            "Modèle %s chargé sur %s pour la génération de synthèse.",
            model_name, device,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def synthesize(self, documents: list[DocumentForSynthesis]) -> SynthesisResult:
        """
        Génère la synthèse multi-documents à partir des résumés extractifs.

        Raises
        ------
        LlmSynthesisError
            Si la génération échoue.
        """
        user_prompt = build_synthesis_prompt(documents)

        messages = [
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            input_ids = self._tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True
            ).to(self._device)

            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=self._max_new_tokens,
                temperature=self._temperature,
                do_sample=self._temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

            generated_text = self._tokenizer.decode(
                output_ids[0][input_ids.shape[-1]:], skip_special_tokens=True
            )
        except Exception as exc:
            raise LlmSynthesisError(f"Échec de la génération : {exc}") from exc

        return SynthesisResult(
            generated_text=generated_text.strip(),
            provided_document_ids=tuple(doc.local_id for doc in documents),
            model_name=self._model_name,
        )


if __name__ == "__main__":
    import sqlite3

    logging.basicConfig(level=logging.INFO)

    from src.ranking.embedding_ranking import EmbeddingRankingEngine
    from src.synthesis.citation_grounding import verify_grounding
    from src.synthesis.extractive_summary import TextRankSummarizer

    DB_PATH = "data/processed/veille.db"

    connection = sqlite3.connect(DB_PATH)
    rows = connection.execute(
        "SELECT arxiv_id, title, abstract FROM publications "
        "JOIN relevance_judgments USING(arxiv_id) "
        "WHERE relevance_score = 2 LIMIT 5"
    ).fetchall()
    connection.close()

    if not rows:
        print("Aucun document de pertinence forte trouvé en base.")
    else:
        embedding_engine = EmbeddingRankingEngine()
        summarizer = TextRankSummarizer(embedding_model=embedding_engine.raw_model)

        documents_for_synthesis = []
        for local_id, (arxiv_id, title, abstract) in enumerate(rows, start=1):
            extractive = summarizer.summarize(arxiv_id, abstract, max_sentences=2)
            documents_for_synthesis.append(
                DocumentForSynthesis(
                    local_id=local_id,
                    arxiv_id=arxiv_id,
                    title=title,
                    extractive_summary_text=extractive.text,
                )
            )

        print(f"{len(documents_for_synthesis)} documents préparés pour la synthèse.\n")

        try:
            synthesizer = LocalLlmSynthesizer()
        except LlmSynthesisError as error:
            logger.error("Échec de l'initialisation du LLM : %s", error)
        else:
            result = synthesizer.synthesize(documents_for_synthesis)

            print("--- Synthèse générée ---")
            print(result.generated_text)

            report = verify_grounding(
                result.generated_text, list(result.provided_document_ids)
            )
            print(f"\nGrounding : {report.is_fully_grounded} "
                  f"(taux d'hallucination : {report.hallucination_rate:.1%})")
            if report.hallucinated_citation_ids:
                print(f"Citations hallucinées : {report.hallucinated_citation_ids}")
            if report.uncited_document_ids:
                print(f"Documents non cités : {report.uncited_document_ids}")
