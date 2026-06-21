"""
citation_grounding.py

Vérification des citations [DOC_i] dans le texte généré (section 6.2).
Détecte les identifiants cités qui n'ont pas été fournis en entrée au LLM.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Motif de citation attendu dans le texte généré par le LLM, ex: [DOC_3]
CITATION_PATTERN: re.Pattern[str] = re.compile(r"\[DOC_(\d+)\]")


class CitationGroundingError(Exception):
    """Exception de base pour toute erreur liée à la vérification de grounding."""


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """Rapport de vérification du grounding pour un texte généré."""

    total_citations: int
    valid_citation_ids: tuple[int, ...]
    hallucinated_citation_ids: tuple[int, ...]
    uncited_document_ids: tuple[int, ...]

    @property
    def is_fully_grounded(self) -> bool:
        """True si aucune citation hallucinée n'a été détectée."""
        return len(self.hallucinated_citation_ids) == 0

    @property
    def hallucination_rate(self) -> float:
        """Proportion de citations hallucinées. Retourne 0.0 si aucune citation émise."""
        if self.total_citations == 0:
            return 0.0
        return len(self.hallucinated_citation_ids) / self.total_citations


def extract_citations(generated_text: str) -> list[int]:
    """
    Extrait tous les identifiants numériques cités sous la forme [DOC_i]
    dans un texte généré, dans leur ordre d'apparition (doublons inclus).

    Parameters
    ----------
    generated_text : str
        Texte produit par le LLM.

    Returns
    -------
    list[int]
        Liste des identifiants cités (ex: [3, 1, 3, 7] si [DOC_3] apparaît
        deux fois, [DOC_1] et [DOC_7] une fois chacun).
    """
    matches = CITATION_PATTERN.findall(generated_text)
    return [int(m) for m in matches]


def verify_grounding(
    generated_text: str, provided_document_ids: list[int]
) -> GroundingReport:
    """
    Vérifie que les citations [DOC_i] du texte généré correspondent aux
    identifiants effectivement fournis en entrée.

    Raises
    ------
    CitationGroundingError
        Si provided_document_ids est vide.
    """
    if not provided_document_ids:
        raise CitationGroundingError(
            "La liste des documents fournis en entrée ne peut pas être vide."
        )

    cited_ids = extract_citations(generated_text)
    provided_set = set(provided_document_ids)
    cited_set = set(cited_ids)

    valid = tuple(sorted(cited_set & provided_set))
    hallucinated = tuple(sorted(cited_set - provided_set))
    uncited = tuple(sorted(provided_set - cited_set))

    report = GroundingReport(
        total_citations=len(cited_ids),
        valid_citation_ids=valid,
        hallucinated_citation_ids=hallucinated,
        uncited_document_ids=uncited,
    )

    if not report.is_fully_grounded:
        logger.warning(
            "Hallucination de citation détectée : %d identifiant(s) cité(s) "
            "mais absent(s) des documents fournis : %s",
            len(hallucinated),
            hallucinated,
        )

    return report


def strip_hallucinated_citations(
    generated_text: str, provided_document_ids: list[int]
) -> str:
    """
    Remplace les citations [DOC_i] hallucinées par une balise explicite.
    """
    provided_set = set(provided_document_ids)

    def _replace(match: re.Match) -> str:
        cited_id = int(match.group(1))
        if cited_id in provided_set:
            return match.group(0)
        return "[CITATION SUPPRIMÉE : NON VÉRIFIÉE]"

    return CITATION_PATTERN.sub(_replace, generated_text)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    example_generated_text = (
        "Plusieurs travaux récents explorent la reconnaissance d'activité "
        "dans des environnements connectés [DOC_1]. D'autres se concentrent "
        "sur la surveillance de la santé des personnes âgées [DOC_3]. "
        "Une étude antérieure majeure [DOC_7] a établi les fondements "
        "théoriques de ce domaine."
    )
    provided_ids = [1, 2, 3]

    report = verify_grounding(example_generated_text, provided_ids)

    print(f"Citations totales émises : {report.total_citations}")
    print(f"Citations valides : {report.valid_citation_ids}")
    print(f"Citations hallucinées : {report.hallucinated_citation_ids}")
    print(f"Documents fournis mais non cités : {report.uncited_document_ids}")
    print(f"Taux d'hallucination : {report.hallucination_rate:.1%}")
    print(f"Texte entièrement ancré (grounded) : {report.is_fully_grounded}")

    print("\n--- Texte assaini ---")
    print(strip_hallucinated_citations(example_generated_text, provided_ids))
