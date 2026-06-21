"""
finalize_relevance_judgments.py

Construit le jeu de jugements de pertinence définitif (300 publications) en
combinant :
    - les scores initiaux pour les publications non signalées comme suspectes
      lors de l'annotation manuelle de première passe ;
    - les scores de deuxième passe, validés par l'auteur, pour les
      publications signalées comme suspectes.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import csv
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

ANNOTATOR_LABEL: str = "Omar Benihya"


class FinalizationError(Exception):
    """Levée en cas d'échec de la finalisation des jugements de pertinence."""


@dataclass(frozen=True, slots=True)
class RelevanceJudgment:
    """Jugement de pertinence définitif pour une publication."""

    arxiv_id: str
    relevance_score: int
    source: str  # "original" ou "second_pass_validated"


def load_full_annotation(full_csv_path: str | Path) -> dict[str, int]:
    """
    Charge le fichier complet d'annotation initial (300 publications), incluant
    les scores du premier passage manuel (avant identification des suspects).

    Raises
    ------
    FinalizationError
        Si le fichier est introuvable ou mal formé.
    """
    path = Path(full_csv_path)
    if not path.exists():
        raise FinalizationError(f"Fichier d'annotation complet introuvable : {path}")

    scores: dict[str, int] = {}
    try:
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                arxiv_id = row["arxiv_id"].strip()
                score_raw = row["relevance_score"].strip()
                if arxiv_id and score_raw:
                    scores[arxiv_id] = int(score_raw)
    except (csv.Error, ValueError, KeyError) as exc:
        raise FinalizationError(
            f"Échec de lecture du fichier d'annotation complet : {exc}"
        ) from exc

    return scores


def load_validated_suggestions(
    suggestions_csv_path: str | Path,
) -> dict[str, int]:
    """
    Charge les scores suggérés (et validés par l'auteur) pour les publications
    signalées comme suspectes.

    Applique la convention validée : une cellule `your_final_score` vide
    signifie que l'auteur accepte le `suggested_score` proposé. Une valeur
    renseignée dans `your_final_score` prévaut sur `suggested_score`.

    Raises
    ------
    FinalizationError
        Si le fichier est introuvable ou mal formé.
    """
    path = Path(suggestions_csv_path)
    if not path.exists():
        raise FinalizationError(f"Fichier de suggestions introuvable : {path}")

    scores: dict[str, int] = {}
    try:
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                arxiv_id = row["arxiv_id"].strip()
                final_score_raw = row.get("your_final_score", "").strip()
                suggested_score_raw = row["suggested_score"].strip()

                final_score = (
                    int(final_score_raw)
                    if final_score_raw
                    else int(suggested_score_raw)
                )
                scores[arxiv_id] = final_score
    except (csv.Error, ValueError, KeyError) as exc:
        raise FinalizationError(
            f"Échec de lecture du fichier de suggestions : {exc}"
        ) from exc

    return scores


def build_final_judgments(
    full_annotation: dict[str, int], validated_suggestions: dict[str, int]
) -> list[RelevanceJudgment]:
    """
    Fusionne les deux sources en un jeu de jugements définitif.

    Pour chaque arxiv_id, le score de deuxième passe prévaut s'il existe ;
    sinon le score original du premier passage est conservé.

    Returns
    -------
    list[RelevanceJudgment]
        Un jugement par publication, avec traçabilité de la source du score.
    """
    judgments: list[RelevanceJudgment] = []

    for arxiv_id, original_score in full_annotation.items():
        if arxiv_id in validated_suggestions:
            judgments.append(
                RelevanceJudgment(
                    arxiv_id=arxiv_id,
                    relevance_score=validated_suggestions[arxiv_id],
                    source="second_pass_validated",
                )
            )
        else:
            judgments.append(
                RelevanceJudgment(
                    arxiv_id=arxiv_id,
                    relevance_score=original_score,
                    source="original",
                )
            )

    return judgments


def export_final_judgments_csv(
    judgments: list[RelevanceJudgment], output_path: str | Path
) -> None:
    """Exporte les jugements définitifs vers un CSV de contrôle."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["arxiv_id", "relevance_score", "source"])
            for j in judgments:
                writer.writerow([j.arxiv_id, j.relevance_score, j.source])
    except OSError as exc:
        raise FinalizationError(f"Échec de l'écriture du CSV final : {exc}") from exc

    logger.info("Jugements définitifs exportés vers %s", output_path)


def insert_judgments_into_database(
    judgments: list[RelevanceJudgment], db_path: str | Path
) -> None:
    """
    Insère les jugements de pertinence dans la table relevance_judgments
    (schéma défini en section 2.2).

    Raises
    ------
    FinalizationError
        Si la base est introuvable ou l'insertion échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise FinalizationError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA foreign_keys = ON;")
        for j in judgments:
            connection.execute(
                """
                INSERT INTO relevance_judgments
                    (arxiv_id, relevance_score, annotator, judged_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    j.arxiv_id,
                    j.relevance_score,
                    ANNOTATOR_LABEL,
                    datetime.now().isoformat(),
                ),
            )
        connection.commit()
        connection.close()
    except sqlite3.Error as exc:
        raise FinalizationError(
            f"Échec de l'insertion des jugements en base : {exc}"
        ) from exc

    logger.info("%d jugements insérés dans relevance_judgments.", len(judgments))


if __name__ == "__main__":
    import logging
    from collections import Counter

    logging.basicConfig(level=logging.INFO)

    FULL_ANNOTATION_PATH = "data/processed/annotation_pertinence_fusionnee.csv"
    SUGGESTIONS_PATH = "data/processed/scores_suggeres_a_valider.csv"
    OUTPUT_CSV_PATH = "data/processed/jugements_pertinence_finaux.csv"
    DB_PATH = "data/processed/veille.db"

    try:
        full_annotation = load_full_annotation(FULL_ANNOTATION_PATH)
        validated_suggestions = load_validated_suggestions(SUGGESTIONS_PATH)
        judgments = build_final_judgments(full_annotation, validated_suggestions)
        export_final_judgments_csv(judgments, OUTPUT_CSV_PATH)
        insert_judgments_into_database(judgments, DB_PATH)
    except FinalizationError as error:
        logger.error("Échec de la finalisation : %s", error)
    else:
        distribution = Counter(j.relevance_score for j in judgments)
        print(f"Total jugements finalisés : {len(judgments)}")
        print(f"Distribution finale : {dict(sorted(distribution.items()))}")
        n_validated = sum(1 for j in judgments if j.source == "second_pass_validated")
        n_original = sum(1 for j in judgments if j.source == "original")
        print(f"  dont {n_validated} validés en deuxième passe")
        print(f"  dont {n_original} conservés du premier passage manuel")
