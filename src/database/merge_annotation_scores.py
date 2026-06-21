"""
merge_annotation_scores.py

Fusionne un fichier d'annotation à deux colonnes (arxiv_id, relevance_score)
avec l'export complet généré par export_for_annotation.py (qui contient
title, abstract, primary_category, etc. mais une colonne relevance_score
vide), pour reconstruire un fichier complet et annoté.

Utile lorsque l'annotation a été réalisée sur un fichier réduit à 2 colonnes
(plus simple à manipuler dans certains tableurs) plutôt que directement sur
l'export complet.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class MergeAnnotationError(Exception):
    """Levée en cas d'échec de la fusion (fichier manquant, format invalide,
    arxiv_id orphelins, etc.)."""


def load_scores_only(scores_csv_path: str | Path) -> dict[str, str]:
    """
    Charge un fichier à 2 colonnes (arxiv_id, relevance_score).

    Returns
    -------
    dict[str, str]
        Association arxiv_id -> score (conservé en chaîne, validé plus tard).

    Raises
    ------
    MergeAnnotationError
        Si le fichier est introuvable ou ne contient pas les colonnes attendues.
    """
    path = Path(scores_csv_path)
    if not path.exists():
        raise MergeAnnotationError(f"Fichier de scores introuvable : {path}")

    scores: dict[str, str] = {}
    try:
        with path.open(encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None or "arxiv_id" not in reader.fieldnames:
                raise MergeAnnotationError(
                    "Colonne 'arxiv_id' absente du fichier de scores."
                )
            if "relevance_score" not in reader.fieldnames:
                raise MergeAnnotationError(
                    "Colonne 'relevance_score' absente du fichier de scores."
                )
            for row in reader:
                arxiv_id = row["arxiv_id"].strip()
                score = row["relevance_score"].strip()
                if arxiv_id:
                    scores[arxiv_id] = score
    except csv.Error as exc:
        raise MergeAnnotationError(
            f"Échec de lecture du fichier de scores : {exc}"
        ) from exc

    return scores


def merge_into_full_export(
    full_export_csv_path: str | Path,
    scores_csv_path: str | Path,
    output_path: str | Path,
) -> tuple[int, int]:
    """
    Fusionne les scores dans l'export complet, en joignant sur arxiv_id.

    Parameters
    ----------
    full_export_csv_path : str | Path
        Chemin vers le CSV complet (issu de export_for_annotation.py),
        contenant title, abstract, etc. avec relevance_score vide ou non.
    scores_csv_path : str | Path
        Chemin vers le CSV à 2 colonnes (arxiv_id, relevance_score) annoté.
    output_path : str | Path
        Chemin du fichier fusionné à écrire.

    Returns
    -------
    tuple[int, int]
        (nombre de lignes fusionnées avec succès, nombre d'arxiv_id du
        fichier de scores non trouvés dans l'export complet).

    Raises
    ------
    MergeAnnotationError
        Si l'un des fichiers est introuvable ou mal formé.
    """
    full_path = Path(full_export_csv_path)
    if not full_path.exists():
        raise MergeAnnotationError(f"Export complet introuvable : {full_path}")

    scores = load_scores_only(scores_csv_path)
    matched_arxiv_ids: set[str] = set()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with full_path.open(encoding="utf-8") as infile, output_path.open(
            "w", newline="", encoding="utf-8"
        ) as outfile:
            reader = csv.DictReader(infile)
            if reader.fieldnames is None:
                raise MergeAnnotationError("Export complet vide ou mal formé.")

            writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
            writer.writeheader()

            for row in reader:
                arxiv_id = row["arxiv_id"].strip()
                if arxiv_id in scores:
                    row["relevance_score"] = scores[arxiv_id]
                    matched_arxiv_ids.add(arxiv_id)
                writer.writerow(row)
    except (csv.Error, OSError, KeyError) as exc:
        raise MergeAnnotationError(f"Échec de la fusion : {exc}") from exc

    unmatched = set(scores.keys()) - matched_arxiv_ids
    if unmatched:
        logger.warning(
            "%d arxiv_id du fichier de scores n'ont pas été trouvés dans "
            "l'export complet (probablement absents de la base) : %s",
            len(unmatched),
            ", ".join(list(unmatched)[:10]) + ("..." if len(unmatched) > 10 else ""),
        )

    return len(matched_arxiv_ids), len(unmatched)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    FULL_EXPORT_PATH = "data/processed/annotation_pertinence.csv"
    SCORES_ONLY_PATH = "data/processed/scores_seuls.csv"  # ton fichier à 2 colonnes
    OUTPUT_PATH = "data/processed/annotation_pertinence_fusionnee.csv"

    try:
        n_matched, n_unmatched = merge_into_full_export(
            full_export_csv_path=FULL_EXPORT_PATH,
            scores_csv_path=SCORES_ONLY_PATH,
            output_path=OUTPUT_PATH,
        )
    except MergeAnnotationError as error:
        logger.error("Échec de la fusion : %s", error)
    else:
        print(f"Fusion terminée : {n_matched} scores intégrés.")
        if n_unmatched:
            print(f"Attention : {n_unmatched} arxiv_id du fichier de scores "
                  f"n'ont pas été retrouvés dans l'export complet.")
        print(f"Fichier fusionné écrit dans : {OUTPUT_PATH}")
