"""
export_for_annotation.py

Exporte les publications de la base relationnelle vers un fichier CSV destiné
à l'annotation manuelle de pertinence (section 1.5 / chapitre 4 du rapport).

Grille de jugement à 3 niveaux (à appliquer de façon cohérente, voir rapport) :
    2 = Pertinence forte  : AmI/AAL explicite avec composante ML substantielle
    1 = Pertinence faible : ML générique en périphérie de l'AmI
    0 = Non pertinent     : hors-sujet malgré le matching lexical/catégoriel

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import csv
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CSV_COLUMNS: tuple[str, ...] = (
    "arxiv_id",
    "title",
    "abstract",
    "primary_category",
    "published_at",
    "pdf_url",
    "relevance_score",  # colonne vide, à remplir manuellement : 0, 1 ou 2
)


class AnnotationExportError(Exception):
    """Levée en cas d'échec de l'export vers le fichier CSV d'annotation."""


@dataclass(frozen=True, slots=True)
class PublicationRow:
    """Représentation à plat d'une publication, prête pour l'export CSV."""

    arxiv_id: str
    title: str
    abstract: str
    primary_category: str
    published_at: str
    pdf_url: str


def fetch_publications_for_annotation(db_path: str | Path) -> list[PublicationRow]:
    """
    Récupère toutes les publications de la base, avec leur catégorie primaire,
    prêtes à être exportées pour annotation manuelle.

    Parameters
    ----------
    db_path : str | Path
        Chemin vers le fichier SQLite contenant le schéma de la section 2.2.

    Returns
    -------
    list[PublicationRow]
        Une ligne par publication, triée par date de publication descendante.

    Raises
    ------
    AnnotationExportError
        Si la base est introuvable ou si la requête échoue.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        raise AnnotationExportError(f"Base de données introuvable : {db_path}")

    query = """
        SELECT
            p.arxiv_id,
            p.title,
            p.abstract,
            pc.category_code AS primary_category,
            p.published_at,
            p.pdf_url
        FROM publications p
        JOIN publication_categories pc
            ON pc.arxiv_id = p.arxiv_id AND pc.is_primary = 1
        ORDER BY p.published_at DESC;
    """

    try:
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA foreign_keys = ON;")
        rows = connection.execute(query).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise AnnotationExportError(
            f"Échec de la requête d'export : {exc}"
        ) from exc

    return [
        PublicationRow(
            arxiv_id=row[0],
            title=row[1],
            abstract=row[2],
            primary_category=row[3],
            published_at=row[4],
            pdf_url=row[5],
        )
        for row in rows
    ]


def export_to_csv(publications: list[PublicationRow], output_path: str | Path) -> None:
    """
    Écrit les publications dans un fichier CSV avec une colonne
    `relevance_score` vide, destinée à l'annotation manuelle.

    Parameters
    ----------
    publications : list[PublicationRow]
        Publications à exporter, typiquement issues de
        fetch_publications_for_annotation().
    output_path : str | Path
        Chemin du fichier CSV de sortie.

    Raises
    ------
    AnnotationExportError
        Si l'écriture du fichier échoue (permissions, disque plein, etc.).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)
            for pub in publications:
                writer.writerow(
                    [
                        pub.arxiv_id,
                        pub.title,
                        pub.abstract,
                        pub.primary_category,
                        pub.published_at,
                        pub.pdf_url,
                        "",  # relevance_score laissé vide pour annotation
                    ]
                )
    except OSError as exc:
        raise AnnotationExportError(
            f"Échec de l'écriture du fichier CSV : {exc}"
        ) from exc

    logger.info("%d publications exportées vers %s", len(publications), output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DB_PATH = "data/processed/veille.db"
    OUTPUT_CSV_PATH = "data/processed/annotation_pertinence.csv"

    try:
        publications = fetch_publications_for_annotation(DB_PATH)
        export_to_csv(publications, OUTPUT_CSV_PATH)
    except AnnotationExportError as error:
        logger.error("Échec de l'export : %s", error)
    else:
        print(f"Export terminé : {len(publications)} lignes dans {OUTPUT_CSV_PATH}")
        print("Ouvrir ce fichier dans Excel/LibreOffice et remplir la colonne "
              "'relevance_score' avec 0, 1 ou 2 selon la grille définie dans le rapport.")