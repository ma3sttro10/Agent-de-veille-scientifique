"""
flag_suspicious_annotations.py

Signale, parmi les articles notés 2, ceux sans terme du lexique AmI explicite,
pour prioriser la relecture manuelle (section 1.5 du rapport).

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Lexique AmI explicite pour la détection de suspicion (plus large que les
# mots-clés de collecte, afin de capter des formulations proches).
AMI_LEXICON: tuple[str, ...] = (
    "ambient intelligence",
    "ambient assisted living",
    "smart home",
    "smart environment",
    "smart living",
    "assisted living",
    "elderly",
    "aging in place",
    "active and assisted living",
    "human activity recognition",
    "wearable sensor",
    "indoor positioning",
    "iot for healthcare",
    "pervasive computing",
    "ubiquitous computing",
)
AMI_LEXICON_PATTERN: re.Pattern[str] = re.compile(
    "|".join(re.escape(term) for term in AMI_LEXICON), re.IGNORECASE
)


class SuspicionFlaggingError(Exception):
    """Levée en cas d'échec de lecture des fichiers d'entrée."""


@dataclass(frozen=True, slots=True)
class FlaggedArticle:
    """Un article notamment marqué suspect, avec son contexte pour relecture."""

    arxiv_id: str
    title: str
    abstract: str
    current_score: int
    matched_terms: tuple[str, ...]

    @property
    def is_suspicious(self) -> bool:
        """Un article noté 2 sans aucun terme AmI détecté est suspect."""
        return self.current_score == 2 and not self.matched_terms


def find_matched_terms(title: str, abstract: str) -> tuple[str, ...]:
    """
    Retourne les termes du lexique AmI détectés dans le titre ou le résumé.

    Parameters
    ----------
    title : str
    abstract : str

    Returns
    -------
    tuple[str, ...]
        Termes trouvés (possiblement vide si aucun terme ne matche).
    """
    combined_text = f"{title} {abstract}"
    return tuple(
        term for term in AMI_LEXICON
        if re.search(re.escape(term), combined_text, re.IGNORECASE)
    )


def load_annotations(annotation_csv_path: str | Path) -> dict[str, int]:
    """
    Charge les scores de pertinence depuis le CSV annoté manuellement.

    Returns
    -------
    dict[str, int]
        Association arxiv_id -> relevance_score.

    Raises
    ------
    SuspicionFlaggingError
        Si le fichier est introuvable ou mal formé.
    """
    path = Path(annotation_csv_path)
    if not path.exists():
        raise SuspicionFlaggingError(f"Fichier d'annotation introuvable : {path}")

    annotations: dict[str, int] = {}
    try:
        with path.open(encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                score_raw = row.get("relevance_score", "").strip()
                if score_raw == "":
                    continue  # ligne pas encore annotée, ignorée
                annotations[row["arxiv_id"]] = int(score_raw)
    except (csv.Error, ValueError, KeyError) as exc:
        raise SuspicionFlaggingError(
            f"Échec de lecture du fichier d'annotation : {exc}"
        ) from exc

    return annotations


def load_titles_and_abstracts(db_path: str | Path) -> dict[str, tuple[str, str]]:
    """
    Récupère titre et résumé de chaque publication depuis la base SQL.

    Returns
    -------
    dict[str, tuple[str, str]]
        Association arxiv_id -> (title, abstract).

    Raises
    ------
    SuspicionFlaggingError
        Si la base est introuvable ou la requête échoue.
    """
    path = Path(db_path)
    if not path.exists():
        raise SuspicionFlaggingError(f"Base de données introuvable : {path}")

    try:
        connection = sqlite3.connect(path)
        rows = connection.execute(
            "SELECT arxiv_id, title, abstract FROM publications"
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise SuspicionFlaggingError(f"Échec de la requête SQL : {exc}") from exc

    return {row[0]: (row[1], row[2]) for row in rows}


def flag_suspicious_articles(
    annotation_csv_path: str | Path, db_path: str | Path
) -> list[FlaggedArticle]:
    """
    Croise les annotations manuelles avec les textes en base pour identifier
    les articles notés 2 sans aucun terme du lexique AmI détecté.

    Returns
    -------
    list[FlaggedArticle]
        Tous les articles annotés, avec leur statut de suspicion. Triés pour
        placer les cas suspects en tête de liste (priorité de relecture).
    """
    annotations = load_annotations(annotation_csv_path)
    texts = load_titles_and_abstracts(db_path)

    flagged: list[FlaggedArticle] = []
    missing_in_db = 0

    for arxiv_id, score in annotations.items():
        if arxiv_id not in texts:
            missing_in_db += 1
            continue
        title, abstract = texts[arxiv_id]
        matched = find_matched_terms(title, abstract)
        flagged.append(
            FlaggedArticle(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                current_score=score,
                matched_terms=matched,
            )
        )

    if missing_in_db:
        logger.warning(
            "%d arxiv_id présents dans l'annotation mais absents de la base.",
            missing_in_db,
        )

    flagged.sort(key=lambda article: (not article.is_suspicious, article.arxiv_id))
    return flagged


def export_review_csv(flagged: list[FlaggedArticle], output_path: str | Path) -> None:
    """
    Exporte la liste priorisée vers un CSV de relecture, avec une colonne
    `corrected_score` vide à remplir uniquement pour les cas que l'annotateur
    souhaite modifier (laisser vide = score original conservé).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    "arxiv_id",
                    "title",
                    "abstract",
                    "current_score",
                    "matched_ami_terms",
                    "is_suspicious",
                    "corrected_score",
                ]
            )
            for article in flagged:
                writer.writerow(
                    [
                        article.arxiv_id,
                        article.title,
                        article.abstract,
                        article.current_score,
                        "; ".join(article.matched_terms),
                        "OUI" if article.is_suspicious else "",
                        "",
                    ]
                )
    except OSError as exc:
        raise SuspicionFlaggingError(
            f"Échec de l'écriture du CSV de relecture : {exc}"
        ) from exc

    logger.info("Export de relecture écrit vers %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    ANNOTATION_CSV = "data/processed/annotation_pertinence_fusionnee.csv"
    DB_PATH = "data/processed/veille.db"
    OUTPUT_REVIEW_CSV = "data/processed/annotation_a_relire.csv"

    try:
        flagged_articles = flag_suspicious_articles(ANNOTATION_CSV, DB_PATH)
        export_review_csv(flagged_articles, OUTPUT_REVIEW_CSV)
    except SuspicionFlaggingError as error:
        logger.error("Échec du traitement : %s", error)
    else:
        n_total = len(flagged_articles)
        n_suspicious = sum(1 for a in flagged_articles if a.is_suspicious)
        print(f"Total annoté : {n_total}")
        print(f"Articles suspects (score=2, aucun terme AmI détecté) : {n_suspicious}")
        print(f"Liste priorisée écrite dans : {OUTPUT_REVIEW_CSV}")
        print(
            "Ouvrir ce fichier, relire en priorité les lignes marquées "
            "is_suspicious=OUI, et remplir 'corrected_score' si le score doit changer."
        )