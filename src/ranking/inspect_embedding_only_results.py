"""
inspect_embedding_only_results.py

Inspection des documents remontés uniquement par les embeddings, absents
des tops 10 TF-IDF et BM25 (section 4.3 du rapport).

Auteur : Omar Benihya & BEL-KHSIRY YASSINE — M2 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

EMBEDDING_ONLY_IDS: tuple[str, ...] = (
    "2604.21934v1",
    "2601.15798v1",
    "2604.05120v4",
    "2604.19538v1",
)

DB_PATH = "data/processed/veille.db"


def main() -> None:
    db_path = Path(DB_PATH)
    if not db_path.exists():
        print(f"Base de données introuvable : {db_path}")
        return

    connection = sqlite3.connect(db_path)

    print("--- Documents remontés uniquement par les embeddings ---\n")
    for arxiv_id in EMBEDDING_ONLY_IDS:
        row = connection.execute(
            "SELECT title, abstract FROM publications WHERE arxiv_id = ?",
            (arxiv_id,),
        ).fetchone()
        relevance_row = connection.execute(
            "SELECT relevance_score FROM relevance_judgments WHERE arxiv_id = ?",
            (arxiv_id,),
        ).fetchone()

        if row is None:
            print(f"[{arxiv_id}] introuvable en base.\n")
            continue

        title, abstract = row
        relevance = relevance_row[0] if relevance_row else "non jugé"

        print(f"[{arxiv_id}] relevance_score={relevance}")
        print(f"  Titre   : {title}")
        print(f"  Résumé  : {abstract[:200]}{'...' if len(abstract) > 200 else ''}")
        print()

    connection.close()


if __name__ == "__main__":
    main()
