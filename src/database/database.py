"""
database.py

Couche d'accès à la base relationnelle SQLite (section 2.2 du rapport).
Persiste les objets ArxivArticle collectés par src.collection.arxiv_client
dans le schéma normalisé défini dans schema.sql.

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.collection.arxiv_client import ArxivArticle

logger = logging.getLogger(__name__)

SCHEMA_PATH: Path = Path(__file__).parent / "schema.sql"


class DatabaseError(Exception):
    """Exception de base pour toute erreur liée à la couche de persistance."""


class SchemaInitializationError(DatabaseError):
    """Levée si le fichier schema.sql est introuvable ou invalide."""


class PublicationPersistenceError(DatabaseError):
    """Levée en cas d'échec d'insertion ou de mise à jour d'une publication."""


class VeilleDatabase:
    """
    Gestionnaire de connexion et d'opérations CRUD pour la base de veille.

    Utilise un connection manager (context manager) pour garantir la fermeture
    propre des connexions et la propagation correcte des transactions
    (commit en cas de succès, rollback automatique en cas d'exception).

    Exemple
    -------
    >>> db = VeilleDatabase(db_path="data/processed/veille.db")
    >>> db.initialize_schema()
    >>> db.insert_articles(articles)
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """
        Ouvre une connexion SQLite avec les clés étrangères activées
        (PRAGMA foreign_keys, désactivé par défaut dans SQLite contrairement
        à PostgreSQL) et commit/rollback automatique selon le résultat du bloc.
        """
        connection = sqlite3.connect(self._db_path)
        connection.execute("PRAGMA foreign_keys = ON;")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize_schema(self) -> None:
        """
        Exécute le script schema.sql pour créer les tables si elles n'existent
        pas déjà (toutes les instructions DDL utilisent IF NOT EXISTS).

        Raises
        ------
        SchemaInitializationError
            Si le fichier schema.sql est introuvable ou si son exécution échoue.
        """
        if not SCHEMA_PATH.exists():
            raise SchemaInitializationError(
                f"Fichier de schéma introuvable : {SCHEMA_PATH}"
            )

        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        try:
            with self._connect() as connection:
                connection.executescript(schema_sql)
        except sqlite3.Error as exc:
            raise SchemaInitializationError(
                f"Échec de l'initialisation du schéma : {exc}"
            ) from exc

        logger.info("Schéma initialisé avec succès sur %s", self._db_path)

    def insert_articles(self, articles: list[ArxivArticle]) -> None:
        """
        Persiste une liste d'ArxivArticle dans la base, en remplissant les
        tables publications, authors, publication_authors, categories et
        publication_categories de façon cohérente avec le schéma normalisé.

        Idempotent : un article déjà présent (même arxiv_id) est ignoré
        (INSERT OR IGNORE), un auteur ou une catégorie déjà connus sont
        réutilisés plutôt que dupliqués.

        Parameters
        ----------
        articles : list[ArxivArticle]
            Articles à persister, typiquement issus de ArxivClient.fetch_articles().

        Raises
        ------
        PublicationPersistenceError
            Si une erreur survient lors de l'insertion d'un article (la
            transaction complète est annulée par rollback automatique).
        """
        try:
            with self._connect() as connection:
                for article in articles:
                    self._insert_single_article(connection, article)
        except sqlite3.Error as exc:
            raise PublicationPersistenceError(
                f"Échec de la persistance des articles : {exc}"
            ) from exc

        logger.info("%d articles persistés dans la base.", len(articles))

    @staticmethod
    def _insert_single_article(
        connection: sqlite3.Connection, article: ArxivArticle
    ) -> None:
        """Insère un article unique et toutes ses entités liées (auteurs, catégories)."""

        connection.execute(
            """
            INSERT OR IGNORE INTO publications
                (arxiv_id, title, abstract, published_at, updated_at, doi, pdf_url)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                article.arxiv_id,
                article.title,
                article.abstract,
                article.published.isoformat(),
                article.updated.isoformat(),
                article.doi,
                article.pdf_url,
            ),
        )

        for position, author_name in enumerate(article.authors):
            connection.execute(
                "INSERT OR IGNORE INTO authors (full_name) VALUES (?)",
                (author_name,),
            )
            author_row = connection.execute(
                "SELECT author_id FROM authors WHERE full_name = ?",
                (author_name,),
            ).fetchone()
            author_id = author_row[0]

            connection.execute(
                """
                INSERT OR IGNORE INTO publication_authors
                    (arxiv_id, author_id, author_position)
                VALUES (?, ?, ?)
                """,
                (article.arxiv_id, author_id, position),
            )

        primary_category = article.primary_category()
        for category_code in article.categories:
            connection.execute(
                "INSERT OR IGNORE INTO categories (category_code) VALUES (?)",
                (category_code,),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO publication_categories
                    (arxiv_id, category_code, is_primary)
                VALUES (?, ?, ?)
                """,
                (
                    article.arxiv_id,
                    category_code,
                    1 if category_code == primary_category else 0,
                ),
            )

    def count_publications(self) -> int:
        """Retourne le nombre total de publications actuellement en base."""
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM publications").fetchone()
            return int(row[0])


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.collection.arxiv_client import ArxivCategory, ArxivClient, ArxivQuerySpec

    spec = ArxivQuerySpec(
        keywords=(
            "ambient intelligence",
            "context-aware",
            "smart environment",
            "ambient assisted living",
        ),
        categories=(ArxivCategory.CS_LG, ArxivCategory.CS_AI, ArxivCategory.CS_HC),
        max_results=300,
    )

    client = ArxivClient()
    articles = client.fetch_articles(spec)

    db = VeilleDatabase(db_path="data/processed/veille.db")
    db.initialize_schema()
    db.insert_articles(articles)

    print(f"Total en base : {db.count_publications()} publications.")