"""
arxiv_client.py

Client de collecte pour l'API arXiv avec filtrage par intersection
lexicale et catégorielle (section 2.1 du rapport).

Auteur : Omar Benihya — M1 Data Science, Aix-Marseille Université
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Final

import requests

logger = logging.getLogger(__name__)


ARXIV_API_BASE_URL: Final[str] = "http://export.arxiv.org/api/query"
ATOM_NAMESPACE: Final[dict[str, str]] = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
DEFAULT_TIMEOUT_SECONDS: Final[int] = 30
DEFAULT_RATE_LIMIT_DELAY_SECONDS: Final[float] = 3.0  # politique arXiv : 1 req / 3s
MAX_RESULTS_PER_REQUEST: Final[int] = 100  # plafond imposé par l'API arXiv


class ArxivCategory(str, Enum):
    """Catégories arXiv retenues pour le périmètre disciplinaire (section 1.1)."""

    CS_LG = "cs.LG"  # Machine Learning
    CS_AI = "cs.AI"  # Artificial Intelligence
    CS_HC = "cs.HC"  # Human-Computer Interaction


class ArxivClientError(Exception):
    """Exception de base pour toute erreur liée au client arXiv."""


class ArxivAPIConnectionError(ArxivClientError):
    """Levée en cas d'échec réseau (timeout, DNS, connexion refusée)."""


class ArxivAPIResponseError(ArxivClientError):
    """Levée lorsque l'API retourne un statut HTTP non valide ou un flux corrompu."""


class ArxivFeedParsingError(ArxivClientError):
    """Levée lorsque le flux Atom retourné ne peut pas être parsé correctement."""



@dataclass(frozen=True, slots=True)
class ArxivArticle:
    """Représentation immuable d'un article arXiv (table `publications`, section 2.2)."""

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    published: datetime
    updated: datetime
    categories: tuple[str, ...]
    doi: str | None
    pdf_url: str

    def primary_category(self) -> str:
        """Retourne la première catégorie déclarée par l'auteur."""
        return self.categories[0] if self.categories else "unknown"

    def matched_categories(
        self, allowed_categories: tuple["ArxivCategory", ...]
    ) -> tuple[str, ...]:
        """Retourne les catégories de l'article présentes dans `allowed_categories`."""
        allowed_values = {cat.value for cat in allowed_categories}
        return tuple(cat for cat in self.categories if cat in allowed_values)

    def is_primarily_in_scope(
        self, allowed_categories: tuple["ArxivCategory", ...]
    ) -> bool:
        """Indique si la catégorie principale appartient à `allowed_categories`."""
        allowed_values = {cat.value for cat in allowed_categories}
        return self.primary_category() in allowed_values


@dataclass(slots=True)
class ArxivQuerySpec:
    """Spécification d'une requête arXiv (mots-clés × catégories, section 2.1)."""

    keywords: tuple[str, ...]
    categories: tuple[ArxivCategory, ...] = field(
        default_factory=lambda: (
            ArxivCategory.CS_LG,
            ArxivCategory.CS_AI,
            ArxivCategory.CS_HC,
        )
    )
    search_fields: tuple[str, ...] = ("ti", "abs")
    max_results: int = 300

    def __post_init__(self) -> None:
        if not self.keywords:
            raise ValueError("La liste de mots-clés (D_lex) ne peut pas être vide.")
        if not self.categories:
            raise ValueError("La liste de catégories (D_cat) ne peut pas être vide.")
        if self.max_results <= 0:
            raise ValueError("max_results doit être strictement positif.")

    def to_query_string(self) -> str:
        """Construit la requête booléenne arXiv (format `search_query`)."""
        lexical_clause = " OR ".join(
            f'{field}:"{keyword}"'
            for keyword in self.keywords
            for field in self.search_fields
        )
        categorical_clause = " OR ".join(f"cat:{cat.value}" for cat in self.categories)
        return f"({lexical_clause}) AND ({categorical_clause})"



class ArxivClient:
    """
    Client de collecte pour l'API arXiv avec pagination automatique,
    rate limiting et parsing Atom natif (sans dépendance feedparser).

    Exemple
    -------
    >>> spec = ArxivQuerySpec(keywords=("ambient intelligence", "context-aware"))
    >>> client = ArxivClient()
    >>> articles = client.fetch_articles(spec)
    """

    def __init__(
        self,
        base_url: str = ARXIV_API_BASE_URL,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        rate_limit_delay_seconds: float = DEFAULT_RATE_LIMIT_DELAY_SECONDS,
        session: requests.Session | None = None,
    ) -> None:
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds
        self._rate_limit_delay_seconds = rate_limit_delay_seconds
        self._session = session or requests.Session()

    def fetch_articles(
        self, spec: ArxivQuerySpec, enforce_strict_category: bool = True
    ) -> list[ArxivArticle]:
        """
        Récupère tous les articles correspondant à la spécification avec pagination.

        Parameters
        ----------
        spec : ArxivQuerySpec
            Spécification de la requête.
        enforce_strict_category : bool, default True
            Si True, ne conserve que les articles dont la catégorie principale
            appartient à `spec.categories` (filtre strict, section 1.2).

        Raises
        ------
        ArxivAPIConnectionError, ArxivAPIResponseError, ArxivFeedParsingError
        """
        query_string = spec.to_query_string()
        logger.info("Requête arXiv construite : %s", query_string)

        collected: dict[str, ArxivArticle] = {}
        rejected_count = 0
        start_index = 0
        max_pagination_attempts = 50  # garde-fou anti-boucle infinie
        attempts = 0

        while len(collected) < spec.max_results and attempts < max_pagination_attempts:
            attempts += 1
            batch_size = MAX_RESULTS_PER_REQUEST
            raw_feed = self._execute_single_request(
                query_string=query_string,
                start=start_index,
                batch_size=batch_size,
            )
            articles = self._parse_atom_feed(raw_feed)

            if not articles:
                logger.info("Aucun article supplémentaire retourné, arrêt de la pagination.")
                break

            for article in articles:
                if enforce_strict_category and not article.is_primarily_in_scope(
                    spec.categories
                ):
                    rejected_count += 1
                    continue
                collected[article.arxiv_id] = article
                if len(collected) >= spec.max_results:
                    break

            start_index += batch_size
            time.sleep(self._rate_limit_delay_seconds)

        if enforce_strict_category:
            logger.info(
                "Filtrage strict activé : %d articles rejetés (catégorie "
                "principale hors périmètre).",
                rejected_count,
            )
        logger.info("Collecte terminée : %d articles uniques récupérés.", len(collected))
        return list(collected.values())

    def _execute_single_request(
        self, query_string: str, start: int, batch_size: int
    ) -> str:
        """Exécute un seul appel HTTP paginé et retourne le corps brut (Atom/XML)."""
        params = {
            "search_query": query_string,
            "start": start,
            "max_results": batch_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        try:
            response = self._session.get(
                self._base_url, params=params, timeout=self._timeout_seconds
            )
        except requests.exceptions.RequestException as exc:
            raise ArxivAPIConnectionError(
                f"Échec de connexion à l'API arXiv : {exc}"
            ) from exc

        if response.status_code != 200:
            raise ArxivAPIResponseError(
                f"Statut HTTP inattendu : {response.status_code} "
                f"pour la requête start={start}, batch_size={batch_size}."
            )

        return response.text

    def _parse_atom_feed(self, raw_feed: str) -> list[ArxivArticle]:
        """Parse un flux Atom arXiv en liste d'ArxivArticle (stdlib xml.etree)."""
        try:
            root = ET.fromstring(raw_feed)
        except ET.ParseError as exc:
            raise ArxivFeedParsingError(
                f"Le flux Atom retourné par arXiv est mal formé : {exc}"
            ) from exc

        articles: list[ArxivArticle] = []
        for entry in root.findall("atom:entry", ATOM_NAMESPACE):
            try:
                articles.append(self._parse_single_entry(entry))
            except (AttributeError, ValueError) as exc:
                logger.warning("Entrée Atom ignorée (parsing échoué) : %s", exc)
                continue

        return articles

    @staticmethod
    def _parse_single_entry(entry: ET.Element) -> ArxivArticle:
        """Extrait un ArxivArticle depuis un élément <entry> du flux Atom."""

        def _text(tag: str) -> str:
            element = entry.find(f"atom:{tag}", ATOM_NAMESPACE)
            if element is None or element.text is None:
                raise ValueError(f"Champ obligatoire manquant : {tag}")
            return element.text.strip()

        raw_id_url = _text("id")
        arxiv_id = raw_id_url.rsplit("/abs/", maxsplit=1)[-1]

        title = " ".join(_text("title").split())
        abstract = " ".join(_text("summary").split())

        authors = tuple(
            name.text.strip()
            for author in entry.findall("atom:author", ATOM_NAMESPACE)
            if (name := author.find("atom:name", ATOM_NAMESPACE)) is not None
            and name.text
        )

        published = datetime.strptime(_text("published"), "%Y-%m-%dT%H:%M:%SZ")
        updated = datetime.strptime(_text("updated"), "%Y-%m-%dT%H:%M:%SZ")

        categories = tuple(
            cat.attrib["term"]
            for cat in entry.findall("atom:category", ATOM_NAMESPACE)
            if "term" in cat.attrib
        )

        doi_element = entry.find("arxiv:doi", ATOM_NAMESPACE)
        doi = doi_element.text.strip() if doi_element is not None and doi_element.text else None

        pdf_url = next(
            (
                link.attrib["href"]
                for link in entry.findall("atom:link", ATOM_NAMESPACE)
                if link.attrib.get("title") == "pdf"
            ),
            f"https://arxiv.org/pdf/{arxiv_id}",
        )

        return ArxivArticle(
            arxiv_id=arxiv_id,
            title=title,
            abstract=abstract,
            authors=authors,
            published=published,
            updated=updated,
            categories=categories,
            doi=doi,
            pdf_url=pdf_url,
        )



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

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
    try:
        results = client.fetch_articles(spec)
    except ArxivClientError as error:
        logger.error("Échec de la collecte : %s", error)
    else:
        for article in results[:5]:
            print(f"[{article.arxiv_id}] {article.title} ({article.primary_category()})")