-- ============================================================================
-- schema.sql
--
-- Schéma relationnel de la base de veille scientifique (section 2.2 du rapport).
-- Moteur cible : SQLite 3.
--
-- Conventions :
--   - Toutes les clés primaires sont explicites (pas de ROWID implicite caché).
--   - Les relations many-to-many sont matérialisées par des tables de jonction.
--   - PRAGMA foreign_keys doit être activé par la couche applicative
--     (SQLite ne l'active pas par défaut, contrairement à PostgreSQL).
-- ============================================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------------------
-- Table : publications
-- Une ligne = un article arXiv. Clé primaire naturelle = identifiant arXiv,
-- déjà unique par construction de l'API (pas d'auto-incrément artificiel).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS publications (
    arxiv_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    abstract        TEXT NOT NULL,
    published_at    TEXT NOT NULL,  -- format ISO 8601 : YYYY-MM-DDTHH:MM:SS
    updated_at      TEXT NOT NULL,
    doi             TEXT,
    pdf_url         TEXT NOT NULL,
    collected_at    TEXT NOT NULL DEFAULT (datetime('now')),

    CHECK (length(arxiv_id) > 0),
    CHECK (length(title) > 0)
);

-- ----------------------------------------------------------------------------
-- Table : authors
-- Une ligne = un auteur distinct. Évite la duplication de noms entre articles
-- (violation de la 1NF si les auteurs étaient stockés en chaîne concaténée).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS authors (
    author_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name       TEXT NOT NULL UNIQUE,

    CHECK (length(full_name) > 0)
);

-- ----------------------------------------------------------------------------
-- Table de jonction : publication_authors
-- Matérialise la relation many-to-many publications <-> authors.
-- author_position préserve l'ordre de signature (premier auteur, etc.),
-- information sémantiquement significative en bibliométrie.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS publication_authors (
    arxiv_id        TEXT NOT NULL,
    author_id       INTEGER NOT NULL,
    author_position INTEGER NOT NULL,

    PRIMARY KEY (arxiv_id, author_id),
    FOREIGN KEY (arxiv_id) REFERENCES publications(arxiv_id) ON DELETE CASCADE,
    FOREIGN KEY (author_id) REFERENCES authors(author_id) ON DELETE CASCADE,

    CHECK (author_position >= 0)
);

-- ----------------------------------------------------------------------------
-- Table : categories
-- Référentiel des catégories arXiv (cs.LG, cs.AI, cs.HC, eess.SP, etc.).
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS categories (
    category_code   TEXT PRIMARY KEY,  -- ex: "cs.LG"

    CHECK (length(category_code) > 0)
);

-- ----------------------------------------------------------------------------
-- Table de jonction : publication_categories
-- is_primary distingue la catégorie principale (au sens arXiv) des catégories
-- secondaires. Cette information, calculée en Python via
-- ArxivArticle.is_primarily_in_scope(), est persistée ici pour éviter un
-- recalcul à chaque requête et pour permettre des filtres SQL directs.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS publication_categories (
    arxiv_id        TEXT NOT NULL,
    category_code   TEXT NOT NULL,
    is_primary      INTEGER NOT NULL DEFAULT 0,  -- 0 = secondaire, 1 = primaire

    PRIMARY KEY (arxiv_id, category_code),
    FOREIGN KEY (arxiv_id) REFERENCES publications(arxiv_id) ON DELETE CASCADE,
    FOREIGN KEY (category_code) REFERENCES categories(category_code) ON DELETE CASCADE,

    CHECK (is_primary IN (0, 1))
);

-- ----------------------------------------------------------------------------
-- Table : topics
-- Vide à ce stade du projet (sections 2.1/2.2). Peuplée au chapitre 5 par le
-- clustering non-supervisé (HDBSCAN). Modélisée dès maintenant pour ne pas
-- nécessiter de migration de schéma ultérieure.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS topics (
    topic_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    label           TEXT NOT NULL,        -- ex: "Activity Recognition in Smart Homes"
    method          TEXT NOT NULL,        -- ex: "HDBSCAN+UMAP", traçabilité méthodo
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),

    CHECK (length(label) > 0)
);

-- ----------------------------------------------------------------------------
-- Table de jonction : publication_topics
-- assignment_score : score d'appartenance continu (ex: probabilité HDBSCAN),
-- préférable à une simple affectation booléenne car le clustering souple
-- ("soft clustering") produit des scores et non des affectations strictes.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS publication_topics (
    arxiv_id          TEXT NOT NULL,
    topic_id          INTEGER NOT NULL,
    assignment_score  REAL NOT NULL,

    PRIMARY KEY (arxiv_id, topic_id),
    FOREIGN KEY (arxiv_id) REFERENCES publications(arxiv_id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES topics(topic_id) ON DELETE CASCADE,

    CHECK (assignment_score >= 0.0 AND assignment_score <= 1.0)
);

-- ----------------------------------------------------------------------------
-- Table : relevance_judgments
-- Annotation manuelle de pertinence, nécessaire au protocole d'évaluation
-- du moteur de ranking (chapitre 4 : NDCG, MAP). Une publication peut avoir
-- plusieurs jugements si plusieurs annotateurs interviennent (accord
-- inter-annotateur), d'où l'absence de contrainte d'unicité sur arxiv_id seul.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS relevance_judgments (
    judgment_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id        TEXT NOT NULL,
    relevance_score INTEGER NOT NULL,  -- échelle binaire {0,1} ou graduée {0,1,2}
    annotator       TEXT NOT NULL,
    judged_at       TEXT NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (arxiv_id) REFERENCES publications(arxiv_id) ON DELETE CASCADE,
    CHECK (relevance_score >= 0 AND relevance_score <= 2)
);

-- ----------------------------------------------------------------------------
-- Index pour les requêtes fréquentes (analyse exploratoire, chapitre 3)
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_publications_published_at
    ON publications(published_at);

CREATE INDEX IF NOT EXISTS idx_publication_categories_category
    ON publication_categories(category_code);

CREATE INDEX IF NOT EXISTS idx_relevance_judgments_arxiv_id
    ON relevance_judgments(arxiv_id);