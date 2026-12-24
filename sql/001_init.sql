CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS providers (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    type            TEXT NOT NULL DEFAULT 'clinic',
    url             TEXT NOT NULL DEFAULT '',
    city            TEXT NOT NULL DEFAULT '',
    country         TEXT NOT NULL DEFAULT '',
    corporate_id    TEXT NOT NULL DEFAULT '',
    agreement_type  TEXT NOT NULL DEFAULT 'Basic',
    response_rate   NUMERIC(5,2) NOT NULL DEFAULT 70.0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS provider_treatments (
    provider_id     TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
    treatment_name  TEXT NOT NULL,
    subtreatments   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (provider_id, treatment_name)
);

CREATE TABLE IF NOT EXISTS provider_embeddings (
    provider_id     TEXT PRIMARY KEY REFERENCES providers(id) ON DELETE CASCADE,
    content_hash    TEXT NOT NULL,
    embedding       vector(768) NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_providers_city_country
    ON providers (LOWER(city), LOWER(country));

CREATE INDEX IF NOT EXISTS idx_provider_treatments_name
    ON provider_treatments (LOWER(treatment_name));