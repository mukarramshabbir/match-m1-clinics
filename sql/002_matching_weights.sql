CREATE TABLE IF NOT EXISTS matching_weights (
    id              SERIAL PRIMARY KEY,
    profile_name    TEXT NOT NULL UNIQUE DEFAULT 'default',
    treatment       NUMERIC(5,2) NOT NULL DEFAULT 30.0,
    location        NUMERIC(5,2) NOT NULL DEFAULT 20.0,
    content         NUMERIC(5,2) NOT NULL DEFAULT 25.0,
    response_rate   NUMERIC(5,2) NOT NULL DEFAULT 15.0,
    agreement       NUMERIC(5,2) NOT NULL DEFAULT 10.0,
    source_url      TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO matching_weights (
    profile_name, treatment, location, content, response_rate, agreement, source_url
)
VALUES (
    'default', 30, 20, 25, 15, 10,
    'https://www.placidway.com/ai_tools/matching/weightage.php'
)
ON CONFLICT (profile_name) DO NOTHING;