-- 01-extensions.sql
-- Run on first boot of an empty pathword_pgdata volume.
-- Enables pgvector in the primary 'pathword' database.
-- Postgres executes docker-entrypoint-initdb.d scripts in lexical order,
-- connected to POSTGRES_DB (pathword) — so this runs in the right database.

CREATE EXTENSION IF NOT EXISTS vector;
