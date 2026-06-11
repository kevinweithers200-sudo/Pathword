-- 02-langfuse-db.sql
-- Run on first boot of an empty pathword_pgdata volume.
-- Creates the secondary 'langfuse' database used by the observability profile
-- (langfuse service, §3.5.1).
--
-- CREATE DATABASE cannot run inside a transaction block, so it must be kept
-- in a separate file from other statements (Postgres init scripts run each
-- file as a single implicit transaction except for non-transactional DDL).

CREATE DATABASE langfuse;
