\getenv toolbox_password TOOLBOX_DB_PASSWORD

CREATE ROLE toolbox_user
    WITH LOGIN PASSWORD :'toolbox_password';

REVOKE CONNECT, TEMPORARY
ON DATABASE banking_db FROM PUBLIC;

GRANT CONNECT
ON DATABASE banking_db TO toolbox_user;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;

GRANT USAGE
ON SCHEMA public TO toolbox_user;

GRANT SELECT
ON ALL TABLES IN SCHEMA public TO toolbox_user;

ALTER DEFAULT PRIVILEGES IN SCHEMA public
GRANT SELECT ON TABLES TO toolbox_user;

ALTER ROLE toolbox_user
SET default_transaction_read_only = on;

ALTER ROLE toolbox_user
SET statement_timeout = '10s';

ALTER ROLE toolbox_user IN DATABASE banking_db
SET default_transaction_read_only = on;

ALTER ROLE toolbox_user IN DATABASE banking_db
SET lock_timeout = '2s';