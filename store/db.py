"""Connection to the history database.

Where the data goes, in this order:

1. ``connect(settings)`` with settings from the UI (``.streamlit/secrets.toml``
   section ``[database]``, or the Secrets box of Streamlit Community Cloud);
2. the environment variable ``RAILWAY_HVAC_DB_URL`` (a full SQLAlchemy URL);
3. otherwise a local SQLite file, ``_local/history.db`` (git-ignored), so the
   software works offline and the tests never need the internet.

The ``[database]`` section takes either one ``url`` or the separate fields,
which avoids escaping special characters of the password by hand::

    [database]
    host = "aws-0-eu-west-1.pooler.supabase.com"   # Supabase: Connect -> Session pooler
    port = 5432
    user = "postgres.<project ref>"
    password = "..."
    dbname = "postgres"

The tables are described once here (SQLAlchemy Core). On Postgres they must
already exist -- they are created by ``store/migrations/001_history.sql``,
which also adds the no-edit trigger and row level security. On SQLite they are
created here, with the same no-edit trigger.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DB = ROOT / "_local" / "history.db"
ENV_URL = "RAILWAY_HVAC_DB_URL"
MIGRATION = ROOT / "store" / "migrations" / "001_history.sql"

metadata = sa.MetaData()

_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")    # SQLite autoincrement needs INTEGER
_TEXT_LIST = sa.JSON().with_variant(postgresql.ARRAY(sa.Text()), "postgresql")

cards = sa.Table(
    "cards", metadata,
    sa.Column("id", _ID, primary_key=True, autoincrement=True),
    sa.Column("kind", sa.Text, nullable=False),
    sa.Column("card_id", sa.Text, nullable=False),
    sa.Column("version", sa.Integer, nullable=False),
    sa.Column("name", sa.Text, nullable=False),
    sa.Column("yaml_text", sa.Text, nullable=False),
    sa.Column("sha256", sa.Text, nullable=False),
    sa.Column("uploaded_by", sa.Text, nullable=False),
    sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("note", sa.Text, nullable=False, server_default=""),
    sa.CheckConstraint("kind in ('coach','unit')", name="cards_kind_check"),
    sa.CheckConstraint("version >= 1", name="cards_version_check"),
    sa.UniqueConstraint("kind", "card_id", "version"),
    sa.UniqueConstraint("kind", "card_id", "sha256"),
)

runs = sa.Table(
    "runs", metadata,
    sa.Column("id", _ID, primary_key=True, autoincrement=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("run_by", sa.Text, nullable=False),
    sa.Column("title", sa.Text, nullable=False, server_default=""),
    sa.Column("coach_card", _ID, sa.ForeignKey("cards.id"), nullable=False),
    sa.Column("unit_card", _ID, sa.ForeignKey("cards.id"), nullable=False),
    sa.Column("standards", _TEXT_LIST, nullable=False),
    sa.Column("assumption_pack", sa.Text),
    sa.Column("pack_yaml", sa.Text),
    sa.Column("sensors", sa.Text, nullable=False),
    sa.Column("software_commit", sa.Text, nullable=False),
    sa.Column("evidence_sha256", sa.Text, nullable=False),
    sa.Column("n_pass", sa.Integer, nullable=False, server_default="0"),
    sa.Column("n_fail", sa.Integer, nullable=False, server_default="0"),
    sa.Column("n_invalid", sa.Integer, nullable=False, server_default="0"),
    sa.Column("n_not_run", sa.Integer, nullable=False, server_default="0"),
)

run_results = sa.Table(
    "run_results", metadata,
    sa.Column("run_id", _ID, sa.ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True),
    sa.Column("position", sa.Integer, nullable=False),
    sa.Column("procedure", sa.Text, primary_key=True),
    sa.Column("standard", sa.Text, nullable=False),
    sa.Column("verdict", sa.Text, nullable=False),
    sa.Column("headline", sa.Text, nullable=False, server_default=""),
    sa.Column("reason", sa.Text, nullable=False, server_default=""),
    sa.Column("n_assumed", sa.Integer, nullable=False, server_default="0"),
    sa.Column("detail", sa.Text, nullable=False, server_default=""),
    sa.CheckConstraint("verdict in ('PASS','FAIL','INVALID','NOT RUN')",
                       name="run_results_verdict_check"),
)

_SQLITE_NO_EDIT = """
CREATE TRIGGER IF NOT EXISTS cards_no_update BEFORE UPDATE ON cards
BEGIN SELECT RAISE(ABORT, 'card versions cannot be edited; upload a new version'); END;
"""


class DatabaseNotReady(RuntimeError):
    """The database answers but the history tables are missing."""


def url_from_settings(settings: Mapping | None) -> sa.URL | None:
    """SQLAlchemy URL from a ``[database]`` settings section (None if empty)."""
    if not settings:
        return None
    if settings.get("url"):
        url = sa.make_url(str(settings["url"]))
        if url.drivername in ("postgres", "postgresql"):      # use psycopg 3
            url = url.set(drivername="postgresql+psycopg")
        return url
    if not settings.get("host"):
        return None
    return sa.URL.create(
        "postgresql+psycopg", username=settings.get("user", "postgres"),
        password=settings.get("password"), host=settings["host"],
        port=int(settings.get("port", 5432)), database=settings.get("dbname", "postgres"),
        query={"sslmode": str(settings.get("sslmode", "require"))})


def resolve_url(settings: Mapping | None = None) -> sa.URL:
    """Where the history goes: settings, then $RAILWAY_HVAC_DB_URL, then the local file."""
    url = url_from_settings(settings)
    if url is None and os.environ.get(ENV_URL):
        url = url_from_settings({"url": os.environ[ENV_URL]})
    if url is None:
        url = sa.URL.create("sqlite", database=str(LOCAL_DB))
    return url


def describe(url: sa.URL) -> str:
    """Short, password-free description for the interface."""
    if url.get_backend_name() == "sqlite":
        return "this computer only (local file)"
    host = url.host or ""
    return "team database (Supabase)" if "supabase" in host else f"team database ({host})"


_ENGINES: dict[str, sa.Engine] = {}


def engine_for(url: sa.URL) -> sa.Engine:
    """One engine per database, tables checked (Postgres) or created (SQLite)."""
    key = url.render_as_string(hide_password=False)
    if key in _ENGINES:
        return _ENGINES[key]
    if url.get_backend_name() == "sqlite":
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        eng = sa.create_engine(url)

        @sa.event.listens_for(eng, "connect")
        def _fk_on(dbapi_conn, _):                      # cascade deletes need this in SQLite
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        metadata.create_all(eng)
        with eng.begin() as c:
            c.exec_driver_sql(_SQLITE_NO_EDIT)
    else:
        # small pool: the Supabase free plan allows few connections per project
        eng = sa.create_engine(url, pool_size=2, max_overflow=2, pool_pre_ping=True,
                               pool_recycle=300, connect_args={"connect_timeout": 8})
        missing = [t for t in metadata.tables if not sa.inspect(eng).has_table(t)]
        if missing:
            eng.dispose()
            raise DatabaseNotReady(
                f"the database has no table(s) {', '.join(missing)}; run "
                f"{MIGRATION.relative_to(ROOT).as_posix()} on it first")
    _ENGINES[key] = eng
    return eng


def connect(settings: Mapping | None = None) -> sa.Engine:
    """Engine for the history database (see the module docstring for the order)."""
    return engine_for(resolve_url(settings))
