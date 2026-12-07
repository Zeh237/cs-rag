from typing import AsyncGenerator

from sqlalchemy import create_engine, event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Session

from app.core.config import settings

engine = create_async_engine(settings.DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

if engine.url.get_backend_name() == "sqlite":

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

DEFAULT_DEPARTMENTS: tuple[tuple[str, str], ...] = (("Computer Science", "computer-science"),)


class Base(DeclarativeBase):
    pass


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_eval_vote_judge_column)
        await conn.run_sync(_ensure_message_sources_column)
    await _seed_default_departments()


async def _seed_default_departments() -> None:
    from app.db.models import Department

    async with AsyncSessionLocal() as session:
        for name, slug in DEFAULT_DEPARTMENTS:
            existing = await session.execute(select(Department.id).where(Department.slug == slug))
            if existing.scalar_one_or_none() is None:
                session.add(Department(name=name, slug=slug))
        await session.commit()


def sync_database_url() -> str:
    """Synchronous SQLAlchemy URL for scripts that run outside the async app."""
    return settings.DATABASE_URL.replace("+aiosqlite", "")


def get_or_create_department(name: str, slug: str) -> int:
    """Return the department id, creating the row (and tables) if needed."""
    from app.db.models import Base, Department

    sync_engine = create_engine(sync_database_url(), future=True)
    Base.metadata.create_all(sync_engine)
    with Session(sync_engine) as session:
        department = session.execute(select(Department).where(Department.slug == slug)).scalar_one_or_none()
        if department is None:
            department = Department(name=name, slug=slug)
            session.add(department)
            session.commit()
            session.refresh(department)
        return department.id


def _ensure_eval_vote_judge_column(connection) -> None:
    from sqlalchemy import text as sa_text

    try:
        connection.execute(sa_text("ALTER TABLE eval_votes ADD COLUMN judge VARCHAR(128)"))
    except Exception:
        pass


def _ensure_message_sources_column(connection) -> None:
    from sqlalchemy import text as sa_text

    try:
        connection.execute(sa_text("ALTER TABLE messages ADD COLUMN sources JSON"))
    except Exception:
        pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
