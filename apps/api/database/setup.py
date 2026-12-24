from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from apps.api.config import config
from apps.api.database.tables import BaseClass

DATABASE_URL = config.env.database_url

engine = create_async_engine(
    DATABASE_URL,
    echo=config.database.echo,
    pool_pre_ping=config.database.pool_pre_ping,
    pool_size=config.database.pool_size,
    max_overflow=config.database.max_overflow,
)

SessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=config.database.expire_on_commit,
    autoflush=config.database.autoflush,
)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(BaseClass.metadata.create_all)
