import os

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine

from app.infrastructure.db import Base

load_dotenv(".env")
engine = create_engine(context.config.attributes.get("url") or os.environ["DATABASE_URL"])
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
