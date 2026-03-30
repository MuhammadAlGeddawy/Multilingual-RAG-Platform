import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Create data directory if it doesn't exist to avoid "file not found" errors
if not os.path.exists("data"):
    os.makedirs("data")

SQLALCHEMY_DATABASE_URL = "sqlite:///./data/rag_app.db"

# connect_args={"check_same_thread": False} is only needed for SQLite
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)