from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
import datetime

Base = declarative_base()

class ChatSession(Base):
    __tablename__ = "sessions"
    id = Column(String(50), primary_key=True)  # UUID
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class QueryLog(Base):
    __tablename__ = "query_logs"
    id = Column(Integer, primary_key=True)
    session_id = Column(String(50), ForeignKey("sessions.id")) # Link to context
    question = Column(Text)  # Changed to Text for long queries
    rewritten_query = Column(Text) # For Phase 2: Query Expansion tracking
    answer = Column(Text)
    
    # Metadata Analytics (Phase 3 Requirements)
    top_domain = Column(String(50))      # e.g., "Entertainment"
    avg_difficulty = Column(String(50))  # e.g., "Easy"
    latency_ms = Column(Float)
    
    # Retrieval Metrics
    top_score = Column(Float)            # Highest similarity score found
    created_at = Column(DateTime, default=datetime.datetime.utcnow)