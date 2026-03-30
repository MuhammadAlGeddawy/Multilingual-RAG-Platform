from pydantic import BaseModel
from typing import List, Optional

# --- Phase 2: Request Schema ---
class QuestionRequest(BaseModel):
    question: str
    session_id: str = "default_session"

# --- Phase 3: Enriched Metadata Schema ---
class SourceInfo(BaseModel):
    original_question: Optional[str] = "N/A"
    score: float
    domain: str = "General"      
    difficulty: str = "Medium"  

# --- Phase 2 & 3: Response Schema ---
class QuestionResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    latency_ms: float