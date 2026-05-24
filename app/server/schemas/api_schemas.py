"""API request schemas."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Payload accepted by POST /ingest."""

    raw_line: str = Field(..., description="Raw semicolon-separated signal line.")
