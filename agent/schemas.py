"""
Structured output models — direct application of the "LLM Structured Output
Using Pydantic" lecture. Turning the agent's final answer into a typed
object is what lets a real frontend render clickable file links / confidence
indicators instead of just dumping raw text.
"""
from pydantic import BaseModel, Field


class FileReference(BaseModel):
    path: str = Field(description="File path relative to the repo root")
    start_line: int | None = Field(default=None, description="Start line of the referenced code, if known")
    end_line: int | None = Field(default=None, description="End line of the referenced code, if known")


class CodeAnswer(BaseModel):
    answer: str = Field(description="The natural-language answer to the user's question")
    referenced_files: list[FileReference] = Field(
        default_factory=list,
        description="Files the answer is grounded in"
    )
    confidence: float = Field(
        description="0.0-1.0 confidence that the answer is accurate based on retrieved context"
    )
    needs_clarification: bool = Field(
        default=False,
        description="True if the question was too ambiguous to answer confidently"
    )
