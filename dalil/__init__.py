"""Dalil — evidence-grounded bilingual RAG with an offline evaluation harness."""
__version__ = "1.0.0"

from .engine import Engine  # noqa: E402,F401
from .pipeline import AnswerResult, Status  # noqa: E402,F401

__all__ = ["Engine", "AnswerResult", "Status", "__version__"]
