"""
Utility modules for Agentic RAG System
"""

from .logging import setup_logger, get_logger
from .text_processing import (
    detect_topics,
    extract_medical_keywords,
    content_hash,
    deduplicate_documents,
    normalize_text,
    count_words,
    extract_sentences,
    detect_factual_claims,
    detect_hallucination_patterns
)

__all__ = [
    'setup_logger',
    'get_logger',
    'detect_topics',
    'extract_medical_keywords',
    'content_hash',
    'deduplicate_documents',
    'normalize_text',
    'count_words',
    'extract_sentences',
    'detect_factual_claims',
    'detect_hallucination_patterns'
]