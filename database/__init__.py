"""
Database module for Continuous Learning RAG System
"""

from .schema import Base, KnowledgeBase, Embedding, LearningLog
from .manager import DatabaseManager, get_database_manager

__all__ = [
    'Base',
    'KnowledgeBase',
    'Embedding',
    'LearningLog',
    'DatabaseManager',
    'get_database_manager'
]