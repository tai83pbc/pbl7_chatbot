"""
Database Schema for Continuous Learning RAG System
Design for storing embeddings, knowledge base, and learning mechanisms
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, Boolean, ForeignKey, JSON, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import json
from pathlib import Path
import numpy as np

Base = declarative_base()


class KnowledgeBase(Base):
    """Main knowledge base table for storing document chunks"""
    __tablename__ = 'knowledge_base'

    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(Text, nullable=False)
    source = Column(String(255))  # Source file or dataset
    doc_type = Column(String(50))  # textbook, qa, medical_text, web_search
    chunk_id = Column(String(100))  # Original chunk identifier
    meta_data = Column(JSON)  # Additional metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)  # Soft delete flag
    confidence_score = Column(Float, default=0.0)  # Quality/confidence score
    learning_source = Column(String(50))  # initial, web_search, user_feedback, auto_expansion

    # Relationships
    embedding = relationship("Embedding", back_populates="document", uselist=False)
    feedback = relationship("DocumentFeedback", back_populates="document")

    def __repr__(self):
        return f"<KnowledgeBase(id={self.id}, source={self.source}, doc_type={self.doc_type})>"


class Embedding(Base):
    """Embedding vectors for semantic search"""
    __tablename__ = 'embeddings'

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('knowledge_base.id'), nullable=False)
    embedding_vector = Column(Text, nullable=False)  # Stored as JSON array
    model_name = Column(String(100))  # BAAI/bge-base-en-v1.5, etc.
    embedding_dim = Column(Integer)  # Dimension of embedding vector
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)

    # Relationships
    document = relationship("KnowledgeBase", back_populates="embedding")

    # Indexes for faster lookup
    __table_args__ = (
        Index('idx_document_id', 'document_id'),
        Index('idx_model_name', 'model_name'),
        Index('idx_is_active', 'is_active'),
    )

    def set_vector(self, vector: np.ndarray):
        """Convert numpy array to JSON string for storage"""
        self.embedding_vector = json.dumps(vector.tolist())
        self.embedding_dim = len(vector)

    def get_vector(self) -> np.ndarray:
        """Convert JSON string back to numpy array"""
        return np.array(json.loads(self.embedding_vector))

    def __repr__(self):
        return f"<Embedding(id={self.id}, document_id={self.document_id}, model={self.model_name})>"


class LearningLog(Base):
    """Track learning activities and knowledge base updates"""
    __tablename__ = 'learning_log'

    id = Column(Integer, primary_key=True, autoincrement=True)
    learning_type = Column(String(50))  # web_search, user_feedback, auto_expansion, manual_update
    source_query = Column(Text)  # Query that triggered learning
    documents_added = Column(Integer, default=0)
    documents_updated = Column(Integer, default=0)
    documents_removed = Column(Integer, default=0)
    confidence_improvement = Column(Float, default=0.0)
    processing_time = Column(Float)  # Time taken for learning operation
    status = Column(String(20))  # success, failed, partial
    error_message = Column(Text)
    meta_data = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<LearningLog(id={self.id}, type={self.learning_type}, status={self.status})>"


class QueryHistory(Base):
    """Track all queries for learning and analytics"""
    __tablename__ = 'query_history'

    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text, nullable=False)
    query_type = Column(String(50))  # medical, general, complex
    topic = Column(String(100))  # Detected medical topic
    retrieval_method = Column(String(50))  # hybrid, bm25, faiss, web_search
    documents_retrieved = Column(Integer, default=0)
    confidence_score = Column(Float, default=0.0)
    used_web_search = Column(Boolean, default=False)
    response_time = Column(Float)
    success = Column(Boolean, default=True)
    error_message = Column(Text)
    user_feedback = Column(String(20))  # positive, negative, neutral
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    retrieved_docs = relationship("RetrievedDocument", back_populates="query")
    generated_answer = relationship("GeneratedAnswer", back_populates="query", uselist=False)

    def __repr__(self):
        return f"<QueryHistory(id={self.id}, query={self.query[:50]}..., success={self.success})>"


class RetrievedDocument(Base):
    """Track which documents were retrieved for each query"""
    __tablename__ = 'retrieved_documents'

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_id = Column(Integer, ForeignKey('query_history.id'), nullable=False)
    document_id = Column(Integer, ForeignKey('knowledge_base.id'), nullable=False)
    retrieval_score = Column(Float)  # BM25, FAISS, or RRF score
    rank_position = Column(Integer)  # Position in retrieval results
    retrieval_method = Column(String(50))  # bm25, faiss, rerank
    is_used_in_answer = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    query = relationship("QueryHistory", back_populates="retrieved_docs")
    document = relationship("KnowledgeBase")

    __table_args__ = (
        Index('idx_query_id', 'query_id'),
        Index('idx_document_id', 'document_id'),
        Index('idx_retrieval_score', 'retrieval_score'),
    )

    def __repr__(self):
        return f"<RetrievedDocument(query_id={self.query_id}, doc_id={self.document_id}, score={self.retrieval_score})>"


class GeneratedAnswer(Base):
    """Track generated answers and their quality"""
    __tablename__ = 'generated_answers'

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_id = Column(Integer, ForeignKey('query_history.id'), nullable=False)
    answer = Column(Text, nullable=False)
    refined_answer = Column(Text)
    word_count = Column(Integer)
    sources_used = Column(JSON)  # List of source information
    faithfulness_score = Column(Float)  # RAGAS metric
    relevance_score = Column(Float)  # RAGAS metric
    clarity_score = Column(Float)  # RAGAS metric
    overall_quality = Column(Float)
    generation_time = Column(Float)
    refinement_time = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    query = relationship("QueryHistory", back_populates="generated_answer")

    def __repr__(self):
        return f"<GeneratedAnswer(id={self.id}, query_id={self.query_id}, quality={self.overall_quality})>"


class DocumentFeedback(Base):
    """User feedback on documents for continuous learning"""
    __tablename__ = 'document_feedback'

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('knowledge_base.id'), nullable=False)
    query_id = Column(Integer, ForeignKey('query_history.id'))
    feedback_type = Column(String(20))  # helpful, not_helpful, inaccurate, irrelevant
    feedback_score = Column(Integer)  # 1-5 rating
    user_comment = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    document = relationship("KnowledgeBase", back_populates="feedback")

    __table_args__ = (
        Index('idx_document_id', 'document_id'),
        Index('idx_feedback_type', 'feedback_type'),
    )

    def __repr__(self):
        return f"<DocumentFeedback(doc_id={self.document_id}, type={self.feedback_type}, score={self.feedback_score})>"


class WebSearchCache(Base):
    """Cache web search results for learning and efficiency"""
    __tablename__ = 'web_search_cache'

    id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(Text, nullable=False)
    query_hash = Column(String(64), unique=True)  # MD5 hash of query
    search_results = Column(JSON)  # Cached search results
    results_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime)
    last_used = Column(DateTime, default=datetime.utcnow)
    use_count = Column(Integer, default=0)

    __table_args__ = (
        Index('idx_query_hash', 'query_hash'),
        Index('idx_expires_at', 'expires_at'),
    )

    def __repr__(self):
        return f"<WebSearchCache(query={self.query[:30]}..., results={self.results_count})>"


class ModelPerformance(Base):
    """Track model performance for continuous improvement"""
    __tablename__ = 'model_performance'

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100))
    model_type = Column(String(50))  # embedding, retrieval, generation, reranking
    version = Column(String(50))
    metric_name = Column(String(50))  # mrr, ndcg, precision, recall, f1
    metric_value = Column(Float)
    test_dataset = Column(String(100))
    test_size = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index('idx_model_name', 'model_name'),
        Index('idx_metric_name', 'metric_name'),
        Index('idx_created_at', 'created_at'),
    )

    def __repr__(self):
        return f"<ModelPerformance(model={self.model_name}, metric={self.metric_name}, value={self.metric_value})>"


class SystemConfiguration(Base):
    """Store system configuration and parameters"""
    __tablename__ = 'system_configuration'

    id = Column(Integer, primary_key=True, autoincrement=True)
    config_key = Column(String(100), unique=True, nullable=False)
    config_value = Column(Text)
    config_type = Column(String(20))  # string, integer, float, boolean, json
    description = Column(Text)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<SystemConfiguration(key={self.config_key}, value={self.config_value})>"


class User(Base):
    """User accounts for authentication"""
    __tablename__ = 'users'

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(64), nullable=False)  # SHA256 hash
    role = Column(String(20), default='user')  # admin, user
    is_active = Column(Boolean, default=True)
    last_login = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    chat_conversations = relationship("ChatConversation", back_populates="user")

    __table_args__ = (
        Index('idx_username', 'username'),
    )

    def __repr__(self):
        return f"<User(id={self.id}, username={self.username}, role={self.role})>"


class ChatConversation(Base):
    """Chat conversation threads for user history"""
    __tablename__ = 'chat_conversations'

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey('users.id'), nullable=False)
    title = Column(String(255))  # Auto-generated from first query
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    user = relationship("User", back_populates="chat_conversations")
    messages = relationship("ChatMessage", back_populates="conversation", order_by="ChatMessage.created_at")

    __table_args__ = (
        Index('idx_chat_user_id', 'user_id'),
        Index('idx_chat_updated', 'updated_at'),
    )

    def __repr__(self):
        return f"<ChatConversation(id={self.id}, user_id={self.user_id}, title={self.title[:30]})>"


class ChatMessage(Base):
    """Individual messages in a chat conversation"""
    __tablename__ = 'chat_messages'

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey('chat_conversations.id'), nullable=False)
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    query_id = Column(Integer, ForeignKey('query_history.id'))  # Link to RAG query
    sources = Column(JSON)  # Store sources for display
    sources_used = Column(JSON)  # Sources from generation
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    conversation = relationship("ChatConversation", back_populates="messages")

    __table_args__ = (
        Index('idx_message_conversation', 'conversation_id'),
        Index('idx_message_created', 'created_at'),
    )

    def __repr__(self):
        return f"<ChatMessage(id={self.id}, conversation_id={self.conversation_id}, role={self.role})>"


def init_database(db_path: str = "sqlite:///medical_rag_learning.db"):
    """Initialize database with all tables"""
    engine = create_engine(db_path)
    Base.metadata.create_all(engine, checkfirst=True)
    return engine


def get_session(engine):
    """Create database session"""
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


if __name__ == "__main__":
    # Initialize database
    db_path = "sqlite:///data/medical_rag_learning.db"
    Path("data").mkdir(exist_ok=True)

    engine = init_database(db_path)
    print(f"Database initialized at: {db_path}")
    print("Tables created:")
    for table_name in Base.metadata.tables.keys():
        print(f"  - {table_name}")