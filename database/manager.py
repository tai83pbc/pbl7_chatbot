"""
Database Manager for Continuous Learning RAG System
Handles database operations for embeddings, knowledge base, and learning
"""

import json
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from sqlalchemy import create_engine, desc, and_, or_
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from .schema import (
    Base, KnowledgeBase, Embedding, LearningLog, QueryHistory,
    RetrievedDocument, GeneratedAnswer, DocumentFeedback, WebSearchCache,
    ModelPerformance, SystemConfiguration, ChatConversation, ChatMessage
)


class DatabaseManager:
    """Main database manager for continuous learning RAG system"""

    def __init__(self, db_path: str = "sqlite:///data/medical_rag_learning.db"):
        """
        Initialize database manager

        Args:
            db_path: Database connection string
        """
        self.db_path = db_path
        self.engine = None
        self.SessionLocal = None
        self._initialized = False

    def initialize(self):
        """Initialize database connection and create tables"""
        if self._initialized:
            return

        # Create data directory if it doesn't exist
        db_file = self.db_path.replace("sqlite:///", "")
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)

        # Create engine with connection pooling
        self.engine = create_engine(
            self.db_path,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=False
        )

        # Create all tables
        try:
            Base.metadata.create_all(self.engine, checkfirst=True)
        except Exception as e:
            # Ignore index already exists errors
            if "already exists" not in str(e):
                raise

        # Create session factory
        self.SessionLocal = sessionmaker(bind=self.engine)

        self._initialized = True
        print(f"Database initialized: {self.db_path}")

    def get_session(self) -> Session:
        """Get database session"""
        if not self._initialized:
            self.initialize()
        return self.SessionLocal()

    # ==================== KNOWLEDGE BASE OPERATIONS ====================

    def add_document(
        self,
        content: str,
        source: str,
        doc_type: str,
        chunk_id: str = None,
        metadata: Dict = None,
        learning_source: str = "initial"
    ) -> int:
        """
        Add document to knowledge base

        Args:
            content: Document content
            source: Source file or dataset
            doc_type: Type of document (textbook, qa, medical_text, web_search)
            chunk_id: Original chunk identifier
            metadata: Additional metadata
            learning_source: How this document was added

        Returns:
            Document ID
        """
        session = self.get_session()
        try:
            doc = KnowledgeBase(
                content=content,
                source=source,
                doc_type=doc_type,
                chunk_id=chunk_id,
                metadata=metadata or {},
                learning_source=learning_source,
                created_at=datetime.utcnow()
            )
            session.add(doc)
            session.commit()
            session.refresh(doc)
            return doc.id
        finally:
            session.close()

    def add_embedding(
        self,
        document_id: int,
        embedding_vector: np.ndarray,
        model_name: str = "BAAI/bge-base-en-v1.5"
    ) -> int:
        """
        Add embedding for a document

        Args:
            document_id: ID of the document
            embedding_vector: Embedding vector as numpy array
            model_name: Name of the embedding model

        Returns:
            Embedding ID
        """
        session = self.get_session()
        try:
            embedding = Embedding(
                document_id=document_id,
                model_name=model_name,
                embedding_dim=len(embedding_vector),
                created_at=datetime.utcnow()
            )
            embedding.set_vector(embedding_vector)
            session.add(embedding)
            session.commit()
            session.refresh(embedding)
            return embedding.id
        finally:
            session.close()

    def get_document_embedding(self, document_id: int) -> Optional[np.ndarray]:
        """
        Get embedding vector for a document

        Args:
            document_id: ID of the document

        Returns:
            Embedding vector or None if not found
        """
        session = self.get_session()
        try:
            embedding = session.query(Embedding).filter(
                and_(
                    Embedding.document_id == document_id,
                    Embedding.is_active == True
                )
            ).first()

            if embedding:
                return embedding.get_vector()
            return None
        finally:
            session.close()

    def get_all_embeddings(self, model_name: str = None, limit: int = None) -> List[Tuple[int, np.ndarray]]:
        """
        Get all embeddings for vector search

        Args:
            model_name: Filter by model name
            limit: Maximum number of embeddings to return

        Returns:
            List of (document_id, embedding_vector) tuples
        """
        session = self.get_session()
        try:
            query = session.query(Embedding).filter(Embedding.is_active == True)

            if model_name:
                query = query.filter(Embedding.model_name == model_name)

            if limit:
                query = query.limit(limit)

            embeddings = query.all()

            return [(emb.document_id, emb.get_vector()) for emb in embeddings]
        finally:
            session.close()

    def get_documents_by_ids(self, document_ids: List[int]) -> List[Dict[str, Any]]:
        """
        Get documents by their IDs

        Args:
            document_ids: List of document IDs

        Returns:
            List of document dictionaries
        """
        session = self.get_session()
        try:
            documents = session.query(KnowledgeBase).filter(
                and_(
                    KnowledgeBase.id.in_(document_ids),
                    KnowledgeBase.is_active == True
                )
            ).all()

            return [
                {
                    'id': doc.id,
                    'content': doc.content,
                    'source': doc.source,
                    'doc_type': doc.doc_type,
                    'chunk_id': doc.chunk_id,
                    'metadata': doc.meta_data,
                    'confidence_score': doc.confidence_score,
                    'learning_source': doc.learning_source
                }
                for doc in documents
            ]
        finally:
            session.close()

    # ==================== LEARNING OPERATIONS ====================

    def log_learning_activity(
        self,
        learning_type: str,
        source_query: str = None,
        documents_added: int = 0,
        documents_updated: int = 0,
        documents_removed: int = 0,
        confidence_improvement: float = 0.0,
        processing_time: float = 0.0,
        status: str = "success",
        error_message: str = None,
        metadata: Dict = None
    ) -> int:
        """
        Log a learning activity

        Args:
            learning_type: Type of learning activity
            source_query: Query that triggered learning
            documents_added: Number of documents added
            documents_updated: Number of documents updated
            documents_removed: Number of documents removed
            confidence_improvement: Improvement in confidence scores
            processing_time: Time taken for learning operation
            status: Status of learning operation
            error_message: Error message if failed
            metadata: Additional metadata

        Returns:
            Learning log ID
        """
        session = self.get_session()
        try:
            log = LearningLog(
                learning_type=learning_type,
                source_query=source_query,
                documents_added=documents_added,
                documents_updated=documents_updated,
                documents_removed=documents_removed,
                confidence_improvement=confidence_improvement,
                processing_time=processing_time,
                status=status,
                error_message=error_message,
                metadata=metadata or {},
                created_at=datetime.utcnow()
            )
            session.add(log)
            session.commit()
            session.refresh(log)
            return log.id
        finally:
            session.close()

    def get_recent_learning_activities(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent learning activities"""
        session = self.get_session()
        try:
            logs = session.query(LearningLog).order_by(
                desc(LearningLog.created_at)
            ).limit(limit).all()

            return [
                {
                    'id': log.id,
                    'learning_type': log.learning_type,
                    'source_query': log.source_query,
                    'documents_added': log.documents_added,
                    'documents_updated': log.documents_updated,
                    'documents_removed': log.documents_removed,
                    'confidence_improvement': log.confidence_improvement,
                    'processing_time': log.processing_time,
                    'status': log.status,
                    'created_at': log.created_at.isoformat()
                }
                for log in logs
            ]
        finally:
            session.close()

    # ==================== QUERY OPERATIONS ====================

    def save_query(
        self,
        query: str,
        query_type: str = "general",
        topic: str = None,
        retrieval_method: str = "hybrid",
        documents_retrieved: int = 0,
        confidence_score: float = 0.0,
        used_web_search: bool = False,
        response_time: float = 0.0,
        success: bool = True,
        error_message: str = None
    ) -> int:
        """
        Save query to history

        Args:
            query: User query
            query_type: Type of query
            topic: Detected topic
            retrieval_method: Method used for retrieval
            documents_retrieved: Number of documents retrieved
            confidence_score: Confidence score
            used_web_search: Whether web search was used
            response_time: Response time
            success: Whether query was successful
            error_message: Error message if failed

        Returns:
            Query ID
        """
        session = self.get_session()
        try:
            query_record = QueryHistory(
                query=query,
                query_type=query_type,
                topic=topic,
                retrieval_method=retrieval_method,
                documents_retrieved=documents_retrieved,
                confidence_score=confidence_score,
                used_web_search=used_web_search,
                response_time=response_time,
                success=success,
                error_message=error_message,
                created_at=datetime.utcnow()
            )
            session.add(query_record)
            session.commit()
            session.refresh(query_record)
            return query_record.id
        finally:
            session.close()

    def save_retrieved_documents(
        self,
        query_id: int,
        retrieved_docs: List[Dict[str, Any]]
    ) -> None:
        """
        Save retrieved documents for a query

        Args:
            query_id: ID of the query
            retrieved_docs: List of retrieved documents with scores
        """
        session = self.get_session()
        try:
            for rank, doc in enumerate(retrieved_docs):
                # Get document content and metadata
                content = doc.get('content', '')
                metadata = doc.get('metadata', doc.get('meta_data', {}))

                # Try to find existing document by content
                existing_doc = session.query(KnowledgeBase).filter(
                    and_(
                        KnowledgeBase.content == content,
                        KnowledgeBase.is_active == True
                    )
                ).first()

                # Create document if not found
                if existing_doc:
                    document_id = existing_doc.id
                else:
                    # Create new document
                    new_doc = KnowledgeBase(
                        content=content,
                        source=metadata.get('source', 'retrieval'),
                        doc_type=metadata.get('type', 'retrieved'),
                        chunk_id=metadata.get('chunk_id'),
                        meta_data=metadata,
                        learning_source='retrieval',
                        created_at=datetime.utcnow()
                    )
                    session.add(new_doc)
                    session.flush()  # Get the ID without committing
                    document_id = new_doc.id

                # Save retrieved document
                retrieved_doc = RetrievedDocument(
                    query_id=query_id,
                    document_id=document_id,
                    retrieval_score=doc.get('score', 0.0),
                    rank_position=rank + 1,
                    retrieval_method=doc.get('method', 'hybrid'),
                    is_used_in_answer=doc.get('used', False),
                    created_at=datetime.utcnow()
                )
                session.add(retrieved_doc)

            session.commit()
        finally:
            session.close()

    def save_generated_answer(
        self,
        query_id: int,
        answer: str,
        refined_answer: str = None,
        word_count: int = 0,
        sources_used: List[Dict] = None,
        faithfulness_score: float = 0.0,
        relevance_score: float = 0.0,
        clarity_score: float = 0.0,
        overall_quality: float = 0.0,
        generation_time: float = 0.0,
        refinement_time: float = 0.0
    ) -> int:
        """
        Save generated answer

        Args:
            query_id: ID of the query
            answer: Generated answer
            refined_answer: Refined answer
            word_count: Word count
            sources_used: Sources used
            faithfulness_score: Faithfulness score
            relevance_score: Relevance score
            clarity_score: Clarity score
            overall_quality: Overall quality score
            generation_time: Generation time
            refinement_time: Refinement time

        Returns:
            Answer ID
        """
        session = self.get_session()
        try:
            answer_record = GeneratedAnswer(
                query_id=query_id,
                answer=answer,
                refined_answer=refined_answer,
                word_count=word_count,
                sources_used=sources_used or [],
                faithfulness_score=faithfulness_score,
                relevance_score=relevance_score,
                clarity_score=clarity_score,
                overall_quality=overall_quality,
                generation_time=generation_time,
                refinement_time=refinement_time,
                created_at=datetime.utcnow()
            )
            session.add(answer_record)
            session.commit()
            session.refresh(answer_record)
            return answer_record.id
        finally:
            session.close()

    def update_query_stats(
        self,
        query_id: int,
        response_time: float = 0.0,
        confidence_score: float = 0.0,
        documents_retrieved: int = 0,
        used_web_search: bool = False,
        faithfulness_score: float = 0.0,
        relevance_score: float = 0.0,
        clarity_score: float = 0.0,
        topic: str = None
    ) -> None:
        """
        Update query stats after processing

        Args:
            query_id: ID of the query
            response_time: Response time in seconds
            confidence_score: Confidence score
            documents_retrieved: Number of documents retrieved
            used_web_search: Whether web search was used
            faithfulness_score: Faithfulness score from evaluation
            relevance_score: Relevance score from evaluation
            clarity_score: Clarity score from evaluation
            topic: Detected topic
        """
        session = self.get_session()
        try:
            query_record = session.query(QueryHistory).filter(
                QueryHistory.id == query_id
            ).first()

            if query_record:
                query_record.response_time = response_time
                query_record.confidence_score = confidence_score
                query_record.documents_retrieved = documents_retrieved
                query_record.used_web_search = used_web_search
                if topic:
                    query_record.topic = topic
                session.commit()
        finally:
            session.close()

    def update_query_response_time(self, query_id: int, response_time: float) -> None:
        """
        Update query response time

        Args:
            query_id: ID of the query
            response_time: Response time in seconds
        """
        session = self.get_session()
        try:
            query_record = session.query(QueryHistory).filter(
                QueryHistory.id == query_id
            ).first()

            if query_record:
                query_record.response_time = response_time
                session.commit()
        finally:
            session.close()

    # ==================== WEB SEARCH CACHE ====================

    def cache_web_search(
        self,
        query: str,
        search_results: List[Dict[str, Any]],
        ttl_hours: int = 24
    ) -> None:
        """
        Cache web search results

        Args:
            query: Search query
            search_results: Search results to cache
            ttl_hours: Time to live in hours
        """
        import hashlib

        session = self.get_session()
        try:
            query_hash = hashlib.md5(query.encode()).hexdigest()
            expires_at = datetime.utcnow() + timedelta(hours=ttl_hours)

            cache_entry = WebSearchCache(
                query=query,
                query_hash=query_hash,
                search_results=search_results,
                results_count=len(search_results),
                expires_at=expires_at,
                last_used=datetime.utcnow(),
                use_count=1,
                created_at=datetime.utcnow()
            )

            session.merge(cache_entry)  # Insert or update
            session.commit()
        finally:
            session.close()

    def get_cached_web_search(self, query: str) -> Optional[List[Dict[str, Any]]]:
        """
        Get cached web search results

        Args:
            query: Search query

        Returns:
            Cached search results or None if not found/expired
        """
        import hashlib

        session = self.get_session()
        try:
            query_hash = hashlib.md5(query.encode()).hexdigest()

            # Clean expired entries first
            session.query(WebSearchCache).filter(
                WebSearchCache.expires_at < datetime.utcnow()
            ).delete()

            # Get cached result
            cache_entry = session.query(WebSearchCache).filter(
                and_(
                    WebSearchCache.query_hash == query_hash,
                    WebSearchCache.expires_at > datetime.utcnow()
                )
            ).first()

            if cache_entry:
                # Update usage stats
                cache_entry.last_used = datetime.utcnow()
                cache_entry.use_count += 1
                session.commit()

                return cache_entry.search_results

            return None
        finally:
            session.close()

    # ==================== STATISTICS ====================

    def get_statistics(self) -> Dict[str, Any]:
        """Get system statistics"""
        session = self.get_session()
        try:
            # Knowledge base stats
            total_docs = session.query(KnowledgeBase).filter(
                KnowledgeBase.is_active == True
            ).count()

            total_embeddings = session.query(Embedding).filter(
                Embedding.is_active == True
            ).count()

            # Query stats
            total_queries = session.query(QueryHistory).count()
            successful_queries = session.query(QueryHistory).filter(
                QueryHistory.success == True
            ).count()

            # Learning stats
            recent_learning = session.query(LearningLog).filter(
                LearningLog.created_at > datetime.utcnow() - timedelta(days=7)
            ).count()

            # Performance stats
            avg_response_time = session.query(
                QueryHistory.response_time
            ).filter(
                and_(
                    QueryHistory.success == True,
                    QueryHistory.response_time > 0
                )
            ).all()

            avg_time = np.mean([t[0] for t in avg_response_time]) if avg_response_time else 0.0

            return {
                'knowledge_base': {
                    'total_documents': total_docs,
                    'total_embeddings': total_embeddings,
                    'documents_by_type': self._get_docs_by_type(session)
                },
                'queries': {
                    'total_queries': total_queries,
                    'successful_queries': successful_queries,
                    'success_rate': successful_queries / total_queries if total_queries > 0 else 0.0,
                    'average_response_time': avg_time
                },
                'learning': {
                    'recent_learning_activities': recent_learning,
                    'learning_by_type': self._get_learning_by_type(session)
                },
                'web_search': {
                    'total_cached': session.query(WebSearchCache).count()
                }
            }
        finally:
            session.close()

    def _get_docs_by_type(self, session: Session) -> Dict[str, int]:
        """Get document count by type"""
        from sqlalchemy import func

        results = session.query(
            KnowledgeBase.doc_type,
            func.count(KnowledgeBase.id)
        ).filter(
            KnowledgeBase.is_active == True
        ).group_by(KnowledgeBase.doc_type).all()

        return {doc_type: count for doc_type, count in results}

    def _get_learning_by_type(self, session: Session) -> Dict[str, int]:
        """Get learning activities by type"""
        from sqlalchemy import func

        results = session.query(
            LearningLog.learning_type,
            func.count(LearningLog.id)
        ).filter(
            LearningLog.created_at > datetime.utcnow() - timedelta(days=7)
        ).group_by(LearningLog.learning_type).all()

        return {learning_type: count for learning_type, count in results}

    # ==================== CHAT CONVERSATION OPERATIONS ====================

    def create_conversation(self, user_id: int, title: str = None) -> int:
        """
        Create a new chat conversation

        Args:
            user_id: ID of the user
            title: Optional title (auto-generated if not provided)

        Returns:
            Conversation ID
        """
        session = self.get_session()
        try:
            conversation = ChatConversation(
                user_id=user_id,
                title=title or "New Conversation",
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow()
            )
            session.add(conversation)
            session.commit()
            session.refresh(conversation)
            return conversation.id
        finally:
            session.close()

    def get_conversations(self, user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get all conversations for a user

        Args:
            user_id: ID of the user
            limit: Maximum number of conversations to return

        Returns:
            List of conversation dictionaries
        """
        session = self.get_session()
        try:
            conversations = session.query(ChatConversation).filter(
                ChatConversation.user_id == user_id
            ).order_by(desc(ChatConversation.updated_at)).limit(limit).all()

            return [
                {
                    'id': conv.id,
                    'user_id': conv.user_id,
                    'title': conv.title,
                    'created_at': conv.created_at.isoformat(),
                    'updated_at': conv.updated_at.isoformat(),
                    'message_count': len(conv.messages)
                }
                for conv in conversations
            ]
        finally:
            session.close()

    def get_conversation(self, conversation_id: int, user_id: int = None) -> Optional[Dict[str, Any]]:
        """
        Get a single conversation

        Args:
            conversation_id: ID of the conversation
            user_id: Optional user ID for authorization

        Returns:
            Conversation dictionary or None
        """
        session = self.get_session()
        try:
            query = session.query(ChatConversation).filter(
                ChatConversation.id == conversation_id
            )
            if user_id:
                query = query.filter(ChatConversation.user_id == user_id)

            conv = query.first()
            if not conv:
                return None

            return {
                'id': conv.id,
                'user_id': conv.user_id,
                'title': conv.title,
                'created_at': conv.created_at.isoformat(),
                'updated_at': conv.updated_at.isoformat(),
                'messages': [
                    {
                        'id': msg.id,
                        'role': msg.role,
                        'content': msg.content,
                        'sources': msg.sources,
                        'sources_used': msg.sources_used,
                        'query_id': msg.query_id,
                        'created_at': msg.created_at.isoformat()
                    }
                    for msg in conv.messages
                ]
            }
        finally:
            session.close()

    def update_conversation_title(self, conversation_id: int, title: str) -> bool:
        """Update conversation title"""
        session = self.get_session()
        try:
            conv = session.query(ChatConversation).filter(
                ChatConversation.id == conversation_id
            ).first()
            if conv:
                conv.title = title
                conv.updated_at = datetime.utcnow()
                session.commit()
                return True
            return False
        finally:
            session.close()

    def update_conversation_timestamp(self, conversation_id: int) -> bool:
        """Update conversation's updated_at timestamp"""
        session = self.get_session()
        try:
            conv = session.query(ChatConversation).filter(
                ChatConversation.id == conversation_id
            ).first()
            if conv:
                conv.updated_at = datetime.utcnow()
                session.commit()
                return True
            return False
        finally:
            session.close()

    def delete_conversation(self, conversation_id: int, user_id: int = None) -> bool:
        """
        Delete a conversation and its messages

        Args:
            conversation_id: ID of the conversation
            user_id: Optional user ID for authorization

        Returns:
            True if deleted, False otherwise
        """
        session = self.get_session()
        try:
            query = session.query(ChatConversation).filter(
                ChatConversation.id == conversation_id
            )
            if user_id:
                query = query.filter(ChatConversation.user_id == user_id)

            conv = query.first()
            if conv:
                # Delete associated messages first
                session.query(ChatMessage).filter(
                    ChatMessage.conversation_id == conversation_id
                ).delete()
                session.delete(conv)
                session.commit()
                return True
            return False
        finally:
            session.close()

    # ==================== CHAT MESSAGE OPERATIONS ====================

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        query_id: int = None,
        sources: List[Dict] = None,
        sources_used: List[Dict] = None
    ) -> int:
        """
        Add a message to a conversation

        Args:
            conversation_id: ID of the conversation
            role: 'user' or 'assistant'
            content: Message content
            query_id: Optional RAG query ID
            sources: Sources for assistant messages
            sources_used: Sources used in generation

        Returns:
            Message ID
        """
        session = self.get_session()
        try:
            message = ChatMessage(
                conversation_id=conversation_id,
                role=role,
                content=content,
                query_id=query_id,
                sources=sources,
                sources_used=sources_used,
                created_at=datetime.utcnow()
            )
            session.add(message)

            # Update conversation timestamp
            conv = session.query(ChatConversation).filter(
                ChatConversation.id == conversation_id
            ).first()
            if conv:
                conv.updated_at = datetime.utcnow()
                # Auto-generate title from first user message
                if not conv.title or conv.title == "New Conversation":
                    if role == 'user' and content:
                        conv.title = content[:50] + ("..." if len(content) > 50 else "")

            session.commit()
            session.refresh(message)
            return message.id
        finally:
            session.close()

    def get_messages(self, conversation_id: int, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get messages in a conversation

        Args:
            conversation_id: ID of the conversation
            limit: Maximum number of messages to return

        Returns:
            List of message dictionaries
        """
        session = self.get_session()
        try:
            messages = session.query(ChatMessage).filter(
                ChatMessage.conversation_id == conversation_id
            ).order_by(ChatMessage.created_at).limit(limit).all()

            return [
                {
                    'id': msg.id,
                    'conversation_id': msg.conversation_id,
                    'role': msg.role,
                    'content': msg.content,
                    'sources': msg.sources,
                    'sources_used': msg.sources_used,
                    'query_id': msg.query_id,
                    'created_at': msg.created_at.isoformat()
                }
                for msg in messages
            ]
        finally:
            session.close()

    def delete_message(self, message_id: int) -> bool:
        """Delete a message"""
        session = self.get_session()
        try:
            msg = session.query(ChatMessage).filter(
                ChatMessage.id == message_id
            ).first()
            if msg:
                session.delete(msg)
                session.commit()
                return True
            return False
        finally:
            session.close()

    def close(self):
        """Close database connection"""
        if self.engine:
            self.engine.dispose()
            print("Database connection closed")


# Singleton instance
_db_manager = None

def get_database_manager(db_path: str = "sqlite:///data/medical_rag_learning.db") -> DatabaseManager:
    """Get or create database manager singleton"""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager(db_path)
        _db_manager.initialize()
    return _db_manager


if __name__ == "__main__":
    # Test database manager
    db = get_database_manager()
    stats = db.get_statistics()
    print("Database Statistics:")
    print(json.dumps(stats, indent=2, default=str))