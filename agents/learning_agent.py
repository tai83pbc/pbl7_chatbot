"""
Continuous Learning Agent for RAG System
Automatically learns from queries, web searches, and user feedback
"""

import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from pathlib import Path
import json
import hashlib

from sentence_transformers import SentenceTransformer
from database.manager import get_database_manager
from config import EMBEDDING_MODEL, CONFIDENCE_THETA


class ContinuousLearningAgent:
    """
    Agent for continuous learning and knowledge base expansion
    Learns from queries, web searches, and user feedback
    """

    def __init__(self, embedding_model: str = EMBEDDING_MODEL):
        """
        Initialize Continuous Learning Agent

        Args:
            embedding_model: Name of the embedding model to use
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = None
        self.db_manager = None
        self._initialized = False

        # Learning parameters
        self.confidence_threshold = CONFIDENCE_THETA
        self.min_quality_score = 0.7  # Minimum quality for learning
        self.learning_batch_size = 10  # Process learning in batches
        self.web_search_ttl = 24  # Hours to cache web search results

    def initialize(self):
        """Initialize the learning agent"""
        if self._initialized:
            return

        print("Initializing Continuous Learning Agent...")

        # Initialize database
        self.db_manager = get_database_manager()

        # Load embedding model
        try:
            print(f"Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            print("✓ Embedding model loaded")
        except Exception as e:
            print(f"Warning: Failed to load embedding model: {e}")
            print("Learning agent will work without embedding generation")

        self._initialized = True
        print("✓ Continuous Learning Agent initialized")

    def learn_from_query(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        confidence_score: float,
        answer_quality: float = 0.0
    ) -> Dict[str, Any]:
        """
        Learn from a query and its results

        Args:
            query: User query
            retrieved_docs: Documents retrieved for the query
            confidence_score: Confidence score of retrieval
            answer_quality: Quality score of generated answer

        Returns:
            Learning results
        """
        if not self._initialized:
            self.initialize()

        learning_results = {
            'query': query,
            'learning_type': None,
            'documents_added': 0,
            'documents_updated': 0,
            'confidence_improvement': 0.0,
            'actions_taken': []
        }

        try:
            # Check if we should learn from this query
            should_learn = self._should_learn_from_query(
                confidence_score, answer_quality, retrieved_docs
            )

            if not should_learn:
                return learning_results

            # Identify learning type
            if confidence_score < self.confidence_threshold:
                learning_results['learning_type'] = 'web_search'
                web_results = self._learn_from_web_search(query)
                learning_results['documents_added'] = web_results.get('documents_added', 0)
                learning_results['actions_taken'].append('web_search_fallback')

            elif answer_quality < self.min_quality_score:
                learning_results['learning_type'] = 'quality_improvement'
                improvement = self._learn_from_low_quality(query, retrieved_docs)
                learning_results['documents_updated'] = improvement.get('documents_updated', 0)
                learning_results['confidence_improvement'] = improvement.get('confidence_improvement', 0.0)
                learning_results['actions_taken'].append('quality_improvement')

            else:
                # High quality query - learn from patterns
                learning_results['learning_type'] = 'pattern_learning'
                patterns = self._learn_from_patterns(query, retrieved_docs)
                learning_results['actions_taken'].extend(patterns.get('actions', []))

            # Log learning activity
            if learning_results['learning_type']:
                self.db_manager.log_learning_activity(
                    learning_type=learning_results['learning_type'],
                    source_query=query,
                    documents_added=learning_results['documents_added'],
                    documents_updated=learning_results['documents_updated'],
                    confidence_improvement=learning_results['confidence_improvement'],
                    status='success'
                )

        except Exception as e:
            print(f"Error in learn_from_query: {e}")
            learning_results['error'] = str(e)

        return learning_results

    def _should_learn_from_query(
        self,
        confidence_score: float,
        answer_quality: float,
        retrieved_docs: List[Dict[str, Any]]
    ) -> bool:
        """Determine if we should learn from this query"""
        # Learn if confidence is low
        if confidence_score < self.confidence_threshold:
            return True

        # Learn if answer quality is low
        if answer_quality < self.min_quality_score and answer_quality > 0:
            return True

        # Learn if few documents were retrieved
        if len(retrieved_docs) < 3:
            return True

        return False

    def _learn_from_web_search(self, query: str) -> Dict[str, Any]:
        """
        Learn from web search when confidence is low

        Args:
            query: Query that triggered learning

        Returns:
            Learning results
        """
        print(f"Learning from web search for query: {query[:50]}...")

        results = {
            'documents_added': 0,
            'web_results': []
        }

        try:
            # Check cache first
            cached_results = self.db_manager.get_cached_web_search(query)

            if cached_results:
                print("Using cached web search results")
                results['web_results'] = cached_results
            else:
                # Perform web search (would integrate with SearchAgent)
                # For now, simulate with placeholder
                print("Web search would be performed here")
                cached_results = []

            # Process web search results
            if cached_results:
                documents_added = self._process_web_search_results(query, cached_results)
                results['documents_added'] = documents_added

                # Cache results
                self.db_manager.cache_web_search(query, cached_results)

        except Exception as e:
            print(f"Error in web search learning: {e}")

        return results

    def _process_web_search_results(
        self,
        query: str,
        web_results: List[Dict[str, Any]]
    ) -> int:
        """
        Process web search results and add to knowledge base

        Args:
            query: Original query
            web_results: Web search results

        Returns:
            Number of documents added
        """
        documents_added = 0

        for result in web_results:
            try:
                # Extract content from web result
                content = result.get('snippet', '') or result.get('content', '')

                if not content or len(content) < 50:
                    continue

                # Generate embedding if model is available
                embedding = None
                if self.embedding_model:
                    embedding = self.embedding_model.encode(content)

                # Add to database
                document_id = self.db_manager.add_document(
                    content=content,
                    source=result.get('url', 'web'),
                    doc_type='web_search',
                    meta_data={
                        'title': result.get('title', ''),
                        'url': result.get('url', ''),
                        'source_query': query
                    },
                    learning_source='web_search'
                )

                # Add embedding if available
                if embedding is not None:
                    self.db_manager.add_embedding(
                        document_id=document_id,
                        embedding_vector=embedding,
                        model_name=self.embedding_model_name
                    )

                documents_added += 1

            except Exception as e:
                print(f"Error processing web result: {e}")

        return documents_added

    def _learn_from_low_quality(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Learn from low quality answers

        Args:
            query: Query that produced low quality answer
            retrieved_docs: Retrieved documents

        Returns:
            Learning results
        """
        print(f"Learning from low quality answer for query: {query[:50]}...")

        results = {
            'documents_updated': 0,
            'confidence_improvement': 0.0
        }

        try:
            # Analyze why quality was low
            analysis = self._analyze_low_quality(query, retrieved_docs)

            # Update document confidence scores based on analysis
            for doc_analysis in analysis.get('document_updates', []):
                doc_id = doc_analysis.get('document_id')
                new_confidence = doc_analysis.get('new_confidence')

                if doc_id and new_confidence:
                    # Update document confidence in database
                    session = self.db_manager.get_session()
                    try:
                        from database.schema import KnowledgeBase
                        doc = session.query(KnowledgeBase).filter(
                            KnowledgeBase.id == doc_id
                        ).first()

                        if doc:
                            old_confidence = doc.confidence_score
                            doc.confidence_score = new_confidence
                            doc.updated_at = datetime.utcnow()
                            session.commit()

                            results['documents_updated'] += 1
                            results['confidence_improvement'] += (new_confidence - old_confidence)

                    except Exception as e:
                        print(f"Error updating document {doc_id}: {e}")
                    finally:
                        session.close()

        except Exception as e:
            print(f"Error in low quality learning: {e}")

        return results

    def _analyze_low_quality(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyze why answer quality was low

        Args:
            query: Query
            retrieved_docs: Retrieved documents

        Returns:
            Analysis results
        """
        analysis = {
            'reason': None,
            'document_updates': []
        }

        # Check if documents are relevant
        low_relevance_docs = [
            doc for doc in retrieved_docs
            if doc.get('score', 0) < 0.3
        ]

        if len(low_relevance_docs) > len(retrieved_docs) / 2:
            analysis['reason'] = 'low_relevance'
            # Suggest reducing confidence for these documents
            for doc in low_relevance_docs:
                if 'document_id' in doc:
                    analysis['document_updates'].append({
                        'document_id': doc['document_id'],
                        'new_confidence': max(0.1, doc.get('confidence_score', 0.5) - 0.2)
                    })

        # Check if documents are outdated
        # (This would require timestamp analysis)

        return analysis

    def _learn_from_patterns(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Learn from successful query patterns

        Args:
            query: Successful query
            retrieved_docs: Retrieved documents

        Returns:
            Pattern learning results
        """
        results = {
            'actions': []
        }

        try:
            # Analyze query patterns
            query_lower = query.lower()

            # Identify medical topics
            medical_topics = []
            topic_keywords = {
                'symptom': ['symptom', 'sign', 'pain', 'fever'],
                'treatment': ['treatment', 'therapy', 'medication', 'cure'],
                'diagnosis': ['diagnos', 'test', 'examination'],
                'prevention': ['prevent', 'avoid', 'vaccine']
            }

            for topic, keywords in topic_keywords.items():
                if any(keyword in query_lower for keyword in keywords):
                    medical_topics.append(topic)

            if medical_topics:
                results['actions'].append(f"identified_topics:{','.join(medical_topics)}")

            # Boost confidence for well-performing documents
            high_score_docs = [
                doc for doc in retrieved_docs
                if doc.get('score', 0) > 0.7
            ]

            for doc in high_score_docs:
                if 'document_id' in doc:
                    # Slightly boost confidence
                    results['actions'].append(f"boost_confidence:{doc['document_id']}")

        except Exception as e:
            print(f"Error in pattern learning: {e}")

        return results

    def get_learning_statistics(self) -> Dict[str, Any]:
        """Get learning statistics"""
        if not self._initialized:
            self.initialize()

        stats = self.db_manager.get_statistics()

        return {
            'knowledge_base_size': stats['knowledge_base']['total_documents'],
            'embeddings_count': stats['knowledge_base']['total_embeddings'],
            'recent_learning_activities': stats['learning']['recent_learning_activities'],
            'learning_by_type': stats['learning']['learning_by_type']
        }

    def cleanup_old_data(self, days: int = 30):
        """
        Clean up old learning data

        Args:
            days: Number of days to keep data
        """
        if not self._initialized:
            self.initialize()

        print(f"Cleaning up data older than {days} days...")

        cutoff_date = datetime.utcnow() - timedelta(days=days)

        try:
            session = self.db_manager.get_session()

            # Clean up old web search cache entries
            from database.schema import WebSearchCache
            deleted_cache = session.query(WebSearchCache).filter(
                WebSearchCache.created_at < cutoff_date
            ).delete()

            session.commit()
            session.close()

            print(f"Cleaned up {deleted_cache} old cache entries")

        except Exception as e:
            print(f"Error during cleanup: {e}")


# Singleton instance
_learning_agent = None

def get_learning_agent() -> ContinuousLearningAgent:
    """Get or create learning agent singleton"""
    global _learning_agent
    if _learning_agent is None:
        _learning_agent = ContinuousLearningAgent()
        _learning_agent.initialize()
    return _learning_agent


if __name__ == "__main__":
    # Test learning agent
    agent = get_learning_agent()

    # Test learning from a query
    test_query = "What are the symptoms of diabetes?"
    test_docs = [
        {'content': 'Diabetes symptoms include increased thirst and frequent urination.',
         'score': 0.8, 'document_id': 1},
        {'content': 'Some other medical information.',
         'score': 0.4, 'document_id': 2}
    ]

    results = agent.learn_from_query(
        query=test_query,
        retrieved_docs=test_docs,
        confidence_score=0.6,
        answer_quality=0.8
    )

    print("Learning Results:")
    print(json.dumps(results, indent=2, default=str))

    # Get statistics
    stats = agent.get_learning_statistics()
    print("\nLearning Statistics:")
    print(json.dumps(stats, indent=2, default=str))