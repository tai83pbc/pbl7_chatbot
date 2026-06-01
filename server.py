"""
FastAPI Server for Medical RAG System
Provides REST API endpoints for frontend integration with continuous learning
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import sys
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from agents import RetrieverAgent, GeneratorAgent, RefinerAgent, StorageAgent
from agents.search_agent import SearchAgent
from agents.knowledge_base_agent import KnowledgeBaseAgent
from config import DATA_DIR, VECTOR_DB_DIR, CONFIDENCE_THETA, LEARNING_QUALITY_THRESHOLD
import faiss

# Setup logging
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Medical RAG System API",
    description="Agentic RAG with Continuous Learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agents
retriever_agent = None
generator_agent = None
refiner_agent = None
storage_agent = None
search_agent = None
knowledge_base_agent = None


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_web_search: bool = False
    evaluate: bool = True


class QueryResponse(BaseModel):
    success: bool
    answer: str
    refined_answer: Optional[str] = None
    sources: List[Dict[str, Any]] = []
    timing: Dict[str, float] = {}
    evaluation: Optional[Dict[str, Any]] = None
    search_decision: Optional[Dict[str, Any]] = None
    learned_info: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def initialize_agents():
    """Initialize all agents"""
    global retriever_agent, generator_agent, refiner_agent, storage_agent, search_agent, knowledge_base_agent

    if retriever_agent is None:
        retriever_agent = RetrieverAgent(DATA_DIR, VECTOR_DB_DIR)
        retriever_agent.initialize()

    if generator_agent is None:
        generator_agent = GeneratorAgent()
        generator_agent.initialize()

    if refiner_agent is None:
        refiner_agent = RefinerAgent()
        refiner_agent.initialize()

    if storage_agent is None:
        storage_agent = StorageAgent()
        storage_agent.initialize()

    if search_agent is None:
        search_agent = SearchAgent()
        search_agent.initialize()

    if knowledge_base_agent is None:
        knowledge_base_agent = KnowledgeBaseAgent()
        knowledge_base_agent.initialize()


@app.on_event("startup")
async def startup_event():
    """Initialize agents on startup"""
    try:
        initialize_agents()
        print("All agents initialized successfully")
    except Exception as e:
        print(f"Error initializing agents: {e}")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Medical RAG System",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if all([
            retriever_agent, generator_agent, refiner_agent,
            storage_agent, search_agent, knowledge_base_agent
        ]) else "degraded",
        "agents": {
            "retriever": retriever_agent._initialized if retriever_agent else False,
            "generator": generator_agent._initialized if generator_agent else False,
            "refiner": refiner_agent._initialized if refiner_agent else False,
            "storage": storage_agent._initialized if storage_agent else False,
            "search": search_agent._initialized if search_agent else False,
            "knowledge_base": knowledge_base_agent._initialized if knowledge_base_agent else False
        }
    }


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a medical query through the RAG pipeline with continuous learning.

    Pipeline:
    1. Check knowledge base for similar queries
    2. If not found, retrieve from main database
    3. If use_web_search=True or confidence is low, use web search
    4. Generate and refine answer
    5. Evaluate quality and save to knowledge base if good
    """
    try:
        initialize_agents()

        start_time = datetime.now()
        retrieval_time = 0
        generation_time = 0
        refinement_time = 0
        learned_info = {
            'from_learned_knowledge': False,
            'used_web_search': False,
            'saved_to_knowledge_base': False,
            'similarity_score': 0.0,
            'quality_score': 0.0
        }

        retrieved_docs = []
        generated_answer = ""
        refined_answer = None
        sources = []
        search_decision = None

        # Step 1: Check knowledge base for similar queries
        kb_check_start = datetime.now()
        similar_entry = knowledge_base_agent.check_similar_query(request.query)

        if similar_entry:
            # Found similar query in knowledge base
            retrieval_time = (datetime.now() - kb_check_start).total_seconds()
            learned_info['from_learned_knowledge'] = True
            learned_info['similarity_score'] = similar_entry.get('similarity', 0.0)
            learned_info['quality_score'] = similar_entry.get('quality_score', 0.0)

            # Use the learned answer
            generated_answer = similar_entry['answer']
            sources = similar_entry.get('sources', [])
            refined_answer = similar_entry['answer']

            logger.info(f"Found similar query in knowledge base (similarity: {learned_info['similarity_score']:.2f})")

        else:
            # Step 2: Retrieve from main database
            retrieval_start = datetime.now()
            retrieved_docs = retriever_agent.retrieve(request.query, top_k=request.top_k)
            retrieval_time = (datetime.now() - retrieval_start).total_seconds()

            # Calculate retrieval confidence
            avg_score = sum(doc.get('score', 0) for doc in retrieved_docs) / max(len(retrieved_docs), 1)
            retrieval_confidence = avg_score

            search_decision = {
                'triggered_web_search': False,
                'query_clarity': 1.0,
                'retrieval_confidence': retrieval_confidence,
                'reasons': []
            }

            # Step 3: Web search if requested or confidence is low
            web_search_results = []
            if request.use_web_search or retrieval_confidence < CONFIDENCE_THETA:
                search_start = datetime.now()
                web_search_results = search_agent.search(request.query, max_results=5)
                search_time = (datetime.now() - search_start).total_seconds()
                retrieval_time += search_time

                search_decision['triggered_web_search'] = True
                search_decision['reasons'].append(
                    f"Confidence {retrieval_confidence:.2f} below threshold {CONFIDENCE_THETA}"
                )
                learned_info['used_web_search'] = True

                # Convert web search results to documents
                for result in web_search_results:
                    retrieved_docs.append({
                        'content': result.get('snippet', ''),
                        'metadata': {
                            'source': result.get('source', 'web'),
                            'url': result.get('url', ''),
                            'title': result.get('title', ''),
                            'type': 'web_search'
                        },
                        'score': 0.5  # Default score for web results
                    })

            # Step 4: Generate answer
            generation_start = datetime.now()
            generation_result = generator_agent.generate(request.query, retrieved_docs)
            generated_answer = generation_result['answer']
            sources = generation_result['sources_used']
            generation_time = (datetime.now() - generation_start).total_seconds()

            # Step 5: Refine answer
            refinement_start = datetime.now()
            refinement_result = refiner_agent.refine(generated_answer, retrieved_docs)
            refined_answer = refinement_result['refined_answer']
            refinement_time = (datetime.now() - refinement_start).total_seconds()

            # Step 6: Evaluate and save to knowledge base
            if request.evaluate:
                eval_result = knowledge_base_agent.evaluate_and_save(
                    query=request.query,
                    answer=refined_answer or generated_answer,
                    refinement_result=refinement_result,
                    sources=sources
                )
                learned_info['saved_to_knowledge_base'] = eval_result.get('saved', False)
                learned_info['quality_score'] = eval_result.get('quality_score', 0.0)
                learned_info['evaluation_reason'] = eval_result.get('reason', '')

        total_time = (datetime.now() - start_time).total_seconds()

        return QueryResponse(
            success=True,
            answer=generated_answer,
            refined_answer=refined_answer if refined_answer != generated_answer else None,
            sources=sources,
            timing={
                'retrieval_time': retrieval_time,
                'generation_time': generation_time,
                'refinement_time': refinement_time,
                'total_time': total_time
            },
            search_decision=search_decision,
            learned_info=learned_info
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/learning/stats")
async def get_learning_stats():
    """Get learning statistics"""
    try:
        initialize_agents()

        storage_stats = storage_agent.get_learning_stats()
        kb_stats = knowledge_base_agent.get_statistics()
        query_stats = storage_agent.get_query_stats()

        return {
            **storage_stats,
            **kb_stats,
            'total_queries': query_stats.get('total_queries', 0),
            'success_rate': query_stats.get('success_rate', 0)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/learning/recent")
async def get_recent_learning_activities(limit: int = 10):
    """Get recent learning activities"""
    try:
        initialize_agents()

        history = storage_agent.get_query_history(limit=limit)

        activities = []
        for item in history:
            activities.append({
                'id': item.get('id'),
                'learning_type': 'web_search' if item.get('success') else 'initial',
                'source_query': item.get('query'),
                'documents_added': 0,
                'documents_updated': 0,
                'documents_removed': 0,
                'confidence_improvement': 0.0,
                'processing_time': item.get('response_time', 0),
                'status': 'success' if item.get('success') else 'failed',
                'created_at': item.get('timestamp')
            })

        return {'activities': activities}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/learning/knowledge")
async def get_learned_knowledge(query: str = None, min_quality: float = 0.0, limit: int = 20):
    """Get learned knowledge entries"""
    try:
        initialize_agents()

        if query:
            # Search for similar entries
            entries = knowledge_base_agent.search_similar(query, min_quality=min_quality, top_k=limit)
            return {'knowledge': entries}
        else:
            # Get all entries
            entries = knowledge_base_agent.search_similar("", min_quality=min_quality, top_k=limit)
            return {'knowledge': entries}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/query/history")
async def get_query_history(limit: int = 20):
    """Get query history"""
    try:
        initialize_agents()

        history = storage_agent.get_query_history(limit=limit)
        return {'history': history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/learning/clear")
async def clear_knowledge_base():
    """Clear the learned knowledge base (for testing)"""
    try:
        initialize_agents()

        # This would recreate an empty index
        knowledge_base_agent.index = faiss.IndexFlatL2(knowledge_base_agent.dimension)
        knowledge_base_agent.documents = []
        knowledge_base_agent.metadatas = []
        knowledge_base_agent._save_index()

        return {'success': True, 'message': 'Knowledge base cleared'}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)