"""
Backend API for Medical RAG System with Continuous Learning
FastAPI application for RAG pipeline and learning operations

FIXES & IMPROVEMENTS:
- Fixed response_time always being 0.0
- Fixed confidence_score and KPI scores not being saved
- Fixed web_search_cache not being populated
- Added evaluation results saved properly to DB
- Added query update after completion (response_time, confidence, docs count)
- Added /search endpoint to manually trigger web search
- Added /evaluate endpoint for standalone evaluation
- Added /cache endpoints for web search cache management
- Added /learning/stats detailed endpoint
- Improved error handling per step (one step fails won't kill whole pipeline)
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

from database.manager import get_database_manager
from database.schema import KnowledgeBase, Embedding, LearningLog

from agents import (
    RetrieverAgent, GeneratorAgent, RefinerAgent,
    KPIEvaluatorAgent, SearchAgent, get_learning_agent
)
from utils.text_processing import should_trigger_web_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Medical RAG System API",
    description="RAG system with continuous learning for medical Q&A",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instances
db_manager = None
retriever_agent = None
generator_agent = None
refiner_agent = None
evaluator_agent = None
search_agent = None
learning_agent = None


# ==================== PYDANTIC MODELS ====================

class QueryRequest(BaseModel):
    query: str = Field(..., description="User query", min_length=1)
    top_k: int = Field(5, description="Number of documents to retrieve", ge=1, le=20)
    evaluate: bool = Field(True, description="Whether to evaluate the response")
    use_web_search: bool = Field(False, description="Force enable web search")


class QueryResponse(BaseModel):
    query: str
    query_id: Optional[int] = None
    success: bool
    answer: Optional[str] = None
    refined_answer: Optional[str] = None
    sources: List[Dict[str, Any]] = []
    timing: Dict[str, float] = {}
    evaluation: Optional[Dict[str, Any]] = None
    search_decision: Optional[Dict[str, Any]] = None
    safety_assessment: Optional[Dict[str, Any]] = None
    db_saved: Dict[str, bool] = {}   # Track what was saved to DB
    error: Optional[str] = None


class DocumentRequest(BaseModel):
    content: str = Field(..., description="Document content")
    source: str = Field(..., description="Source of the document")
    doc_type: str = Field(..., description="Type of document")
    chunk_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class DocumentResponse(BaseModel):
    document_id: int
    embedding_id: Optional[int] = None
    success: bool
    message: str


class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query")
    max_results: int = Field(5, ge=1, le=20)
    save_to_cache: bool = Field(True, description="Cache results to DB")


class EvaluateRequest(BaseModel):
    query: str
    generated_answer: str
    refined_answer: str
    retrieved_docs: List[Dict[str, Any]] = []


class LearningStatsResponse(BaseModel):
    knowledge_base: Dict[str, Any]
    queries: Dict[str, Any]
    learning: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    components: Dict[str, str]
    db_stats: Optional[Dict[str, Any]] = None


# ==================== STARTUP / SHUTDOWN ====================

@app.on_event("startup")
async def startup_event():
    global db_manager, retriever_agent, generator_agent, refiner_agent
    global evaluator_agent, search_agent, learning_agent

    logger.info("Starting Medical RAG System API v2.0...")

    try:
        db_manager = get_database_manager()
        logger.info("✓ Database initialized")

        retriever_agent = RetrieverAgent()
        retriever_agent.initialize()
        logger.info("✓ Retriever Agent initialized")

        generator_agent = GeneratorAgent()
        generator_agent.initialize()
        logger.info("✓ Generator Agent initialized")

        refiner_agent = RefinerAgent()
        refiner_agent.initialize()
        logger.info("✓ Refiner Agent initialized")

        evaluator_agent = KPIEvaluatorAgent()
        evaluator_agent.initialize()
        logger.info("✓ Evaluator Agent initialized")

        search_agent = SearchAgent()
        search_agent.initialize()
        logger.info("✓ Search Agent initialized")

        try:
            learning_agent = get_learning_agent()
            logger.info("✓ Learning Agent initialized")
        except Exception as e:
            logger.warning(f"Learning Agent failed (non-critical): {e}")

        logger.info("=" * 50)
        logger.info("Medical RAG System API v2.0 ready")
        logger.info("=" * 50)

    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down...")
    if db_manager:
        db_manager.close()


# ==================== CORE ENDPOINTS ====================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check with DB stats"""
    db_stats = None
    try:
        if db_manager:
            stats = db_manager.get_statistics()
            db_stats = {
                "total_documents": stats["knowledge_base"]["total_documents"],
                "total_queries": stats["queries"]["total_queries"],
                "success_rate": stats["queries"].get("success_rate", 0),
            }
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        components={
            "database": "connected" if db_manager else "disconnected",
            "retriever": "ready" if retriever_agent and retriever_agent._initialized else "not ready",
            "generator": "ready" if generator_agent and generator_agent._initialized else "not ready",
            "refiner":   "ready" if refiner_agent and refiner_agent._initialized else "not ready",
            "evaluator": "ready" if evaluator_agent and evaluator_agent._initialized else "not ready",
            "search":    "ready" if search_agent and search_agent._initialized else "not ready",
            "learning":  "ready" if learning_agent else "not ready",
        },
        db_stats=db_stats
    )


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Main RAG pipeline:
    1. Save query
    2. Retrieve docs (hybrid BM25 + FAISS)
    3. Optionally trigger web search
    4. Save retrieved docs to DB
    5. Generate answer (LLM)
    6. Refine answer
    7. Evaluate (KPI + THS)
    8. Save all results to DB
    9. Update query with final timing & confidence
    10. Trigger continuous learning in background
    """
    pipeline_start = datetime.utcnow()
    db_saved = {}

    try:
        # ── Step 1: Save query (placeholder timing, update later) ──────────
        query_id = db_manager.save_query(
            query=request.query,
            query_type="standard",
            retrieval_method="hybrid",
            success=True
        )
        db_saved["query"] = True
        logger.info(f"[Q#{query_id}] Processing: {request.query[:60]}...")

        # ── Step 2: Retrieval ───────────────────────────────────────────────
        t0 = datetime.utcnow()
        retrieved_docs = retriever_agent.retrieve(request.query, top_k=request.top_k)
        retrieval_time = (datetime.utcnow() - t0).total_seconds()
        logger.info(f"[Q#{query_id}] Retrieved {len(retrieved_docs)} docs in {retrieval_time:.2f}s")

        # ── Step 3: Intelligent web search decision ─────────────────────────
        search_decision = should_trigger_web_search(
            query=request.query,
            retrieved_docs=retrieved_docs,
            use_web_search=request.use_web_search
        )
        safety_assessment = None
        search_results = []

        if search_decision["should_search"]:
            logger.info(f"[Q#{query_id}] Web search triggered: {search_decision['reasons']}")
            t0 = datetime.utcnow()
            search_results = search_agent.search(request.query, max_results=5)

            if search_results:
                medical_info = search_agent.extract_medical_info(search_results)
                safety_assessment = search_agent.assess_medical_safety(request.query, search_results)
                logger.info(f"[Q#{query_id}] Safety: {safety_assessment['risk_level']}, {len(search_results)} results")

                for i, result in enumerate(search_results):
                    # Use the actual combined quality score from search agent
                    scores = result.get("scores", {})
                    combined_score = scores.get("combined", scores.get("relevance", 1.0 - i * 0.1))
                    combined_score = max(0.1, combined_score)  # Ensure minimum score

                    retrieved_docs.append({
                        "content": result.get("snippet", ""),
                        "metadata": {
                            "source": result.get("source", "web"),
                            "type": "web_search",
                            "url": result.get("url", ""),
                            "is_medical": result in medical_info,
                            "safety_level": safety_assessment["risk_level"],
                        },
                        "score": combined_score,
                        "scores": scores,  # Include full scoring details
                        "search_reason": ", ".join(search_decision["reasons"]),
                    })

                # ── Save web search results to cache ────────────────────────
                try:
                    db_manager.cache_web_search(request.query, search_results)
                    db_saved["web_search_cache"] = True
                    logger.info(f"[Q#{query_id}] Web search results cached to DB")
                except Exception as e:
                    logger.warning(f"[Q#{query_id}] Failed to cache web search: {e}")
                    db_saved["web_search_cache"] = False

        if not retrieved_docs:
            raise HTTPException(status_code=404, detail="No relevant documents found")

        # ── Step 4: Save retrieved documents ───────────────────────────────
        try:
            db_manager.save_retrieved_documents(query_id, retrieved_docs)
            db_saved["retrieved_documents"] = True
            logger.info(f"[Q#{query_id}] Saved {len(retrieved_docs)} retrieved docs")
        except Exception as e:
            logger.warning(f"[Q#{query_id}] Failed to save retrieved docs: {e}")
            db_saved["retrieved_documents"] = False

        # ── Step 5: Generation ──────────────────────────────────────────────
        t0 = datetime.utcnow()
        generation_result = generator_agent.generate(request.query, retrieved_docs)
        generation_time = (datetime.utcnow() - t0).total_seconds()
        generated_answer = generation_result["answer"]
        logger.info(f"[Q#{query_id}] Generated {generation_result['word_count']} words in {generation_time:.2f}s")

        # ── Step 6: Refinement ──────────────────────────────────────────────
        t0 = datetime.utcnow()
        refinement_result = refiner_agent.refine(generated_answer, retrieved_docs)
        refinement_time = (datetime.utcnow() - t0).total_seconds()
        refined_answer = refinement_result["refined_answer"]
        logger.info(f"[Q#{query_id}] Refined in {refinement_time:.2f}s, method: {refinement_result['refinement_method']}")

        # ── Step 7: Evaluation ──────────────────────────────────────────────
        evaluation_result = None
        evaluation_time = 0.0
        if request.evaluate:
            t0 = datetime.utcnow()
            try:
                evaluation_result = evaluator_agent.evaluate_full_pipeline(
                    query=request.query,
                    retrieved_docs=retrieved_docs,
                    generated_answer=generated_answer,
                    refined_answer=refined_answer
                )
                evaluation_time = (datetime.utcnow() - t0).total_seconds()
                logger.info(f"[Q#{query_id}] Evaluated in {evaluation_time:.2f}s")
            except Exception as e:
                logger.warning(f"[Q#{query_id}] Evaluation failed (non-critical): {e}")

        # ── Step 8: Calculate final timing ─────────────────────────────────
        total_time = (datetime.utcnow() - pipeline_start).total_seconds()

        # ── Step 9: Calculate confidence score ─────────────────────────────
        confidence_score = 0.0
        if retrieved_docs:
            scores = [doc.get("score", 0) for doc in retrieved_docs]
            confidence_score = sum(scores) / len(scores) if scores else 0.0

        # Extract KPI scores for DB
        overall_quality = 0.0
        clarity_score = 0.0
        faithfulness_score = 0.0
        relevance_score = 0.0
        if evaluation_result:
            pipeline_summary = evaluation_result.get("pipeline_summary", {})
            overall_quality = pipeline_summary.get("total_improvement", 0.0)
            clarity_score = pipeline_summary.get("final_quality_score", 0.0)
            kpi = evaluation_result.get("generation_evaluation", {}).get("kpi_metrics", {})
            faithfulness_score = kpi.get("fcd", 0.0)
            relevance_score = kpi.get("fgr", 0.0)

        # ── Step 10: Save generated answer (with real scores) ───────────────
        try:
            db_manager.save_generated_answer(
                query_id=query_id,
                answer=generated_answer,
                refined_answer=refined_answer,
                word_count=generation_result["word_count"],
                sources_used=generation_result["sources_used"],
                overall_quality=overall_quality,
                generation_time=generation_time,
                refinement_time=refinement_time,
            )
            db_saved["generated_answer"] = True
            logger.info(f"[Q#{query_id}] Saved generated answer")
        except Exception as e:
            logger.warning(f"[Q#{query_id}] Failed to save answer: {e}")
            db_saved["generated_answer"] = False

        # ── Step 11: Update query with real timing & confidence ─────────────
        try:
            db_manager.update_query_stats(
                query_id=query_id,
                response_time=total_time,
                confidence_score=confidence_score,
                documents_retrieved=len(retrieved_docs),
                used_web_search=search_decision["should_search"],
                faithfulness_score=faithfulness_score,
                relevance_score=relevance_score,
                clarity_score=clarity_score,
            )
            db_saved["query_stats_updated"] = True
            logger.info(f"[Q#{query_id}] Updated query stats: time={total_time:.2f}s, conf={confidence_score:.2f}")
        except Exception as e:
            logger.warning(f"[Q#{query_id}] Failed to update query stats: {e}")
            db_saved["query_stats_updated"] = False

        # ── Step 12: Background continuous learning ──────────────────────────
        if learning_agent:
            def run_learning():
                try:
                    answer_quality = overall_quality
                    learning_results = learning_agent.learn_from_query(
                        query=request.query,
                        retrieved_docs=retrieved_docs,
                        confidence_score=confidence_score,
                        answer_quality=answer_quality,
                    )
                    logger.info(f"[Q#{query_id}] Learning done: {learning_results.get('learning_type')}, "
                                f"docs_added={learning_results.get('documents_added', 0)}")
                except Exception as e:
                    logger.error(f"[Q#{query_id}] Learning failed: {e}")

            background_tasks.add_task(run_learning)

        return QueryResponse(
            query=request.query,
            query_id=query_id,
            success=True,
            answer=generated_answer,
            refined_answer=refined_answer,
            sources=generation_result["sources_used"],
            timing={
                "total_time": round(total_time, 3),
                "retrieval_time": round(retrieval_time, 3),
                "generation_time": round(generation_time, 3),
                "refinement_time": round(refinement_time, 3),
                "evaluation_time": round(evaluation_time, 3),
            },
            evaluation=evaluation_result,
            search_decision={
                "triggered_web_search": search_decision["should_search"],
                "reasons": search_decision["reasons"],
                "query_clarity": search_decision["query_analysis"].get("clarity_score", 0),
                "retrieval_confidence": search_decision["retrieval_confidence"].get("confidence_score", 0),
                "search_results_count": len(search_results),
            },
            safety_assessment=safety_assessment if search_decision["should_search"] else None,
            db_saved=db_saved,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        if db_manager:
            try:
                db_manager.save_query(query=request.query, success=False, error_message=str(e))
            except Exception:
                pass
        return QueryResponse(query=request.query, success=False, error=str(e), db_saved=db_saved)


# ==================== SEARCH ENDPOINTS ====================

@app.post("/search")
async def manual_search(request: SearchRequest):
    """
    Manually trigger web search and optionally cache results.
    Useful for testing SearchAgent and verifying web_search_cache table.
    """
    try:
        t0 = datetime.utcnow()
        results = search_agent.search(request.query, max_results=request.max_results)
        elapsed = (datetime.utcnow() - t0).total_seconds()

        cached = False
        if request.save_to_cache and results:
            try:
                db_manager.cache_web_search(request.query, results)
                cached = True
            except Exception as e:
                logger.warning(f"Cache save failed: {e}")

        medical_info = search_agent.extract_medical_info(results)
        safety = search_agent.assess_medical_safety(request.query, results)

        return {
            "query": request.query,
            "results_count": len(results),
            "results": results,
            "medical_results_count": len(medical_info),
            "safety_assessment": safety,
            "elapsed_seconds": round(elapsed, 3),
            "cached_to_db": cached,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search/cache")
async def get_search_cache(query: Optional[str] = None, limit: int = Query(10, ge=1, le=50)):
    """Get cached web search results"""
    try:
        if query:
            cached = db_manager.get_cached_web_search(query)
            return {"query": query, "cached_results": cached or [], "found": cached is not None}
        else:
            stats = db_manager.get_statistics()
            return {
                "total_cached": stats.get("web_search", {}).get("total_cached", 0),
                "message": "Pass ?query=... to look up specific cache entry"
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== DOCUMENT ENDPOINTS ====================

@app.post("/documents", response_model=DocumentResponse)
async def add_document(request: DocumentRequest):
    """Add a document to the knowledge base"""
    try:
        document_id = db_manager.add_document(
            content=request.content,
            source=request.source,
            doc_type=request.doc_type,
            chunk_id=request.chunk_id,
            meta_data=request.metadata,
            learning_source="manual"
        )
        db_manager.log_learning_activity(
            learning_type="manual_update",
            documents_added=1,
            status="success"
        )
        return DocumentResponse(
            document_id=document_id,
            success=True,
            message="Document added successfully"
        )
    except Exception as e:
        logger.error(f"Failed to add document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def get_documents(
    doc_type: Optional[str] = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """List documents from knowledge base"""
    try:
        session = db_manager.get_session()
        q = session.query(KnowledgeBase).filter(KnowledgeBase.is_active == True)
        if doc_type:
            q = q.filter(KnowledgeBase.doc_type == doc_type)
        total = q.count()
        documents = q.order_by(KnowledgeBase.created_at.desc()).offset(offset).limit(limit).all()
        return {
            "documents": [
                {
                    "id": doc.id,
                    "content": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                    "source": doc.source,
                    "doc_type": doc.doc_type,
                    "confidence_score": doc.confidence_score,
                    "learning_source": doc.learning_source,
                    "created_at": doc.created_at.isoformat(),
                }
                for doc in documents
            ],
            "total": total,
            "limit": limit,
            "offset": offset,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents/{document_id}")
async def delete_document(document_id: int):
    """Soft-delete a document"""
    try:
        session = db_manager.get_session()
        doc = session.query(KnowledgeBase).filter(KnowledgeBase.id == document_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        doc.is_active = False
        doc.updated_at = datetime.utcnow()
        session.commit()
        db_manager.log_learning_activity(learning_type="manual_update", documents_removed=1, status="success")
        return {"success": True, "message": f"Document {document_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== EVALUATION ENDPOINT ====================

@app.post("/evaluate")
async def evaluate_answer(request: EvaluateRequest):
    """
    Standalone evaluation endpoint.
    Useful for evaluating answers without running the full pipeline.
    """
    try:
        result = evaluator_agent.evaluate_full_pipeline(
            query=request.query,
            retrieved_docs=request.retrieved_docs,
            generated_answer=request.generated_answer,
            refined_answer=request.refined_answer,
        )
        return {"query": request.query, "evaluation": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== STATISTICS & LEARNING ENDPOINTS ====================

@app.get("/statistics", response_model=LearningStatsResponse)
async def get_statistics():
    """Full system statistics"""
    try:
        stats = db_manager.get_statistics()
        return LearningStatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/learning/recent")
async def get_recent_learning(limit: int = Query(10, ge=1, le=50)):
    """Recent learning activity log"""
    try:
        activities = db_manager.get_recent_learning_activities(limit=limit)
        return {"activities": activities, "count": len(activities)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/learning/stats")
async def get_learning_stats():
    """
    Detailed learning statistics including:
    - Knowledge base growth
    - Web search cache hits
    - Learning by type breakdown
    """
    try:
        stats = db_manager.get_statistics()
        learning_stats = stats.get("learning", {})

        extra = {}
        if learning_agent:
            try:
                extra = learning_agent.get_learning_statistics()
            except Exception:
                pass

        return {
            "learning_log": learning_stats,
            "learning_agent_stats": extra,
            "knowledge_base": stats.get("knowledge_base", {}),
            "query_summary": stats.get("queries", {}),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/queries/history")
async def get_query_history(limit: int = Query(20, ge=1, le=100)):
    """Recent query history with timing and confidence scores"""
    try:
        session = db_manager.get_session()
        from database.schema import QueryHistory
        rows = (
            session.query(QueryHistory)
            .order_by(QueryHistory.created_at.desc())
            .limit(limit)
            .all()
        )
        return {
            "queries": [
                {
                    "id": r.id,
                    "query": r.query,
                    "query_type": r.query_type,
                    "success": r.success,
                    "response_time": r.response_time,
                    "confidence_score": r.confidence_score,
                    "documents_retrieved": r.documents_retrieved,
                    "used_web_search": r.used_web_search,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ],
            "count": len(rows),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")