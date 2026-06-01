# HỆ THỐNG AGENTIC RAG VỚI CONTINUOUS LEARNING
## Trình bày cho PBL7 - Y Tế

---

# MỤC LỤC

1. [Tổng Quan Hệ Thống](#1-tổng-quan-hệ-thống)
2. [Luồng Xử Lý Pipeline](#2-luồng-xử-lý-pipeline)
3. [Các Agents](#3-các-agents)
4. [Cơ Sở Dữ Liệu](#4-cơ-sở-dữ-liệu)
5. [Quality Evaluation](#5-quality-evaluation)
6. [Demo](#6-demo)

---

# 1. TỔNG QUAN HỆ THỐNG

## 1.1 Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         FRONTEND (React)                                │
│   ┌───────────────┐  ┌───────────────┐  ┌───────────────────────────┐ │
│   │QueryInterface │  │ LearningPanel │  │    EvaluationPanel        │ │
│   └───────┬───────┘  └───────┬───────┘  └─────────────┬─────────────┘ │
└───────────┼──────────────────┼────────────────────────┼────────────────┘
            │                  │                        │
            └──────────────────┼────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      BACKEND API (FastAPI)                              │
│                         Port: 8000                                       │
│                                                                         │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │                      /query endpoint                             │   │
│   │                                                                 │   │
│   │   1. Save Query → 2. Retrieval → 3. Web Search Decision        │   │
│   │   4. Generate → 5. Refine → 6. Evaluate → 7. Save Results     │   │
│   │   8. Continuous Learning (background)                           │   │
│   └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        AGENTS SYSTEM                                    │
│                                                                         │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │
│   │  Retriever  │  │  Generator  │  │   Refiner   │  │  Evaluator  │  │
│   │   Agent     │  │   Agent     │  │   Agent     │  │   Agent     │  │
│   │     1       │  │     2       │  │     3       │  │     4       │  │
│   └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │
│                           │                      │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                   │
│   │   Search    │  │  Storage    │  │  Learning   │                   │
│   │   Agent     │  │   Agent     │  │   Agent     │                   │
│   │     5       │  │     6       │  │     7       │                   │
│   └─────────────┘  └─────────────┘  └─────────────┘                   │
└─────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         DATA STORAGE                                     │
│   ┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐ │
│   │  FAISS Vector DB  │  │   SQLite DB      │  │   BM25 Index      │ │
│   │   (Embeddings)    │  │ (Query History)  │  │   (Keywords)      │ │
│   └───────────────────┘  └───────────────────┘  └───────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

## 1.2 Entry Point - run_system.py

```python
# run_system.py - Main entry point
def main():
    # 1. Check dependencies
    check_dependencies()

    # 2. Initialize database
    initialize_database()

    # 3. Initialize learning agent
    initialize_learning_agent()

    # 4. Start backend (uses backend/main.py)
    start_backend(host="0.0.0.0", port=8000)
```

**Chạy hệ thống:**
```bash
python run_system.py
```

---

# 2. LUỒNG XỬ LÝ PIPELINE

## 2.1 Backend Main Pipeline - backend/main.py

```python
# backend/main.py - /query endpoint (lines 214-434)

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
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
```

### Chi tiết từng bước:

```
┌──────────────────────────────────────────────────────────────────────┐
│                    PIPELINE CHI TIẾT TỪNG BƯỚC                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  BƯỚC 1: Save Query (line 234)                                      │
│  ─────────────────────────────────                                   │
│  query_id = db_manager.save_query(                                   │
│      query=request.query,                                            │
│      query_type="standard",                                          │
│      retrieval_method="hybrid"                                       │
│  )                                                                   │
│                                                                      │
│  BƯỚC 2: Retrieval (line 245)                                       │
│  ─────────────────────────────────                                   │
│  retrieved_docs = retriever_agent.retrieve(                          │
│      request.query,                                                  │
│      top_k=request.top_k                                             │
│  )                                                                   │
│  → Hybrid: BM25 + FAISS + RRF Fusion                                 │
│                                                                      │
│  BƯỚC 3: Web Search Decision (line 250)                              │
│  ─────────────────────────────────                                   │
│  search_decision = should_trigger_web_search(                        │
│      query=request.query,                                            │
│      retrieved_docs=retrieved_docs,                                  │
│      use_web_search=request.use_web_search                           │
│  )                                                                   │
│  → Nếu confidence < 0.35 → Gọi SearchAgent                           │
│                                                                      │
│  BƯỚC 4: Save Retrieved Docs (line 296)                              │
│  ─────────────────────────────────                                   │
│  db_manager.save_retrieved_documents(query_id, retrieved_docs)       │
│                                                                      │
│  BƯỚC 5: Generate Answer (line 305)                                  │
│  ─────────────────────────────────                                   │
│  generation_result = generator_agent.generate(                       │
│      request.query,                                                  │
│      retrieved_docs                                                  │
│  )                                                                   │
│  → LLM: llama-3.1-8b-instant (Groq API)                             │
│                                                                      │
│  BƯỚC 6: Refine Answer (line 312)                                    │
│  ─────────────────────────────────                                   │
│  refinement_result = refiner_agent.refine(                           │
│      generated_answer,                                               │
│      retrieved_docs                                                  │
│  )                                                                   │
│  → Cải thiện clarity, structure, giảm ambiguity                     │
│                                                                      │
│  BƯỚC 7: Evaluate (line 323)                                         │
│  ─────────────────────────────────                                   │
│  evaluation_result = evaluator_agent.evaluate_full_pipeline(         │
│      query=request.query,                                            │
│      retrieved_docs=retrieved_docs,                                  │
│      generated_answer=generated_answer,                              │
│      refined_answer=refined_answer                                   │
│  )                                                                   │
│  → KPI metrics + THS scores                                         │
│                                                                      │
│  BƯỚC 8: Save Generated Answer (line 358)                            │
│  ─────────────────────────────────                                   │
│  db_manager.save_generated_answer(                                  │
│      query_id=query_id,                                              │
│      answer=generated_answer,                                        │
│      refined_answer=refined_answer,                                  │
│      word_count=generation_result["word_count"],                     │
│      sources_used=generation_result["sources_used"],                 │
│      overall_quality=overall_quality,                                │
│      generation_time=generation_time,                                │
│      refinement_time=refinement_time                                │
│  )                                                                   │
│                                                                      │
│  BƯỚC 9: Update Query Stats (line 376)                               │
│  ─────────────────────────────────                                   │
│  db_manager.update_query_stats(                                      │
│      query_id=query_id,                                              │
│      response_time=total_time,                                      │
│      confidence_score=confidence_score,                             │
│      documents_retrieved=len(retrieved_docs),                        │
│      used_web_search=search_decision["should_search"]               │
│  )                                                                   │
│                                                                      │
│  BƯỚC 10: Continuous Learning (background) (line 393)               │
│  ─────────────────────────────────                                   │
│  if learning_agent:                                                  │
│      background_tasks.add_task(run_learning)                        │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

# 3. CÁC AGENTS

## 3.1 RetrieverAgent (Agent 1) - agents/retriever.py

```python
class RetrieverAgent:
    """
    Agent 1: Retriever Agent
    Performs hybrid retrieval using BM25 (sparse) and FAISS (dense) search
    """

    def initialize(self):
        # Load FAISS vector database
        self.faiss_store = FAISSStore()
        self.faiss_store.load_from_directory(self.vector_db_dir)

        # Initialize BM25 retriever
        self.bm25_retriever = BM25Retriever(k=BM25_K)

        # Build hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            self.bm25_retriever,
            self.faiss_store
        )

    def retrieve(self, query: str, top_k: int = 5):
        # Analyze query
        query_analysis = self.analyze_query(query)

        # Perform hybrid retrieval
        results = self.hybrid_retriever.retrieve(
            query=query,
            bm25_k=BM25_K,
            faiss_k=FAISS_K,
            top_k=top_k
        )

        # Add query analysis to results
        for result in results:
            result['query_analysis'] = query_analysis

        return results
```

**Hybrid Retrieval Flow:**
```
Query → [BM25 (k=15)] ─┐
                       ├─→ [RRF Fusion] → [Top 5] → Results
       → [FAISS (k=15)] ─┘
```

## 3.2 GeneratorAgent (Agent 2) - agents/generator.py

```python
class GeneratorAgent:
    """
    Agent 2: Generator Agent
    Generates answers using retrieved context with proper source citation
    """

    def generate(self, query: str, retrieved_docs: List[Dict]):
        # Format context
        context = self.format_context(retrieved_docs)

        # Create prompt
        prompt = self.create_prompt(query, context)

        # Generate answer using LLM
        answer = self.llm_client.invoke(prompt)

        return {
            'answer': answer,
            'query': query,
            'word_count': count_words(answer),
            'sources_used': [...],
        }
```

**Prompt Template:**
```
You are a professional medical assistant. Answer the question based ONLY on:

## CRITICAL RULES:
1. Answer DIRECTLY in the first sentence.
2. SYNTHESIZE information from ALL relevant documents.
3. Cite sources for EACH claim using [Document N] format.
4. If information is not in context, say "I don't have enough information."

## CONTEXT DOCUMENTS:
{context}

## QUESTION:
{query}

## ANSWER:
```

## 3.3 RefinerAgent (Agent 3) - agents/refiner.py

```python
class RefinerAgent:
    """
    Agent 3: Refiner Agent
    Improves answer clarity, structure, and reduces ambiguity
    """

    def refine(self, original_answer: str, retrieved_docs):
        # Analyze original answer quality
        quality_analysis = self.analyze_answer_quality(
            original_answer,
            retrieved_docs
        )

        # Create refinement prompt
        prompt = self.create_refinement_prompt(
            original_answer,
            quality_analysis,
            retrieved_docs
        )

        # Generate refined answer
        refined_answer = self.llm_client.invoke(prompt)

        # Calculate improvement
        refined_quality = self.analyze_answer_quality(refined_answer)

        return {
            'original_answer': original_answer,
            'refined_answer': refined_answer,
            'refinement_method': 'llm_based',
            'improvement': {
                'quality_score_change': refined_quality['quality_score'] -
                                        quality_analysis['quality_score'],
            }
        }

    def analyze_answer_quality(self, answer: str, retrieved_docs=None):
        """
        Analyze quality including semantic metrics:
        - Base quality (from issues count)
        - Keyword overlap
        - Embedding similarity
        - Cross-encoder relevance
        """
        # Check for issues
        issues = []
        issues.append("Contains vague phrases") if vague_count > 2 else None
        issues.append("Missing source citations") if citation_count == 0 else None

        quality_score = 1.0 - (len(issues) * 0.1)

        # Semantic analysis
        if retrieved_docs:
            semantic_analysis = self._evaluate_semantic_quality(
                answer,
                retrieved_docs
            )

        return {
            'quality_score': quality_score,
            'semantic_analysis': semantic_analysis,
            'issues': issues
        }

    def _evaluate_semantic_quality(self, answer, retrieved_docs):
        """
        Evaluate semantic quality using:
        1. Keyword extraction (spaCy NER)
        2. Embedding similarity (SentenceTransformer)
        3. Cross-encoder relevance (optional)
        """
        # 1. Keyword Overlap
        answer_entities = extract_medical_keywords(answer)['entities']
        context_entities = extract_medical_keywords(context)['entities']
        keyword_overlap = len(answer_entities.intersection(context_entities))
        keyword_overlap_score = keyword_overlap / len(answer_entities)

        # 2. Embedding Similarity
        answer_emb = embedding_model.encode(answer)
        context_emb = embedding_model.encode(doc_contents)
        cosine_scores = util.cos_sim(answer_emb, context_emb)
        embedding_similarity = np.mean(cosine_scores)

        # 3. Cross-Encoder (optional)
        cross_encoder_score = self.cross_encoder_model.predict([answer, context])

        return {
            'keyword_overlap_score': keyword_overlap_score,
            'embedding_similarity_score': embedding_similarity,
            'cross_encoder_relevance_score': cross_encoder_score
        }
```

## 3.4 KPIEvaluatorAgent (Agent 4) - agents/evaluator.py

```python
class KPIEvaluatorAgent:
    """
    Agent 4: KPI Evaluator Agent
    Evaluates system performance using rule-based and NLP-based metrics
    """

    def evaluate_full_pipeline(self, query, retrieved_docs,
                               generated_answer, refined_answer):
        # Evaluate generation
        generation_evaluation = self.evaluate_generation(
            generated_answer,
            retrieved_docs
        )

        # Evaluate refinement
        refinement_evaluation = self.evaluate_refinement(
            generated_answer,
            refined_answer,
            retrieved_docs
        )

        return {
            'generation_evaluation': generation_evaluation,
            'refinement_evaluation': refinement_evaluation,
            'pipeline_summary': {
                'total_improvement': refinement_evaluation['overall_improvement'],
                'final_quality_score': refined_evaluation['kpi_metrics']['clarity_score'],
            }
        }
```

## 3.5 SearchAgent (Agent 5) - agents/search_agent.py

```python
class SearchAgent:
    """
    Agent 5: Search Agent
    Performs web search when internal KB has low confidence
    """

    def search(self, query: str, max_results: int = 5):
        # Route to appropriate search engine
        if self.search_engine == "duckduckgo":
            results = self.duckduckgo_search(query, max_results)

        # Extract medical info
        medical_info = self.extract_medical_info(results)

        # Assess safety
        safety = self.assess_medical_safety(query, results)

        return results

    def assess_medical_safety(self, query: str, results: List):
        """
        Assess medical safety of search results
        Returns risk level: low, medium, high
        """
        is_drug_query = any(drug in query.lower()
                           for drug in ['aspirin', 'warfarin', 'ibuprofen'])

        safety_warnings = []
        for result in results:
            snippet = result.get('snippet', '').lower()
            if any(kw in snippet for kw in ['dangerous', 'fatal', 'life-threatening']):
                risk_level = 'high'
            elif any(kw in snippet for kw in ['caution', 'warning', 'risk']):
                risk_level = 'medium'

        return {
            'is_drug_query': is_drug_query,
            'risk_level': risk_level,
            'safety_warnings': safety_warnings,
            'requires_medical_advice': risk_level in ['high', 'medium']
        }
```

## 3.6 StorageAgent (Database Manager)

```python
# database/manager.py - DatabaseManager

class DatabaseManager:
    """Main database manager for continuous learning RAG system"""

    def save_query(self, query, query_type, retrieval_method, ...):
        """Save query to QueryHistory table"""
        query_record = QueryHistory(
            query=query,
            query_type=query_type,
            retrieval_method=retrieval_method,
            ...
        )
        session.add(query_record)
        session.commit()
        return query_record.id

    def save_retrieved_documents(self, query_id, retrieved_docs):
        """Save retrieved documents with scores"""
        for rank, doc in enumerate(retrieved_docs):
            retrieved_doc = RetrievedDocument(
                query_id=query_id,
                document_id=doc['id'],
                retrieval_score=doc['score'],
                rank_position=rank + 1,
                ...
            )
            session.add(retrieved_doc)

    def cache_web_search(self, query, search_results, ttl_hours=24):
        """Cache web search results for reuse"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_entry = WebSearchCache(
            query=query,
            query_hash=query_hash,
            search_results=search_results,
            expires_at=datetime.utcnow() + timedelta(hours=ttl_hours),
            ...
        )
        session.merge(cache_entry)  # Insert or update

    def get_statistics(self):
        """Get system statistics"""
        return {
            'knowledge_base': {
                'total_documents': total_docs,
                'total_embeddings': total_embeddings,
            },
            'queries': {
                'total_queries': total_queries,
                'success_rate': successful_queries / total_queries,
            },
            'learning': {
                'recent_learning_activities': recent_learning,
            }
        }
```

## 3.7 ContinuousLearningAgent (Agent 7)

```python
# agents/learning_agent.py - ContinuousLearningAgent

class ContinuousLearningAgent:
    """
    Agent for continuous learning and knowledge base expansion
    """

    def learn_from_query(self, query, retrieved_docs,
                        confidence_score, answer_quality):
        """
        Learn from query and results
        """
        should_learn = self._should_learn_from_query(
            confidence_score,
            answer_quality,
            retrieved_docs
        )

        if not should_learn:
            return {'learning_type': None}

        # Learning types:
        if confidence_score < self.confidence_threshold:
            # Web search learning
            web_results = self._learn_from_web_search(query)
            self._process_web_search_results(query, web_results)

        elif answer_quality < self.min_quality_score:
            # Quality improvement learning
            improvement = self._learn_from_low_quality(query, retrieved_docs)

        else:
            # Pattern learning
            patterns = self._learn_from_patterns(query, retrieved_docs)

        # Log learning activity
        self.db_manager.log_learning_activity(...)

        return learning_results
```

---

# 4. CƠ SỞ DỮ LIỆU

## 4.1 Database Schema - database/schema.py

```
┌─────────────────────────────────────────────────────────────────────┐
│                         DATABASE SCHEMA                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────┐                                               │
│  │  KnowledgeBase  │  (Main documents)                              │
│  ├─────────────────┤                                               │
│  │ id (PK)         │                                               │
│  │ content         │  ← Document text                              │
│  │ source          │  ← File/dataset name                          │
│  │ doc_type        │  ← textbook, qa, medical_text, web_search     │
│  │ meta_data (JSON)│                                               │
│  │ confidence_score│  ← Quality score                              │
│  │ learning_source │  ← How document was added                      │
│  │ is_active       │  ← Soft delete flag                            │
│  └────────┬────────┘                                               │
│           │ 1:1                                                    │
│           ▼                                                        │
│  ┌─────────────────┐                                               │
│  │    Embedding    │  (Vector embeddings)                          │
│  ├─────────────────┤                                               │
│  │ id (PK)         │                                               │
│  │ document_id (FK)│                                               │
│  │ embedding_vector│  ← JSON array of floats                        │
│  │ model_name      │  ← BAAI/bge-base-en-v1.5                      │
│  │ embedding_dim   │                                               │
│  │ is_active       │                                               │
│  └─────────────────┘                                               │
│                                                                     │
│  ┌─────────────────┐     ┌─────────────────┐                       │
│  │  QueryHistory   │     │  LearningLog    │                       │
│  ├─────────────────┤     ├─────────────────┤                       │
│  │ id (PK)         │     │ id (PK)         │                       │
│  │ query           │     │ learning_type   │                       │
│  │ query_type      │     │ source_query    │                       │
│  │ success         │     │ documents_added │                       │
│  │ response_time   │     │ status          │                       │
│  │ confidence_score│     │ created_at      │                       │
│  │ used_web_search │     └─────────────────┘                       │
│  │ created_at      │                                               │
│  └────────┬────────┘                                               │
│           │ 1:many                                                 │
│           ▼                                                        │
│  ┌─────────────────┐     ┌─────────────────┐                       │
│  │RetrievedDocument│     │ GeneratedAnswer │                       │
│  ├─────────────────┤     ├─────────────────┤                       │
│  │ id (PK)         │     │ id (PK)         │                       │
│  │ query_id (FK)   │     │ query_id (FK)   │                       │
│  │ document_id (FK)│     │ answer          │                       │
│  │ retrieval_score │     │ refined_answer  │                       │
│  │ rank_position   │     │ word_count      │                       │
│  └─────────────────┘     │ overall_quality │                       │
│                          └─────────────────┘                       │
│                                                                     │
│  ┌─────────────────┐     ┌─────────────────┐                       │
│  │  WebSearchCache  │     │DocumentFeedback │                       │
│  ├─────────────────┤     ├─────────────────┤                       │
│  │ id (PK)         │     │ id (PK)         │                       │
│  │ query           │     │ document_id (FK)│                       │
│  │ query_hash      │     │ feedback_type   │                       │
│  │ search_results  │     │ feedback_score  │                       │
│  │ expires_at      │     │ user_comment    │                       │
│  └─────────────────┘     └─────────────────┘                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 4.2 Database Manager Operations

```python
# Key operations in database/manager.py

class DatabaseManager:

    # ── Knowledge Base ──────────────────────────────────────
    def add_document(self, content, source, doc_type, ...):
        """Add document to KB"""
        doc = KnowledgeBase(content=content, source=source, ...)
        session.add(doc)
        session.commit()
        return doc.id

    def add_embedding(self, document_id, embedding_vector, model_name):
        """Add embedding for document"""
        embedding = Embedding(
            document_id=document_id,
            embedding_vector=json.dumps(embedding_vector.tolist()),
            model_name=model_name
        )
        session.add(embedding)
        session.commit()
        return embedding.id

    # ── Query Operations ────────────────────────────────────
    def save_query(self, query, query_type, retrieval_method, ...):
        """Save query to history"""
        query_record = QueryHistory(query=query, ...)
        session.add(query_record)
        session.commit()
        return query_record.id

    def save_retrieved_documents(self, query_id, retrieved_docs):
        """Save retrieved documents"""
        for rank, doc in enumerate(retrieved_docs):
            retrieved_doc = RetrievedDocument(
                query_id=query_id,
                document_id=doc['id'],
                retrieval_score=doc['score'],
                rank_position=rank + 1,
                ...
            )
            session.add(retrieved_doc)
        session.commit()

    def save_generated_answer(self, query_id, answer, refined_answer, ...):
        """Save generated answer"""
        answer_record = GeneratedAnswer(
            query_id=query_id,
            answer=answer,
            refined_answer=refined_answer,
            ...
        )
        session.add(answer_record)
        session.commit()
        return answer_record.id

    # ── Web Search Cache ─────────────────────────────────────
    def cache_web_search(self, query, search_results, ttl_hours=24):
        """Cache web search results"""
        cache_entry = WebSearchCache(
            query=query,
            query_hash=hashlib.md5(query.encode()).hexdigest(),
            search_results=search_results,
            expires_at=datetime.utcnow() + timedelta(hours=ttl_hours),
            ...
        )
        session.merge(cache_entry)  # Upsert

    def get_cached_web_search(self, query):
        """Get cached results if not expired"""
        cache_entry = session.query(WebSearchCache).filter(
            WebSearchCache.query_hash == query_hash,
            WebSearchCache.expires_at > datetime.utcnow()
        ).first()
        return cache_entry.search_results if cache_entry else None

    # ── Statistics ────────────────────────────────────────────
    def get_statistics(self):
        """Get system statistics"""
        return {
            'knowledge_base': {
                'total_documents': session.query(KnowledgeBase).count(),
                'total_embeddings': session.query(Embedding).count(),
            },
            'queries': {
                'total_queries': session.query(QueryHistory).count(),
                'success_rate': successful / total,
            }
        }
```

---

# 5. QUALITY EVALUATION

## 5.1 Quality Score Calculation

```
┌─────────────────────────────────────────────────────────────────────┐
│                   QUALITY SCORE FORMULA                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Quality Score = (Base Quality × 0.3 +                             │
│                    Keyword Overlap × 0.2 +                          │
│                    Embedding Similarity × 0.3 +                     │
│                    Cross-Encoder × Weight)                          │
│                   / Total Weight Used                               │
│                                                                     │
│   Trong đó:                                                         │
│   • Base Quality = 1.0 - (issues × 0.1)                            │
│   • Keyword Overlap = intersection(answer_entities, context_entities)
│                      / len(answer_entities)                         │
│   • Embedding Similarity = cosine_sim(answer_emb, context_emb)    │
│   • Cross-Encoder = relevance score (optional)                    │
│                                                                     │
│   Threshold: Quality >= 0.5 → Lưu vào Learned Knowledge            │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## 5.2 KPI Metrics - evaluation/kpi_metrics.py

```python
class KPIMetrics:
    """
    Calculate KPI metrics for RAG evaluation
    """

    def calculate_all_metrics(self, answer, expected_sources):
        # Citation Score
        citation_score = answer.count('[Document') / expected_sources

        # Clarity Score
        avg_sentence_length = ...
        clarity_score = 1.0 if avg_sentence_length < 25 else 0.5

        # Completeness Score
        completeness_score = min(1.0, actual_info / expected_info)

        # Conciseness Score
        conciseness_score = 1.0 if word_count < 300 else 0.7

        return {
            'citation_score': citation_score,
            'clarity_score': clarity_score,
            'completeness_score': completeness_score,
            'conciseness_score': conciseness_score,
        }
```

## 5.3 THS Calculator - evaluation/ths.py

```python
class THSCalculator:
    """
    THS (Total Hallucination Score) Calculator
    Combines multiple metrics into overall score
    """

    def calculate_from_metrics(self, kpi_results):
        # FCD: Factually Correct Density
        fcd = kpi_results.get('citation_score', 0) * 0.4 +
              kpi_results.get('completeness_score', 0) * 0.6

        # FGR: Faithful Generation Rate
        fgr = kpi_results.get('citation_score', 0) * 0.7 +
              kpi_results.get('conciseness_score', 0) * 0.3

        # FDF: Factually Deterministic Fulfillment
        fdf = kpi_results.get('completeness_score', 0)

        # ECS: Engagement Clarity Score
        ecs = kpi_results.get('clarity_score', 0)

        # THS = weighted average
        basic_ths = (w1*fcd + w2*fgr + w3*fdf + w4*ecs) / 4

        return {
            'fcd': fcd,
            'fgr': fgr,
            'fdf': fdf,
            'ecs': ecs,
            'basic_ths': basic_ths
        }
```

---

# 6. DEMO

## 6.1 Chạy hệ thống

```bash
# Terminal 1: Backend
cd D:\pbl 7\PBL7
python run_system.py

# Terminal 2: Frontend
cd D:\pbl 7\PBL7\frontend
npm start
```

## 6.2 Test API

```bash
# Health check
curl http://localhost:8000/health

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the symptoms of diabetes?"}'

# Learning stats
curl http://localhost:8000/learning/stats

# Query history
curl http://localhost:8000/queries/history
```

## 6.3 API Endpoints

| Endpoint | Method | Mô tả |
|----------|--------|-------|
| `/health` | GET | Health check |
| `/query` | POST | **Main pipeline** - Process query |
| `/search` | POST | Manual web search |
| `/search/cache` | GET | Get cached search results |
| `/documents` | GET/POST/DELETE | Manage documents |
| `/statistics` | GET | System statistics |
| `/learning/recent` | GET | Recent learning activities |
| `/learning/stats` | GET | Detailed learning stats |
| `/queries/history` | GET | Query history |
| `/evaluate` | POST | Standalone evaluation |

---

# 7. KẾT LUẬN

## 7.1 Tính năng chính

- **Hybrid Retrieval**: BM25 + FAISS với RRF Fusion
- **Web Search Fallback**: Tự động kích hoạt khi confidence thấp
- **Answer Refinement**: Cải thiện chất lượng câu trả lời
- **Quality Evaluation**: KPI + THS metrics
- **Continuous Learning**: Lưu high-quality answers
- **Medical Safety Assessment**: Đánh giá mức độ an toàn

## 7.2 Ưu điểm

- Pipeline hoàn chỉnh từ query → answer
- Đánh giá chất lượng tự động
- Học liên tục từ queries
- Cache web search để tái sử dụng

## 7.3 Hướng phát triển

- Thêm user feedback loop
- Tích hợp RAGAS evaluation
- Multi-language support
- Fine-tune medical LLM

---

**Ngày báo cáo**: 2026-05-07
**Môn học**: PBL7 - Y Tế
**Nhóm**: PBL7