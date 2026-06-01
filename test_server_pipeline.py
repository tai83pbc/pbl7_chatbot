"""Test script to simulate the actual server query pipeline"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import traceback
from datetime import datetime

print("=" * 60)
print("TESTING ACTUAL SERVER PIPELINE")
print("=" * 60)

# Initialize all agents
print("\n[1] Initializing agents...")

try:
    from agents import RetrieverAgent, GeneratorAgent, RefinerAgent, StorageAgent
    from agents.search_agent import SearchAgent
    from agents.knowledge_base_agent import KnowledgeBaseAgent
    from config import DATA_DIR, VECTOR_DB_DIR, CONFIDENCE_THETA, LEARNING_QUALITY_THRESHOLD

    retriever = RetrieverAgent(DATA_DIR, VECTOR_DB_DIR)
    retriever.initialize()
    print("[OK] Retriever initialized")

    generator = GeneratorAgent()
    generator.initialize()
    print("[OK] Generator initialized")

    refiner = RefinerAgent()
    refiner.initialize()
    print("[OK] Refiner initialized")

    storage = StorageAgent()
    storage.initialize()
    print("[OK] Storage initialized")

    search_agent = SearchAgent()
    search_agent.initialize()
    print("[OK] Search Agent initialized")

    kb_agent = KnowledgeBaseAgent()
    kb_agent.initialize()
    print("[OK] Knowledge Base Agent initialized")

except Exception as e:
    print(f"[FAIL] Agent initialization: {e}")
    traceback.print_exc()
    sys.exit(1)

# Test query
test_query = "What are the symptoms of diabetes?"
print(f"\n[2] Testing query: {test_query}")

# Simulate the server pipeline
try:
    start_time = datetime.now()

    # Step 1: Check KB for similar query
    print("\n[3] Checking Knowledge Base...")
    similar = kb_agent.check_similar_query(test_query)

    if similar:
        print(f"[INFO] Found similar in KB - similarity: {similar.get('similarity', 0):.3f}")
        answer = similar['answer']
        sources = similar.get('sources', [])
        from_kb = True
    else:
        print("[INFO] No similar found - proceeding with retrieval")
        from_kb = False

        # Step 2: Retrieve documents
        print("\n[4] Retrieving documents...")
        retrieved_docs = retriever.retrieve(test_query, top_k=5)
        print(f"[INFO] Retrieved {len(retrieved_docs)} documents")

        if not retrieved_docs:
            print("[WARN] No documents retrieved!")

        # Step 3: Generate answer
        print("\n[5] Generating answer...")
        generation_result = generator.generate(test_query, retrieved_docs)
        answer = generation_result['answer']
        sources = generation_result['sources_used']
        print(f"[INFO] Generated answer length: {len(answer)} chars")

        # Step 4: Refine answer
        print("\n[6] Refining answer...")
        refinement_result = refiner.refine(answer, retrieved_docs)
        refined_answer = refinement_result.get('refined_answer', answer)
        print(f"[INFO] Refined answer length: {len(refined_answer)} chars")

        # Show quality analysis
        refined_quality = refinement_result.get('refined_quality', {})
        print(f"\n[QUALITY ANALYSIS]")
        print(f"  - Quality score: {refined_quality.get('quality_score', 'N/A')}")
        print(f"  - Issues: {refined_quality.get('issues', [])}")

        semantic = refined_quality.get('semantic_analysis', {})
        if semantic:
            print(f"  - Keyword overlap: {semantic.get('keyword_overlap_score', 'N/A')}")
            print(f"  - Embedding similarity: {semantic.get('embedding_similarity_score', 'N/A')}")
            print(f"  - Cross-encoder relevance: {semantic.get('cross_encoder_relevance_score', 'N/A')}")

        # Step 5: Evaluate and save
        print("\n[7] Evaluating and saving to Knowledge Base...")
        eval_result = kb_agent.evaluate_and_save(
            query=test_query,
            answer=refined_answer,
            refinement_result=refinement_result,
            sources=sources
        )

        print(f"  - Quality score: {eval_result.get('quality_score', 0):.3f}")
        print(f"  - Above threshold (>= {LEARNING_QUALITY_THRESHOLD}): {eval_result.get('above_threshold')}")
        print(f"  - Saved: {eval_result.get('saved')}")
        print(f"  - Reason: {eval_result.get('reason')}")

    # Final stats
    print("\n[8] Final Knowledge Base stats:")
    kb_stats = kb_agent.get_statistics()
    for key, value in kb_stats.items():
        print(f"  - {key}: {value}")

    total_time = (datetime.now() - start_time).total_seconds()
    print(f"\n[TOTAL TIME: {total_time:.2f}s]")

except Exception as e:
    print(f"\n[FAIL] Pipeline error: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("PIPELINE TEST COMPLETE")
print("=" * 60)