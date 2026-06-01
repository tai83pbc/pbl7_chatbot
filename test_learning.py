"""Test script for continuous learning pipeline"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from datetime import datetime
import traceback
import os

# Fix Windows Unicode issue
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Test 1: Import all agents
print("=" * 60)
print("TEST 1: Importing agents...")
print("=" * 60)

try:
    from agents import RetrieverAgent, GeneratorAgent, RefinerAgent, StorageAgent
    from agents.search_agent import SearchAgent
    from agents.knowledge_base_agent import KnowledgeBaseAgent
    from config import DATA_DIR, VECTOR_DB_DIR, CONFIDENCE_THETA, LEARNING_QUALITY_THRESHOLD
    print("[OK] All imports successful")
    print(f"  DATA_DIR: {DATA_DIR}")
    print(f"  VECTOR_DB_DIR: {VECTOR_DB_DIR}")
    print(f"  CONFIDENCE_THETA: {CONFIDENCE_THETA}")
    print(f"  LEARNING_QUALITY_THRESHOLD: {LEARNING_QUALITY_THRESHOLD}")
except Exception as e:
    print(f"[FAIL] Import failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Test 2: Initialize Storage Agent
print("\n" + "=" * 60)
print("TEST 2: Initialize Storage Agent...")
print("=" * 60)

try:
    storage_agent = StorageAgent()
    storage_agent.initialize()
    print("[OK] Storage Agent initialized")

    # Check existing data
    stats = storage_agent.get_learning_stats()
    print(f"  Learning stats: {stats}")

    query_stats = storage_agent.get_query_stats()
    print(f"  Query stats: {query_stats}")
except Exception as e:
    print(f"[FAIL] Storage Agent failed: {e}")
    traceback.print_exc()

# Test 3: Initialize Knowledge Base Agent
print("\n" + "=" * 60)
print("TEST 3: Initialize Knowledge Base Agent...")
print("=" * 60)

try:
    kb_agent = KnowledgeBaseAgent()
    kb_agent.initialize()
    print("[OK] Knowledge Base Agent initialized")

    kb_stats = kb_agent.get_statistics()
    print(f"  KB stats: {kb_stats}")
except Exception as e:
    print(f"[FAIL] Knowledge Base Agent failed: {e}")
    traceback.print_exc()

# Test 4: Test refine and evaluate
print("\n" + "=" * 60)
print("TEST 4: Test Refiner Agent...")
print("=" * 60)

try:
    refiner_agent = RefinerAgent()
    refiner_agent.initialize()
    print("[OK] Refiner Agent initialized")
except Exception as e:
    print(f"[FAIL] Refiner Agent failed: {e}")
    traceback.print_exc()

# Test 5: Simulate a query and check if it would be saved
print("\n" + "=" * 60)
print("TEST 5: Simulate query pipeline...")
print("=" * 60)

test_query = "What are the symptoms of diabetes?"
test_answer = """Diabetes is a chronic condition that affects how the body processes blood sugar. The main symptoms include:

1. Increased thirst (polydipsia) - feeling very thirsty all the time
2. Frequent urination (polyuria) - needing to urinate more often, especially at night
3. Extreme hunger - feeling very hungry even after eating
4. Unexplained weight loss - losing weight without trying
5. Fatigue - feeling tired and weak
6. Blurred vision - having trouble seeing clearly
7. Slow-healing wounds - cuts and bruises that heal slowly
8. Tingling or numbness - in hands and feet

These symptoms typically develop gradually and may be subtle, especially in type 2 diabetes. [Document 1]

If you experience these symptoms, please consult a healthcare provider for proper diagnosis and management."""

test_refinement_result = {
    'refined_answer': test_answer,
    'refined_quality': {
        'quality_score': 0.8,
        'word_count': 150,
        'sentence_count': 12,
        'citation_count': 1,
        'vague_phrase_count': 0,
        'issues': [],
        'semantic_analysis': {
            'keyword_overlap_score': 0.75,
            'embedding_similarity_score': 0.82,
            'cross_encoder_relevance_score': 0.78
        }
    }
}

test_sources = [
    {'source': 'Medical Textbook', 'doc_type': 'textbook'}
]

print(f"Test query: {test_query}")
print(f"Quality score from refinement: {test_refinement_result['refined_quality']['quality_score']}")
print(f"Threshold: {LEARNING_QUALITY_THRESHOLD}")

# Test evaluate_and_save
try:
    if 'kb_agent' in dir():
        eval_result = kb_agent.evaluate_and_save(
            query=test_query,
            answer=test_refinement_result['refined_answer'],
            refinement_result=test_refinement_result,
            sources=test_sources
        )
        print(f"\n[OK] Evaluate and save result:")
        print(f"  quality_score: {eval_result['quality_score']}")
        print(f"  above_threshold: {eval_result['above_threshold']}")
        print(f"  saved: {eval_result['saved']}")
        print(f"  reason: {eval_result['reason']}")

        # Check KB stats after save
        kb_stats = kb_agent.get_statistics()
        print(f"\n  KB stats after save: {kb_stats}")
    else:
        print("[FAIL] KB agent not initialized, skipping save test")
except Exception as e:
    print(f"[FAIL] Evaluate and save failed: {e}")
    traceback.print_exc()

# Test 6: Check similar query
print("\n" + "=" * 60)
print("TEST 6: Check similar query...")
print("=" * 60)

try:
    if 'kb_agent' in dir():
        similar = kb_agent.check_similar_query("What are diabetes symptoms?")
        if similar:
            print(f"[OK] Found similar query:")
            print(f"  Query: {similar['query']}")
            print(f"  Similarity: {similar.get('similarity', 0):.3f}")
            print(f"  Quality: {similar.get('quality_score', 0):.3f}")
        else:
            print("  No similar query found")
except Exception as e:
    print(f"[FAIL] Check similar query failed: {e}")
    traceback.print_exc()

# Test 7: Full pipeline test
print("\n" + "=" * 60)
print("TEST 7: Full pipeline test...")
print("=" * 60)

try:
    # Check if similar query exists first
    similar = kb_agent.check_similar_query(test_query)
    if similar:
        print("[OK] Similar query found - would use cached answer")
        print(f"  Similarity: {similar.get('similarity', 0):.3f}")
    else:
        print("  No similar query found - would proceed with retrieval")
except Exception as e:
    print(f"[FAIL] Full pipeline test failed: {e}")
    traceback.print_exc()

print("\n" + "=" * 60)
print("TESTS COMPLETE")
print("=" * 60)