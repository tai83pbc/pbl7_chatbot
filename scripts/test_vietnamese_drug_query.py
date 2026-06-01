"""
Test script for Vietnamese drug interaction query
"""

import sys
import io
from pathlib import Path

# Set UTF-8 encoding for output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.text_processing import (
    analyze_query_clarity,
    calculate_retrieval_confidence,
    should_trigger_web_search
)


def test_vietnamese_drug_query():
    """Test Vietnamese drug interaction query"""
    print("=" * 60)
    print("TESTING VIETNAMESE DRUG INTERACTION QUERY")
    print("=" * 60)

    # The actual user query
    query = "Tôi có thể uống Aspirin khi đang dùng thuốc loãng máu Warfarin không?"

    # Simulated retrieved documents (with high raw scores like in the real system)
    retrieved_docs = [
        {
            'content': 'Aspirin có thể làm loãng máu và giúp ngăn ngừa cục máu đông',
            'score': 1627.5,
            'metadata': {'source': 'Medical Qa #15950', 'type': 'qa'}
        },
        {
            'content': 'Warfarin là thuốc loãng máu dùng để ngăn ngừa cục máu đông',
            'score': 1506.2,
            'metadata': {'source': 'Medical Qa #35173', 'type': 'qa'}
        },
        {
            'content': 'Tôi đang dùng Warfarin hàng ngày',
            'score': 56.9,
            'metadata': {'source': 'Medical Consultation #170946', 'type': 'consultation'}
        },
        {
            'content': 'Warfarin resistance là tình trạng kháng thuốc',
            'score': 1381.6,
            'metadata': {'source': 'Medical Qa #20688', 'type': 'qa'}
        },
        {
            'content': 'Tôi ho ra máu nhẹ',
            'score': 56.7,
            'metadata': {'source': 'Medical Consultation #55665', 'type': 'consultation'}
        }
    ]

    print(f"\nQuery: {query}")
    print(f"Documents retrieved: {len(retrieved_docs)}")

    # Analyze query clarity
    query_analysis = analyze_query_clarity(query)
    print(f"\n--- Query Analysis ---")
    print(f"Clarity Score: {query_analysis['clarity_score']:.2f}")
    print(f"Is Clear: {query_analysis['is_clear']}")
    print(f"Query Type: {query_analysis['query_type']}")
    print(f"Word Count: {query_analysis['word_count']}")
    print(f"Medical Terms: {query_analysis['medical_term_count']}")
    print(f"Has Drug Names: {query_analysis['has_drug_names']}")
    print(f"Has Vietnamese Structure: {query_analysis['has_vietnamese_structure']}")
    print(f"Needs Web Search: {query_analysis['needs_web_search']}")

    # Calculate retrieval confidence
    retrieval_confidence = calculate_retrieval_confidence(retrieved_docs)
    print(f"\n--- Retrieval Confidence ---")
    print(f"Confidence Score: {retrieval_confidence['confidence_score']:.2f}")
    print(f"Is Confident: {retrieval_confidence['is_confident']}")
    print(f"Document Count: {retrieval_confidence['doc_count']}")
    print(f"Average Score (normalized): {retrieval_confidence['avg_score']:.2f}")
    print(f"Max Score (normalized): {retrieval_confidence['max_score']:.2f}")
    print(f"Raw Scores: {[f'{s:.1f}' for s in retrieval_confidence['raw_scores']]}")
    print(f"Normalized Scores: {[f'{s:.2f}' for s in retrieval_confidence['normalized_scores']]}")
    print(f"Needs Web Search: {retrieval_confidence['needs_web_search']}")

    # Make web search decision
    search_decision = should_trigger_web_search(
        query=query,
        retrieved_docs=retrieved_docs,
        use_web_search=True
    )

    print(f"\n--- Web Search Decision ---")
    print(f"Should Search: {search_decision['should_search']}")
    print(f"Reasons: {', '.join(search_decision['reasons'])}")

    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)

    if search_decision['should_search']:
        print("✅ CORRECT: System will trigger web search")
        print("   This is appropriate because:")
        print("   - Drug interaction queries require current information")
        print("   - Safety-critical medical information")
        print("   - Need to verify with authoritative sources")
    else:
        print("❌ ISSUE: System will NOT trigger web search")
        print("   This could be problematic because:")
        print("   - Drug interaction information changes frequently")
        print("   - Patient safety is paramount")
        print("   - Should always verify with current sources")

    print("\n" + "=" * 60)
    print("EXPECTED BEHAVIOR")
    print("=" * 60)
    print("For drug interaction queries, the system should:")
    print("1. ALWAYS trigger web search (safety first)")
    print("2. Provide clear warnings about interactions")
    print("3. Recommend consulting healthcare providers")
    print("4. Include current medical guidelines")


if __name__ == "__main__":
    test_vietnamese_drug_query()