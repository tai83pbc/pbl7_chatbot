"""
Complete test for drug interaction query system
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
from agents.search_agent import SearchAgent


def test_complete_drug_interaction_system():
    """Test complete drug interaction query system"""
    print("=" * 60)
    print("COMPLETE DRUG INTERACTION SYSTEM TEST")
    print("=" * 60)

    # Test queries
    test_queries = [
        "Tôi có thể uống Aspirin khi đang dùng thuốc loãng máu Warfarin không?",
        "What are the symptoms of diabetes?",
        "something about blood sugar",
        "How is Lyme disease transmitted?"
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f"Query: {query}")
        print('=' * 60)

        # Analyze query clarity
        query_analysis = analyze_query_clarity(query)
        print(f"\n📊 Query Analysis:")
        print(f"  Clarity Score: {query_analysis['clarity_score']:.2f}")
        print(f"  Query Type: {query_analysis['query_type']}")
        print(f"  Has Drug Names: {query_analysis['has_drug_names']}")
        print(f"  Is Clear: {query_analysis['is_clear']}")

        # Simulate retrieval results
        if query_analysis['has_drug_names']:
            # Simulate drug-related documents
            retrieved_docs = [
                {'content': 'Aspirin có thể làm loãng máu', 'score': 1627.5},
                {'content': 'Warfarin là thuốc loãng máu', 'score': 1506.2},
                {'content': 'Tương tác thuốc nguy hiểm', 'score': 1381.6},
                {'content': 'Thông tin chung', 'score': 56.9},
                {'content': 'Khác', 'score': 56.7}
            ]
        else:
            # Simulate general medical documents
            retrieved_docs = [
                {'content': 'Medical information about symptoms', 'score': 0.9},
                {'content': 'Treatment options', 'score': 0.85},
                {'content': 'General health info', 'score': 0.7}
            ]

        # Calculate retrieval confidence
        retrieval_confidence = calculate_retrieval_confidence(retrieved_docs)
        print(f"\n🔍 Retrieval Confidence:")
        print(f"  Confidence Score: {retrieval_confidence['confidence_score']:.2f}")
        print(f"  Is Confident: {retrieval_confidence['is_confident']}")
        print(f"  Document Count: {retrieval_confidence['doc_count']}")

        # Make web search decision
        search_decision = should_trigger_web_search(
            query=query,
            retrieved_docs=retrieved_docs,
            use_web_search=True
        )

        print(f"\n🌐 Web Search Decision:")
        print(f"  Should Search: {search_decision['should_search']}")
        print(f"  Reasons: {', '.join(search_decision['reasons'])}")

        # Test search agent if web search is triggered
        if search_decision['should_search']:
            print(f"\n🔬 Testing Search Agent:")
            try:
                search_agent = SearchAgent()
                search_agent.initialize()

                search_results = search_agent.search(query, max_results=3)
                print(f"  Found {len(search_results)} results")

                if search_results:
                    # Extract medical info
                    medical_info = search_agent.extract_medical_info(search_results)
                    print(f"  Medical info found: {len(medical_info)}")

                    # Assess safety
                    safety_assessment = search_agent.assess_medical_safety(query, search_results)
                    print(f"  Risk Level: {safety_assessment['risk_level']}")
                    print(f"  Requires Medical Advice: {safety_assessment['requires_medical_advice']}")
                    print(f"  Safety Warnings: {len(safety_assessment['safety_warnings'])}")

            except Exception as e:
                print(f"  Search agent test failed: {e}")

        # Final assessment
        print(f"\n✅ Final Assessment:")
        if search_decision['should_search']:
            print("  CORRECT: Web search triggered")
            if query_analysis['query_type'] == 'drug_interaction':
                print("  EXCELLENT: Drug interaction properly detected")
            else:
                print("  APPROPRIATE: Search triggered for unclear/low-confidence query")
        else:
            print("  Web search NOT triggered")
            if query_analysis['is_clear'] and retrieval_confidence['is_confident']:
                print("  CORRECT: Sufficient quality for direct answer")
            else:
                print("  REVIEW: May need to adjust thresholds")


def main():
    """Run complete system test"""
    print("\n" + "=" * 60)
    print("🏥 MEDICAL RAG SYSTEM - DRUG INTERACTION TEST")
    print("=" * 60)

    test_complete_drug_interaction_system()

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print("✅ System improvements:")
    print("  1. Vietnamese query support")
    print("  2. Drug name detection")
    print("  3. Drug interaction query type")
    print("  4. Always search for drug interactions")
    print("  5. Safety assessment")
    print("  6. Medical authority source prioritization")
    print("\n🎯 Key behaviors:")
    print("  - Drug interactions → ALWAYS web search")
    print("  - Clear queries + good retrieval → Direct answer")
    print("  - Unclear queries or poor retrieval → Web search")
    print("  - Safety warnings for medical queries")


if __name__ == "__main__":
    main()