"""
Test script for intelligent search triggering
Demonstrates how the system decides when to trigger web search
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.text_processing import (
    analyze_query_clarity,
    calculate_retrieval_confidence,
    should_trigger_web_search
)


def test_query_clarity():
    """Test query clarity analysis"""
    print("=" * 60)
    print("TESTING QUERY CLARITY ANALYSIS")
    print("=" * 60)

    test_queries = [
        "What are the symptoms of diabetes?",
        "diabetes",
        "something about blood sugar",
        "How is Lyme disease transmitted?",
        "What causes liver inflammation?",
        "tell me about that thing with the heart",
        "What are the treatment options for asthma?",
        "How is pneumonia diagnosed?"
    ]

    for query in test_queries:
        analysis = analyze_query_clarity(query)
        print(f"\nQuery: {query}")
        print(f"  Clarity Score: {analysis['clarity_score']:.2f}")
        print(f"  Is Clear: {analysis['is_clear']}")
        print(f"  Query Type: {analysis['query_type']}")
        print(f"  Medical Terms: {analysis['medical_term_count']}")
        print(f"  Needs Web Search: {analysis['needs_web_search']}")


def test_retrieval_confidence():
    """Test retrieval confidence calculation"""
    print("\n" + "=" * 60)
    print("TESTING RETRIEVAL CONFIDENCE CALCULATION")
    print("=" * 60)

    test_cases = [
        # High confidence case
        [
            {'content': 'Diabetes symptoms include increased thirst', 'score': 0.9},
            {'content': 'Frequent urination is a common symptom', 'score': 0.85},
            {'content': 'Blurred vision and fatigue occur', 'score': 0.8},
            {'content': 'Weight loss can be a symptom', 'score': 0.75},
            {'content': 'Slow healing wounds indicate diabetes', 'score': 0.7}
        ],
        # Medium confidence case
        [
            {'content': 'Some information about diabetes', 'score': 0.6},
            {'content': 'Blood sugar related content', 'score': 0.55},
            {'content': 'General medical information', 'score': 0.5}
        ],
        # Low confidence case
        [
            {'content': 'Some medical text', 'score': 0.3},
            {'content': 'Unrelated content', 'score': 0.25}
        ],
        # No documents
        []
    ]

    for i, docs in enumerate(test_cases, 1):
        confidence = calculate_retrieval_confidence(docs)
        print(f"\nTest Case {i}:")
        print(f"  Document Count: {confidence['doc_count']}")
        print(f"  Average Score: {confidence['avg_score']:.2f}")
        print(f"  Max Score: {confidence['max_score']:.2f}")
        print(f"  Confidence Score: {confidence['confidence_score']:.2f}")
        print(f"  Is Confident: {confidence['is_confident']}")
        print(f"  Needs Web Search: {confidence['needs_web_search']}")


def test_web_search_decision():
    """Test web search decision making"""
    print("\n" + "=" * 60)
    print("TESTING WEB SEARCH DECISION MAKING")
    print("=" * 60)

    test_scenarios = [
        {
            'query': "What are the symptoms of diabetes?",
            'docs': [
                {'content': 'Diabetes symptoms include increased thirst', 'score': 0.9},
                {'content': 'Frequent urination is a common symptom', 'score': 0.85},
                {'content': 'Blurred vision and fatigue occur', 'score': 0.8}
            ],
            'use_web_search': True
        },
        {
            'query': "something about blood sugar",
            'docs': [
                {'content': 'Some medical information', 'score': 0.4},
                {'content': 'General health content', 'score': 0.35}
            ],
            'use_web_search': True
        },
        {
            'query': "How is Lyme disease transmitted?",
            'docs': [
                {'content': 'Lyme disease is transmitted through ticks', 'score': 0.88},
                {'content': 'Tick bites cause Lyme disease', 'score': 0.82}
            ],
            'use_web_search': False
        },
        {
            'query': "tell me about that medical thing",
            'docs': [],
            'use_web_search': True
        }
    ]

    for i, scenario in enumerate(test_scenarios, 1):
        decision = should_trigger_web_search(
            query=scenario['query'],
            retrieved_docs=scenario['docs'],
            use_web_search=scenario['use_web_search']
        )

        print(f"\nScenario {i}:")
        print(f"  Query: {scenario['query']}")
        print(f"  Documents: {len(scenario['docs'])}")
        print(f"  Web Search Enabled: {scenario['use_web_search']}")
        print(f"  Should Search: {decision['should_search']}")
        print(f"  Reasons: {', '.join(decision['reasons'])}")
        print(f"  Query Clarity: {decision['query_analysis']['clarity_score']:.2f}")
        print(f"  Retrieval Confidence: {decision['retrieval_confidence']['confidence_score']:.2f}")


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("INTELLIGENT SEARCH TRIGGERING TEST SUITE")
    print("=" * 60)

    test_query_clarity()
    test_retrieval_confidence()
    test_web_search_decision()

    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETE")
    print("=" * 60)
    print("\nSummary:")
    print("- Query clarity analysis helps identify vague vs specific questions")
    print("- Retrieval confidence measures quality of found documents")
    print("- Web search is triggered intelligently based on both factors")
    print("- Clear queries with confident retrieval skip web search")
    print("- Vague queries or low confidence retrieval trigger web search")


if __name__ == "__main__":
    main()