"""
Test script for the new SearchAgent with crawling, extraction, and scoring
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agents.search_agent import SearchAgent
import json


def test_basic_search():
    """Test basic search without crawling"""
    print("=" * 80)
    print("TEST 1: Basic Search (No Crawling)")
    print("=" * 80)

    agent = SearchAgent(enable_crawling=False)
    agent.initialize()

    query = "What are the symptoms of diabetes?"
    results = agent.search(query, max_results=3, top_k=3)

    print(f"\nQuery: {query}")
    print(f"Results found: {len(results)}\n")

    for i, result in enumerate(results, 1):
        print(f"Result {i}:")
        print(f"  Title: {result.get('title', 'N/A')[:80]}")
        print(f"  Source: {result.get('source', 'N/A')}")
        print(f"  URL: {result.get('url', 'N/A')[:80]}")
        print(f"  Snippet: {result.get('snippet', 'N/A')[:100]}...")
        print()


def test_search_with_crawling():
    """Test search with crawling and extraction"""
    print("=" * 80)
    print("TEST 2: Search with Crawling and Extraction")
    print("=" * 80)

    agent = SearchAgent(enable_crawling=True)
    agent.initialize()

    query = "What causes high blood pressure?"
    results = agent.search(query, max_results=2, top_k=2)

    print(f"\nQuery: {query}")
    print(f"Results found: {len(results)}\n")

    for i, result in enumerate(results, 1):
        print(f"Result {i}:")
        print(f"  Title: {result.get('title', 'N/A')[:80]}")
        print(f"  Source: {result.get('source', 'N/A')}")
        print(f"  URL: {result.get('url', 'N/A')[:80]}")
        print(f"  Crawled: {result.get('crawled', False)}")
        print(f"  Word Count: {result.get('word_count', 0)}")

        # Show scores
        scores = result.get('scores', {})
        if scores:
            print(f"  Scores:")
            print(f"    Relevance: {scores.get('relevance', 'N/A')}")
            print(f"    Authority: {scores.get('authority', 'N/A')}")
            print(f"    Freshness: {scores.get('freshness', 'N/A')}")
            print(f"    Combined: {scores.get('combined', 'N/A')}")

        # Show extracted content
        extracted = result.get('extracted')
        if extracted and isinstance(extracted, dict):
            print(f"  Extracted Content:")
            summary = extracted.get('summary', '')
            if summary:
                print(f"    Summary: {summary[:100]}...")
            else:
                print(f"    Summary: N/A")
            print(f"    Symptoms: {len(extracted.get('symptoms', []))} items")
            print(f"    Causes: {len(extracted.get('causes', []))} items")
            print(f"    Treatment: {len(extracted.get('treatment', []))} items")

        print()


def test_medical_info_extraction():
    """Test medical information extraction"""
    print("=" * 80)
    print("TEST 3: Medical Information Extraction")
    print("=" * 80)

    agent = SearchAgent(enable_crawling=True)
    agent.initialize()

    query = "How is asthma treated?"
    results = agent.search(query, max_results=2, top_k=2)

    medical_info = agent.extract_medical_info(results)

    print(f"\nQuery: {query}")
    print(f"Medical info extracted: {len(medical_info)} items\n")

    for i, info in enumerate(medical_info, 1):
        print(f"Medical Info {i}:")
        print(f"  Title: {info.get('title', 'N/A')[:80]}")
        print(f"  Source: {info.get('source', 'N/A')}")
        print(f"  Authority Score: {info.get('authority_score', 'N/A')}")
        print(f"  Relevance Score: {info.get('relevance_score', 'N/A')}")
        print(f"  Is Authoritative: {info.get('is_authoritative', False)}")

        if info.get('symptoms'):
            print(f"  Symptoms: {info['symptoms'][:3]}")
        if info.get('causes'):
            print(f"  Causes: {info['causes'][:3]}")
        if info.get('treatment'):
            print(f"  Treatment: {info['treatment'][:3]}")

        print()


def test_safety_assessment():
    """Test medical safety assessment"""
    print("=" * 80)
    print("TEST 4: Medical Safety Assessment")
    print("=" * 80)

    agent = SearchAgent(enable_crawling=False)
    agent.initialize()

    queries = [
        "aspirin and warfarin interaction",
        "symptoms of common cold",
        "emergency signs of heart attack"
    ]

    for query in queries:
        results = agent.search(query, max_results=2, top_k=2)
        safety = agent.assess_medical_safety(query, results)

        print(f"\nQuery: {query}")
        print(f"  Is Drug Query: {safety.get('is_drug_query', False)}")
        print(f"  Risk Level: {safety.get('risk_level', 'N/A')}")
        print(f"  Requires Medical Advice: {safety.get('requires_medical_advice', False)}")
        print(f"  Warnings: {len(safety.get('safety_warnings', []))} found")

        if safety.get('safety_warnings'):
            print(f"  Top Warning: {safety['safety_warnings'][0]}")

        print()


def test_formatted_output():
    """Test formatted output for LLM context"""
    print("=" * 80)
    print("TEST 5: Formatted Output")
    print("=" * 80)

    agent = SearchAgent(enable_crawling=True)
    agent.initialize()

    query = "What is pneumonia?"
    results = agent.search(query, max_results=2, top_k=2)

    formatted = agent.format_search_results(results)

    print(f"\nQuery: {query}")
    print("\nFormatted Output:")
    print(formatted)


def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("SEARCH AGENT TEST SUITE")
    print("Testing: Web Crawling, Content Extraction, Quality Scoring")
    print("=" * 80 + "\n")

    try:
        # Test 1: Basic search
        test_basic_search()
        input("\nPress Enter to continue to next test...")

        # Test 2: Search with crawling
        test_search_with_crawling()
        input("\nPress Enter to continue to next test...")

        # Test 3: Medical info extraction
        test_medical_info_extraction()
        input("\nPress Enter to continue to next test...")

        # Test 4: Safety assessment
        test_safety_assessment()
        input("\nPress Enter to continue to next test...")

        # Test 5: Formatted output
        test_formatted_output()

        print("\n" + "=" * 80)
        print("ALL TESTS COMPLETED")
        print("=" * 80)

    except KeyboardInterrupt:
        print("\n\nTests interrupted by user")
    except Exception as e:
        print(f"\n\nError during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
