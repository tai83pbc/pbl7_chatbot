"""
Test script for Medical RAG System with Continuous Learning
Tests the complete system functionality
"""

import sys
import requests
import time
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class SystemTester:
    """Test the complete RAG system"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.test_results = []

    def log_test(self, test_name: str, passed: bool, message: str = ""):
        """Log test result"""
        result = {
            'test': test_name,
            'passed': passed,
            'message': message,
            'timestamp': time.time()
        }
        self.test_results.append(result)

        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
        if message:
            print(f"  {message}")

    def test_health_check(self):
        """Test health check endpoint"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            data = response.json()

            passed = (
                response.status_code == 200 and
                data.get('status') == 'healthy' and
                'components' in data
            )

            self.log_test(
                "Health Check",
                passed,
                f"Status: {data.get('status')}, Components: {len(data.get('components', {}))}"
            )

            return passed

        except Exception as e:
            self.log_test("Health Check", False, str(e))
            return False

    def test_query_processing(self):
        """Test query processing endpoint"""
        try:
            test_query = "What are the symptoms of diabetes?"

            response = requests.post(
                f"{self.base_url}/query",
                json={
                    "query": test_query,
                    "top_k": 5,
                    "evaluate": True,
                    "use_web_search": False
                },
                timeout=30
            )

            data = response.json()

            passed = (
                response.status_code == 200 and
                data.get('success') == True and
                data.get('answer') and
                len(data.get('answer', '')) > 10
            )

            self.log_test(
                "Query Processing",
                passed,
                f"Answer length: {len(data.get('answer', ''))} chars"
            )

            return passed

        except Exception as e:
            self.log_test("Query Processing", False, str(e))
            return False

    def test_statistics(self):
        """Test statistics endpoint"""
        try:
            response = requests.get(f"{self.base_url}/statistics", timeout=10)
            data = response.json()

            passed = (
                response.status_code == 200 and
                'knowledge_base' in data and
                'queries' in data and
                'learning' in data
            )

            self.log_test(
                "Statistics",
                passed,
                f"Documents: {data.get('knowledge_base', {}).get('total_documents', 0)}"
            )

            return passed

        except Exception as e:
            self.log_test("Statistics", False, str(e))
            return False

    def test_learning_activities(self):
        """Test learning activities endpoint"""
        try:
            response = requests.get(f"{self.base_url}/learning/recent?limit=5", timeout=10)
            data = response.json()

            passed = (
                response.status_code == 200 and
                'activities' in data
            )

            self.log_test(
                "Learning Activities",
                passed,
                f"Activities: {len(data.get('activities', []))}"
            )

            return passed

        except Exception as e:
            self.log_test("Learning Activities", False, str(e))
            return False

    def test_document_management(self):
        """Test document management endpoints"""
        try:
            # Test adding a document
            test_doc = {
                "content": "Test document for system testing. This is a sample medical text.",
                "source": "test_source",
                "doc_type": "manual",
                "metadata": {"test": True}
            }

            response = requests.post(
                f"{self.base_url}/documents",
                json=test_doc,
                timeout=10
            )

            data = response.json()

            if response.status_code != 200 or not data.get('success'):
                self.log_test("Document Management", False, "Failed to add document")
                return False

            document_id = data.get('document_id')

            # Test getting documents
            response = requests.get(f"{self.base_url}/documents?limit=10", timeout=10)
            data = response.json()

            passed = (
                response.status_code == 200 and
                'documents' in data and
                len(data.get('documents', [])) > 0
            )

            self.log_test(
                "Document Management",
                passed,
                f"Added document ID: {document_id}, Total docs: {len(data.get('documents', []))}"
            )

            return passed

        except Exception as e:
            self.log_test("Document Management", False, str(e))
            return False

    def test_web_search_fallback(self):
        """Test web search fallback functionality"""
        try:
            # Use a query that might trigger web search
            test_query = "What are the latest treatments for rare tropical diseases?"

            response = requests.post(
                f"{self.base_url}/query",
                json={
                    "query": test_query,
                    "top_k": 3,
                    "evaluate": False,
                    "use_web_search": True
                },
                timeout=30
            )

            data = response.json()

            passed = (
                response.status_code == 200 and
                data.get('success') == True
            )

            self.log_test(
                "Web Search Fallback",
                passed,
                f"Query processed: {test_query[:30]}..."
            )

            return passed

        except Exception as e:
            self.log_test("Web Search Fallback", False, str(e))
            return False

    def test_multiple_queries(self):
        """Test processing multiple queries"""
        try:
            test_queries = [
                "What causes diabetes?",
                "How is pneumonia diagnosed?",
                "What are the symptoms of asthma?"
            ]

            successful_queries = 0

            for query in test_queries:
                try:
                    response = requests.post(
                        f"{self.base_url}/query",
                        json={
                            "query": query,
                            "top_k": 3,
                            "evaluate": False,
                            "use_web_search": False
                        },
                        timeout=20
                    )

                    if response.status_code == 200:
                        data = response.json()
                        if data.get('success'):
                            successful_queries += 1

                except Exception:
                    pass

            passed = successful_queries == len(test_queries)

            self.log_test(
                "Multiple Queries",
                passed,
                f"Successful: {successful_queries}/{len(test_queries)}"
            )

            return passed

        except Exception as e:
            self.log_test("Multiple Queries", False, str(e))
            return False

    def run_all_tests(self):
        """Run all tests"""
        print("=" * 60)
        print("MEDICAL RAG SYSTEM - AUTOMATED TESTS")
        print("=" * 60)
        print()

        # Wait for server to be ready
        print("Waiting for server to be ready...")
        time.sleep(2)

        # Run tests
        self.test_health_check()
        self.test_statistics()
        self.test_learning_activities()
        self.test_query_processing()
        self.test_document_management()
        self.test_web_search_fallback()
        self.test_multiple_queries()

        # Print summary
        print()
        print("=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)

        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result['passed'])
        failed_tests = total_tests - passed_tests

        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests} ✓")
        print(f"Failed: {failed_tests} ✗")
        print(f"Success Rate: {(passed_tests/total_tests*100):.1f}%")

        if failed_tests > 0:
            print()
            print("Failed Tests:")
            for result in self.test_results:
                if not result['passed']:
                    print(f"  ✗ {result['test']}: {result['message']}")

        print("=" * 60)

        return failed_tests == 0


def main():
    """Main test function"""
    import argparse

    parser = argparse.ArgumentParser(description="Test Medical RAG System")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the API"
    )
    parser.add_argument(
        "--wait",
        type=int,
        default=5,
        help="Seconds to wait before starting tests"
    )

    args = parser.parse_args()

    print(f"Testing system at: {args.url}")
    print(f"Waiting {args.wait} seconds for server to start...")
    time.sleep(args.wait)

    tester = SystemTester(args.url)
    success = tester.run_all_tests()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()