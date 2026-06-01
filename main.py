"""
Main pipeline for Agentic RAG System
Orchestrates all agents: Retriever → Generator → Refiner → Evaluator
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import json
from datetime import datetime
from agents.learning_agent import get_learning_agent
from utils.logging import setup_logger, get_logger
from agents import RetrieverAgent, GeneratorAgent, RefinerAgent, KPIEvaluatorAgent, SearchAgent, StorageAgent
from config import DATA_DIR, VECTOR_DB_DIR, LEARNING_QUALITY_THRESHOLD

# Setup main logger
logger = setup_logger("main_pipeline")


class AgenticRAGPipeline:
    """
    Main pipeline for Agentic RAG System
    Orchestrates the four-agent architecture
    """

    def __init__(self, data_dir: Path = DATA_DIR, vector_db_dir: Path = VECTOR_DB_DIR):
        """
        Initialize the Agentic RAG pipeline

        Args:
            data_dir: Directory containing data files
            vector_db_dir: Directory containing vector database
        """
        self.data_dir = data_dir
        self.vector_db_dir = vector_db_dir

        # Initialize agents
        self.retriever_agent = RetrieverAgent(data_dir, vector_db_dir)
        self.generator_agent = GeneratorAgent()
        self.refiner_agent = RefinerAgent()
        self.evaluator_agent = KPIEvaluatorAgent()
        self.search_agent = SearchAgent()
        self.storage_agent = StorageAgent()

        # Pipeline state
        self._initialized = False
        self.pipeline_stats = {
            'total_queries': 0,
            'successful_queries': 0,
            'failed_queries': 0,
            'average_response_time': 0.0,
            'total_response_time': 0.0
        }

    def initialize(self) -> None:
        """Initialize all agents in the pipeline"""
        if self._initialized:
            logger.info("Pipeline already initialized")
            return

        logger.info("=" * 60)
        logger.info("INITIALIZING AGENTIC RAG PIPELINE")
        logger.info("=" * 60)

        try:
            # Initialize Retriever Agent
            logger.info("[1/6] Initializing Retriever Agent...")
            self.retriever_agent.initialize()
            logger.info("✓ Retriever Agent initialized")

            # Initialize Generator Agent
            logger.info("[2/6] Initializing Generator Agent...")
            self.generator_agent.initialize()
            logger.info("✓ Generator Agent initialized")

            # Initialize Refiner Agent
            logger.info("[3/6] Initializing Refiner Agent...")
            self.refiner_agent.initialize()
            logger.info("✓ Refiner Agent initialized")

            # Initialize Evaluator Agent
            logger.info("[4/6] Initializing KPI Evaluator Agent...")
            self.evaluator_agent.initialize()
            logger.info("✓ KPI Evaluator Agent initialized")

            # Initialize Search Agent
            logger.info("[5/6] Initializing Search Agent...")
            self.search_agent.initialize()
            logger.info("✓ Search Agent initialized")

            # Initialize Storage Agent
            logger.info("[6/6] Initializing Storage Agent...")
            self.storage_agent.initialize()
            logger.info("✓ Storage Agent initialized")

            self._initialized = True
            logger.info("=" * 60)
            logger.info("PIPELINE INITIALIZATION COMPLETE")
            logger.info("=" * 60)

        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise

    def process_query(self, query, top_k=5, evaluate=True, debug=False):
        if not self._initialized:
            self.initialize()

        start_time = datetime.now()
        self.pipeline_stats['total_queries'] += 1

        try:
            # ✅ Step 0: Check learned knowledge FIRST (Continuous Learning)
            # If we have high-quality learned answer for similar query, use it directly
            learned_knowledge = self.storage_agent.get_learned_knowledge(
                query=query,
                min_quality=LEARNING_QUALITY_THRESHOLD,
                limit=3
            )

            # Check if any learned knowledge is similar enough
            use_learned = None
            if learned_knowledge:
                for learned in learned_knowledge:
                    # Simple similarity check: if query contains key words from learned query
                    learned_query_words = set(learned['query'].lower().split())
                    current_query_words = set(query.lower().split())
                    overlap = learned_query_words.intersection(current_query_words)

                    # If >50% word overlap, use this learned answer
                    if len(overlap) >= len(learned_query_words) * 0.5:
                        use_learned = learned
                        logger.info(f"Found similar learned knowledge (quality: {learned['quality_score']:.2f})")
                        break

            if use_learned:
                # Use learned knowledge directly - skip retrieval, generation
                total_time = (datetime.now() - start_time).total_seconds()
                logger.info(f"Using learned knowledge for query: {query[:50]}...")

                return {
                    'query': query,
                    'success': True,
                    'answer': use_learned['answer'],
                    'refined_answer': use_learned['answer'],
                    'from_learned_knowledge': True,
                    'learned_knowledge_id': use_learned['id'],
                    'learned_quality_score': use_learned['quality_score'],
                    'timing': {
                        'retrieval_time': 0,
                        'generation_time': 0,
                        'refinement_time': 0,
                        'total_time': total_time
                    }
                }

            # ✅ Step 1: Retrieve (only if no learned knowledge found)
            retrieved_docs = self.retriever_agent.retrieve(query, top_k=top_k)
            retrieval_time = (datetime.now() - start_time).total_seconds()

            # ✅ Khai báo trước tránh NameError
            search_results = []

            if not retrieved_docs or len(retrieved_docs) < 2:
                search_results = self.search_agent.search(query, max_results=5)

                if search_results:
                    search_docs = []
                    for result in search_results:
                        search_docs.append({
                            'content': result.get('snippet', ''),
                            'metadata': {
                            'source': result.get('source', 'web'),
                            'type': 'web_search',
                            'url': result.get('url', '')
                        },
                        'score': 1.0
                    })
                    retrieved_docs.extend(search_docs)

            if not retrieved_docs:
                return {'query': query, 'error': 'No relevant documents found', 'success': False}

        # ✅ Step 2: Lưu query
            query_id = self.storage_agent.save_query(
                query=query,
                query_type="standard",
                success=True,
                response_time=0.0
            )

        # ✅ Step 3: Lưu retrieved docs
            self.storage_agent.save_retrieved_documents(
                query_id=query_id,
                documents=retrieved_docs
            )

        # ✅ Step 4: Lưu search results nếu có
            if search_results:
                self.storage_agent.save_search_results(
                    query_id=query_id,
                    results=search_results
                )

        # ✅ Step 5: Generate TRƯỚC rồi mới lưu
            generation_start = datetime.now()
            generation_result = self.generator_agent.generate(query, retrieved_docs)
            generated_answer = generation_result['answer']
            generation_time = (datetime.now() - generation_start).total_seconds()

            answer_id = self.storage_agent.save_generated_answer(
                query_id=query_id,
                answer=generated_answer,
                word_count=generation_result['word_count'],
                sentence_count=generation_result['sentence_count'],
                sources_used=generation_result['sources_used']
            )

        # ✅ Step 6: Refine TRƯỚC rồi mới lưu
            refinement_start = datetime.now()
            refinement_result = self.refiner_agent.refine(generated_answer, retrieved_docs)
            refined_answer = refinement_result['refined_answer']
            refinement_time = (datetime.now() - refinement_start).total_seconds()
            refined_quality_score = refinement_result['refined_quality']['quality_score']

            self.storage_agent.save_refined_answer(
                query_id=query_id,
                original_answer_id=answer_id,
                refined_answer=refined_answer,
                improvement_score=refinement_result['improvement']['quality_score_change'],
                refinement_method=refinement_result['refinement_method']
            )

            # ✅ Continuous Learning: Save high-quality results from web search to Knowledge Base
            if search_results and refined_quality_score >= LEARNING_QUALITY_THRESHOLD:
                logger.info(f"High-quality web search result (quality: {refined_quality_score:.2f}) - Saving to learned knowledge")
                self.storage_agent.save_learned_knowledge(
                    query=query,
                    answer=refined_answer,
                    quality_score=refined_quality_score,
                    sources_used=generation_result['sources_used'],
                    learned_from_search=True
                )

        # ✅ Step 7: Evaluate TRƯỚC rồi mới lưu
            evaluation_result = None
            evaluation_time = 0
            if evaluate:
                evaluation_start = datetime.now()
                evaluation_result = self.evaluator_agent.evaluate_full_pipeline(
                    query=query,
                    retrieved_docs=retrieved_docs,
                    generated_answer=generated_answer,
                    refined_answer=refined_answer
                )
                evaluation_time = (datetime.now() - evaluation_start).total_seconds()

                self.storage_agent.save_evaluation_results(
                    query_id=query_id,
                    evaluation=evaluation_result
                )
            learning_agent = get_learning_agent()
            learning_agent.learn_from_query(
                query=query,
                retrieved_docs=retrieved_docs,
                confidence_score=evaluation_result.get('confidence_score', 0.5),
                answer_quality=evaluation_result.get('quality_score', 0.0)
            )

        # ✅ Step 8: Cập nhật response_time thực tế
            total_time = (datetime.now() - start_time).total_seconds()
            self.storage_agent.update_query_response_time(
                query_id=query_id,
                response_time=total_time
            )

        # Update stats
            self.pipeline_stats['successful_queries'] += 1
            self.pipeline_stats['total_response_time'] += total_time
            self.pipeline_stats['average_response_time'] = (
                self.pipeline_stats['total_response_time'] /
                self.pipeline_stats['successful_queries']
            )

            result = {
                'query': query,
                'success': True,
                'timing': {
                    'retrieval_time': retrieval_time,
                    'generation_time': generation_time,
                    'refinement_time': refinement_time,
                    'evaluation_time': evaluation_time,
                    'total_time': total_time
                },
                'retrieval': {
                    'documents_count': len(retrieved_docs),
                    'documents': retrieved_docs if debug else [
                        doc['content'][:100] + '...' for doc in retrieved_docs
                    ]
                },
                'generation': {
                    'answer': generated_answer,
                    'word_count': generation_result['word_count'],
                    'sources_used': generation_result['sources_used']
                },
                'refinement': {
                    'answer': refined_answer,
                    'improvement': refinement_result['improvement'],
                    'refinement_method': refinement_result['refinement_method']
                }
            }

            if evaluation_result:
                result['evaluation'] = evaluation_result

            return result
        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            print(f"Pipeline processing failed: {e}")
            self.pipeline_stats['failed_queries'] += 1
            return {
                'query': query,
                'error': str(e),
                'success': False
            }

    def batch_process_queries(
        self,
        queries: List[str],
        top_k: int = 5,
        evaluate: bool = True
    ) -> Dict[str, Any]:
        """
        Process multiple queries in batch

        Args:
            queries: List of user queries
            top_k: Number of documents to retrieve per query
            evaluate: Whether to run evaluation

        Returns:
            Dictionary containing batch results
        """
        logger.info(f"Processing {len(queries)} queries in batch...")

        results = []
        successful = 0
        failed = 0

        for i, query in enumerate(queries, 1):
            logger.info(f"Processing query {i}/{len(queries)}")

            result = self.process_query(query, top_k=top_k, evaluate=evaluate, debug=False)

            results.append(result)

            if result['success']:
                successful += 1
            else:
                failed += 1

        # Aggregate evaluation results if available
        batch_evaluation = None
        if evaluate and successful > 0:
            evaluations = [
                result['evaluation'] for result in results
                if result.get('success') and result.get('evaluation')
            ]
            if evaluations:
                batch_evaluation = self.evaluator_agent.batch_evaluate(evaluations)

        batch_result = {
            'total_queries': len(queries),
            'successful_queries': successful,
            'failed_queries': failed,
            'success_rate': successful / len(queries) if queries else 0,
            'results': results,
            'batch_evaluation': batch_evaluation,
            'pipeline_stats': self.pipeline_stats
        }

        logger.info(f"Batch processing complete: {successful}/{len(queries)} successful")
        return batch_result

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get pipeline statistics

        Returns:
            Dictionary containing pipeline statistics
        """
        return {
            'stats': self.pipeline_stats.copy(),
            'initialized': self._initialized,
            'agents': {
                'retriever': self.retriever_agent._initialized,
                'generator': self.generator_agent._initialized,
                'refiner': self.refiner_agent._initialized,
                'evaluator': self.evaluator_agent._initialized
            }
        }

    def save_results(self, results: Dict[str, Any], output_path: Path) -> None:
        """
        Save pipeline results to file

        Args:
            results: Results dictionary
            output_path: Path to save results
        """
        logger.info(f"Saving results to {output_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        logger.info("Results saved successfully")

    def __call__(self, query: str, top_k: int = 5, evaluate: bool = True) -> Dict[str, Any]:
        """
        Alias for process_query method

        Args:
            query: User query
            top_k: Number of documents to retrieve
            evaluate: Whether to run evaluation

        Returns:
            Dictionary containing pipeline results
        """
        return self.process_query(query, top_k=top_k, evaluate=evaluate)


def main():
    """
    Main function to run the Agentic RAG pipeline
    """
    # Initialize pipeline
    pipeline = AgenticRAGPipeline()

    # Example queries
    test_queries = [
        "What are the symptoms of diabetes?",
        "How is Lyme disease transmitted?",
        "What causes liver inflammation?"
    ]

    # Process queries
    results = pipeline.batch_process_queries(test_queries, top_k=5, evaluate=True)

    # Print summary
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Total queries: {results['total_queries']}")
    print(f"Successful: {results['successful_queries']}")
    print(f"Failed: {results['failed_queries']}")
    print(f"Success rate: {results['success_rate']:.2%}")

    if results.get('batch_evaluation'):
        print("\nBatch Evaluation Results:")
        eval_results = results['batch_evaluation']
        print(f"Average THS: {eval_results['aggregated_ths_scores']['basic_ths']['mean']:.3f}")
        print(f"Average Clarity: {eval_results['aggregated_kpi_metrics']['clarity_score']['mean']:.3f}")
        print(f"Average Improvement: {eval_results['aggregated_improvement']['overall_improvement']['mean']:.3f}")

    # Save results
    output_path = Path("results") / f"pipeline_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    pipeline.save_results(results, output_path)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()