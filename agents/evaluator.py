"""
Agent 4: KPI Evaluator Agent
Evaluates system performance using rule-based and NLP-based metrics (no LLM)
"""

from typing import List, Dict, Any, Optional
from utils.logging import get_logger
from evaluation import KPIMetrics, THSCalculator

logger = get_logger(__name__)


class KPIEvaluatorAgent:
    """
    KPI Evaluator Agent - Agent 4 in the Agentic RAG system
    Evaluates system performance using rule-based and NLP-based metrics
    Does NOT use LLM for evaluation
    """

    def __init__(self):
        """Initialize KPI Evaluator Agent"""
        self.kpi_metrics = KPIMetrics()
        self.ths_calculator = THSCalculator()
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the evaluator components"""
        if self._initialized:
            logger.info("KPI Evaluator Agent already initialized")
            return

        logger.info("Initializing KPI Evaluator Agent...")
        self._initialized = True
        logger.info("KPI Evaluator Agent initialized successfully")

    def evaluate_generation(
        self,
        answer: str,
        retrieved_docs: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a generated answer

        Args:
            answer: Generated answer to evaluate
            retrieved_docs: List of retrieved documents (for citation evaluation)

        Returns:
            Dictionary containing evaluation metrics
        """
        if not self._initialized:
            self.initialize()

        logger.info("Evaluating generated answer...")

        # Calculate basic KPI metrics
        expected_sources = len(retrieved_docs) if retrieved_docs else 0
        kpi_results = self.kpi_metrics.calculate_all_metrics(answer, expected_sources)

        # Calculate THS scores
        ths_results = self.ths_calculator.calculate_from_metrics(kpi_results)

        # Combine results
        evaluation_results = {
            'kpi_metrics': kpi_results,
            'ths_scores': ths_results,
            'interpretation': self.ths_calculator.interpret_ths_score(ths_results['basic_ths']),
            'expected_sources': expected_sources,
            'actual_citations': kpi_results.get('citation_score', 0) * expected_sources if expected_sources > 0 else 0
        }

        logger.info(f"Evaluation complete. THS: {ths_results['basic_ths']:.3f}")
        return evaluation_results

    def evaluate_refinement(
        self,
        original_answer: str,
        refined_answer: str,
        retrieved_docs: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the improvement from refinement

        Args:
            original_answer: Original generated answer
            refined_answer: Refined answer
            retrieved_docs: List of retrieved documents

        Returns:
            Dictionary containing comparison metrics
        """
        if not self._initialized:
            self.initialize()

        logger.info("Evaluating refinement improvement...")

        # Evaluate both answers
        original_evaluation = self.evaluate_generation(original_answer, retrieved_docs)
        refined_evaluation = self.evaluate_generation(refined_answer, retrieved_docs)

        # Compare KPI metrics
        kpi_comparison = self.kpi_metrics.compare_metrics(
            original_evaluation['kpi_metrics'],
            refined_evaluation['kpi_metrics']
        )

        # Compare THS scores
        ths_comparison = self.ths_calculator.compare_ths_scores(
            original_evaluation['ths_scores'],
            refined_evaluation['ths_scores']
        )

        # Calculate hallucination reduction
        hallucination_reduction = self.ths_calculator.calculate_hallucination_reduction(
            original_evaluation['kpi_metrics'],
            refined_evaluation['kpi_metrics']
        )

        # Calculate clarity improvement
        clarity_improvement = {
            'original_clarity': original_evaluation['kpi_metrics'].get('clarity_score', 0),
            'refined_clarity': refined_evaluation['kpi_metrics'].get('clarity_score', 0),
            'clarity_change': refined_evaluation['kpi_metrics'].get('clarity_score', 0) -
                           original_evaluation['kpi_metrics'].get('clarity_score', 0),
            'clarity_percent_change': (
                (refined_evaluation['kpi_metrics'].get('clarity_score', 0) -
                 original_evaluation['kpi_metrics'].get('clarity_score', 0)) /
                original_evaluation['kpi_metrics'].get('clarity_score', 1) * 100
                if original_evaluation['kpi_metrics'].get('clarity_score', 0) > 0 else 0
            )
        }

        comparison_results = {
            'original_evaluation': original_evaluation,
            'refined_evaluation': refined_evaluation,
            'kpi_comparison': kpi_comparison,
            'ths_comparison': ths_comparison,
            'hallucination_reduction': hallucination_reduction,
            'clarity_improvement': clarity_improvement,
            'overall_improvement': self._calculate_overall_improvement(
                hallucination_reduction, clarity_improvement
            )
        }

        logger.info(f"Refinement evaluation complete. Overall improvement: {comparison_results['overall_improvement']:.2f}")
        return comparison_results

    def _calculate_overall_improvement(
        self,
        hallucination_reduction: Dict[str, float],
        clarity_improvement: Dict[str, float]
    ) -> float:
        """
        Calculate overall improvement score

        Args:
            hallucination_reduction: Hallucination reduction metrics
            clarity_improvement: Clarity improvement metrics

        Returns:
            Overall improvement score (0-1)
        """
        # Weight different aspects of improvement
        weights = {
            'ths_reduction': 0.4,
            'clarity_improvement': 0.3,
            'citation_improvement': 0.2,
            'word_count_efficiency': 0.1
        }

        scores = {}

        # THS reduction (lower is better, so negative change is good)
        ths_change = hallucination_reduction.get('basic_ths_reduction', 0)
        scores['ths_reduction'] = max(0, min(1, -ths_change / 2.0))  # Normalize to 0-1

        # Clarity improvement
        clarity_change = clarity_improvement.get('clarity_change', 0)
        scores['clarity_improvement'] = max(0, min(1, clarity_change))

        # Citation improvement (would need more detailed tracking)
        scores['citation_improvement'] = 0.5  # Placeholder

        # Word count efficiency (refined should be more concise)
        scores['word_count_efficiency'] = 0.5  # Placeholder

        # Calculate weighted average
        overall_improvement = sum(weights[k] * scores[k] for k in weights)

        return overall_improvement

    def evaluate_full_pipeline(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        generated_answer: str,
        refined_answer: str
    ) -> Dict[str, Any]:
        """
        Evaluate the full pipeline performance

        Args:
            query: Original user query
            retrieved_docs: List of retrieved documents
            generated_answer: Answer from Generator Agent
            refined_answer: Answer from Refiner Agent

        Returns:
            Dictionary containing comprehensive evaluation results
        """
        if not self._initialized:
            self.initialize()

        logger.info("Evaluating full pipeline performance...")

        # Evaluate generation
        generation_evaluation = self.evaluate_generation(generated_answer, retrieved_docs)

        # Evaluate refinement
        refinement_evaluation = self.evaluate_refinement(
            generated_answer, refined_answer, retrieved_docs
        )

        # Comprehensive results
        full_evaluation = {
            'query': query,
            'retrieved_docs_count': len(retrieved_docs),
            'generation_evaluation': generation_evaluation,
            'refinement_evaluation': refinement_evaluation,
            'pipeline_summary': {
                'total_improvement': refinement_evaluation['overall_improvement'],
                'hallucination_risk_reduction': abs(refinement_evaluation['hallucination_reduction']['basic_ths_reduction']),
                'clarity_improvement': refinement_evaluation['clarity_improvement']['clarity_change'],
                'final_quality_score': refinement_evaluation['refined_evaluation']['kpi_metrics'].get('clarity_score', 0),
                'final_ths_score': refinement_evaluation['refined_evaluation']['ths_scores']['basic_ths'],
                'final_interpretation': refinement_evaluation['refined_evaluation']['interpretation']
            }
        }

        logger.info("Full pipeline evaluation complete")
        return full_evaluation

    def batch_evaluate(
        self,
        evaluations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Aggregate results from multiple evaluations

        Args:
            evaluations: List of evaluation results

        Returns:
            Dictionary containing aggregated metrics
        """
        if not evaluations:
            return {'error': 'No evaluations provided'}

        logger.info(f"Aggregating {len(evaluations)} evaluations...")

        # Aggregate KPI metrics
        aggregated_kpi = {}
        kpi_keys = evaluations[0].get('generation_evaluation', {}).get('kpi_metrics', {}).keys()

        for key in kpi_keys:
            values = [
                eval.get('generation_evaluation', {}).get('kpi_metrics', {}).get(key, 0)
                for eval in evaluations
            ]
            aggregated_kpi[key] = {
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'std': (sum((x - sum(values) / len(values)) ** 2 for x in values) / len(values)) ** 0.5
            }

        # Aggregate THS scores
        aggregated_ths = {}
        ths_keys = evaluations[0].get('generation_evaluation', {}).get('ths_scores', {}).keys()

        for key in ths_keys:
            values = [
                eval.get('generation_evaluation', {}).get('ths_scores', {}).get(key, 0)
                for eval in evaluations
            ]
            aggregated_ths[key] = {
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'std': (sum((x - sum(values) / len(values)) ** 2 for x in values) / len(values)) ** 0.5
            }

        # Aggregate improvement metrics
        aggregated_improvement = {
            'overall_improvement': {
                'mean': sum(
                    eval.get('refinement_evaluation', {}).get('overall_improvement', 0)
                    for eval in evaluations
                ) / len(evaluations),
                'min': min(
                    eval.get('refinement_evaluation', {}).get('overall_improvement', 0)
                    for eval in evaluations
                ),
                'max': max(
                    eval.get('refinement_evaluation', {}).get('overall_improvement', 0)
                    for eval in evaluations
                )
            }
        }

        batch_results = {
            'total_evaluations': len(evaluations),
            'aggregated_kpi_metrics': aggregated_kpi,
            'aggregated_ths_scores': aggregated_ths,
            'aggregated_improvement': aggregated_improvement
        }

        logger.info("Batch evaluation aggregation complete")
        return batch_results

    def __call__(self, answer: str, retrieved_docs: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Alias for evaluate_generation method

        Args:
            answer: Generated answer to evaluate
            retrieved_docs: List of retrieved documents

        Returns:
            Dictionary containing evaluation metrics
        """
        return self.evaluate_generation(answer, retrieved_docs)