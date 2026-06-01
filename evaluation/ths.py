"""
THS (Total Hallucination Score) calculation
Implements both basic and extended THS formulas
"""

from typing import Dict, Optional
from utils.logging import get_logger
from config import THS_WEIGHTS, NUM_AGENTS

logger = get_logger(__name__)


class THSCalculator:
    """
    Total Hallucination Score calculator
    Measures overall hallucination tendency in RAG outputs
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None, num_agents: int = NUM_AGENTS):
        """
        Initialize THS calculator

        Args:
            weights: Dictionary of weights for THS components (w1, w2, w3, w4)
            num_agents: Number of agents in the system
        """
        self.weights = weights if weights else THS_WEIGHTS
        self.num_agents = num_agents

    def calculate_basic_ths(self, fcd: float, fgr: float, fdf: float, ecs: float) -> float:
        """
        Calculate basic THS score
        THS = (FCD - (FGR + FDF + ECS)) / NA

        Args:
            fcd: Factual Claim Density
            fgr: Factual Grounding References
            fdf: Fictional Disclaimer Frequency
            ecs: Explicit Contextualization Score

        Returns:
            Basic THS score
        """
        numerator = fcd - (fgr + fdf + ecs)
        ths = numerator / self.num_agents
        return ths

    def calculate_extended_ths(
        self,
        fcd: float,
        fgr: float,
        fdf: float,
        ecs: float,
        weights: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Calculate extended THS score with weighted components
        THSn = (w1*FCD - (w2*FGR + w3*FDF + w4*ECS)) / (NA*(w1+w2+w3+w4))

        Args:
            fcd: Factual Claim Density
            fgr: Factual Grounding References
            fdf: Fictional Disclaimer Frequency
            ecs: Explicit Contextualization Score
            weights: Optional custom weights

        Returns:
            Extended THS score
        """
        w = weights if weights else self.weights

        w1 = w.get('w1', 1.0)
        w2 = w.get('w2', 1.0)
        w3 = w.get('w3', 1.0)
        w4 = w.get('w4', 1.0)

        numerator = (w1 * fcd) - (w2 * fgr + w3 * fdf + w4 * ecs)
        denominator = self.num_agents * (w1 + w2 + w3 + w4)

        if denominator == 0:
            logger.warning("Denominator is zero in extended THS calculation")
            return 0.0

        ths_extended = numerator / denominator
        return ths_extended

    def calculate_from_metrics(self, metrics: Dict[str, float], use_extended: bool = True) -> Dict[str, float]:
        """
        Calculate THS scores from metrics dictionary

        Args:
            metrics: Dictionary containing FCD, FGR, FDF, ECS
            use_extended: Whether to use extended formula

        Returns:
            Dictionary containing THS scores
        """
        fcd = metrics.get('fcd', 0.0)
        fgr = metrics.get('fgr', 0.0)
        fdf = metrics.get('fdf', 0.0)
        ecs = metrics.get('ecs', 0.0)

        basic_ths = self.calculate_basic_ths(fcd, fgr, fdf, ecs)

        if use_extended:
            extended_ths = self.calculate_extended_ths(fcd, fgr, fdf, ecs)
        else:
            extended_ths = basic_ths

        return {
            'basic_ths': basic_ths,
            'extended_ths': extended_ths,
            'fcd': fcd,
            'fgr': fgr,
            'fdf': fdf,
            'ecs': ecs
        }

    def interpret_ths_score(self, ths_score: float) -> str:
        """
        Interpret THS score and provide qualitative assessment

        Args:
            ths_score: THS score to interpret

        Returns:
            Qualitative interpretation
        """
        if ths_score > 2.0:
            return "High hallucination risk - Many factual claims without proper grounding"
        elif ths_score > 1.0:
            return "Moderate hallucination risk - Some factual claims need better grounding"
        elif ths_score > 0.0:
            return "Low hallucination risk - Generally well-grounded responses"
        elif ths_score > -1.0:
            return "Very low hallucination risk - Well-grounded with proper disclaimers"
        else:
            return "Minimal hallucination risk - Excellent grounding and contextualization"

    def compare_ths_scores(self, ths_before: Dict[str, float], ths_after: Dict[str, float]) -> Dict[str, Any]:
        """
        Compare THS scores before and after refinement

        Args:
            ths_before: THS scores before refinement
            ths_after: THS scores after refinement

        Returns:
            Dictionary containing comparison results
        """
        comparison = {}

        for key in ['basic_ths', 'extended_ths']:
            if key in ths_before and key in ths_after:
                before_val = ths_before[key]
                after_val = ths_after[key]
                change = after_val - before_val
                percent_change = (change / before_val * 100) if before_val != 0 else 0

                comparison[key] = {
                    'before': before_val,
                    'after': after_val,
                    'change': change,
                    'percent_change': percent_change,
                    'interpretation_before': self.interpret_ths_score(before_val),
                    'interpretation_after': self.interpret_ths_score(after_val)
                }

        return comparison

    def calculate_hallucination_reduction(self, metrics_before: Dict[str, float], metrics_after: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate hallucination reduction metrics

        Args:
            metrics_before: Metrics before refinement
            metrics_after: Metrics after refinement

        Returns:
            Dictionary containing reduction metrics
        """
        ths_before = self.calculate_from_metrics(metrics_before)
        ths_after = self.calculate_from_metrics(metrics_after)

        comparison = self.compare_ths_scores(ths_before, ths_after)

        # Calculate overall reduction
        basic_reduction = comparison.get('basic_ths', {}).get('change', 0.0)
        extended_reduction = comparison.get('extended_ths', {}).get('change', 0.0)

        return {
            'basic_ths_reduction': basic_reduction,
            'extended_ths_reduction': extended_reduction,
            'basic_ths_percent_reduction': comparison.get('basic_ths', {}).get('percent_change', 0.0),
            'extended_ths_percent_reduction': comparison.get('extended_ths', {}).get('percent_change', 0.0),
            'interpretation_before': comparison.get('basic_ths', {}).get('interpretation_before', ''),
            'interpretation_after': comparison.get('basic_ths', {}).get('interpretation_after', '')
        }