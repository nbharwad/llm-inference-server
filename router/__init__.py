from enum import Enum
from typing import Literal


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"


SIMPLE_KEYWORDS = {
    "what", "how", "explain", "define", "describe",
    "simple", "brief", "quick", "list", "name"
}
MIN_COMPLEX_LENGTH = 50


class QueryClassifier:
    """
    Classifies incoming queries as simple or complex based on
    heuristics: prompt length and keyword analysis.
    """
    
    @staticmethod
    def classify(prompt: str) -> QueryComplexity:
        """
        Classify query complexity.
        
        simple: prompt < 50 chars OR contains simple keywords
        complex: otherwise
        """
        prompt_lower = prompt.lower().strip()
        
        if len(prompt) < MIN_COMPLEX_LENGTH:
            return QueryComplexity.SIMPLE
        
        words = set(prompt_lower.split())
        if words.intersection(SIMPLE_KEYWORDS):
            return QueryComplexity.SIMPLE
        
        return QueryComplexity.COMPLEX
    
    @staticmethod
    def get_routing_reason(
        complexity: QueryComplexity,
        forced: bool = False
    ) -> str:
        """Get the routing reason string."""
        if forced:
            return "forced"
        if complexity == QueryComplexity.SIMPLE:
            return "simple_query"
        return "complex_query"
