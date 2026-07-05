"""
Type definitions for PriceSense
"""
from typing import TypedDict, Any, List, Dict, Optional

# AgentState is a TypedDict for LangGraph
class AgentState(TypedDict, total=False):
    """
    Shared state across all agents in the recommendation pipeline

    Keys are optional to allow flexible agent communication.
    """
    # Input
    query: str
    user_profile: Any  # UserProfile object
    image_embedding: Optional[Any]

    # Agent 1 outputs
    candidate_products: List[Any]
    agent1_execution_time: int

    # Agent 2 outputs
    affordable_products: List[Dict[str, Any]]
    all_unaffordable: bool
    agent2_execution_time: int

    # Agent 2.5 outputs (conditional)
    alternative_paths: List[Dict[str, Any]]
    agent2_5_execution_time: int

    # Agent 3 outputs
    final_recommendations: List[Dict[str, Any]]
    agent3_execution_time: int
    recommender_time_ms: int

    # Agent 4 outputs
    agent4_execution_time: int
    explainer_time_ms: int

    # Error tracking
    errors: List[str]

    # Metadata
    total_execution_time_ms: int
    path_taken: str
