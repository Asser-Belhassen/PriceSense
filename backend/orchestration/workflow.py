"""
LangGraph Workflow Orchestration for PriceSense
Connects all 5 agents into cohesive recommendation pipeline
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Callable, Dict, Any, Optional, Literal

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# Import models and agents
from models.state import AgentState
from models.schemas import UserProfile
from agents.agent1_discovery import product_discovery_agent
from agents.agent2_financial import financial_analyzer_agent
from agents.agent2_5_pathfinder import budget_pathfinder_agent
from agents.agent3_recommender import smart_recommender_agent
from agents.agent4_explainer import explainer_agent

logger = logging.getLogger(__name__)


# Per-agent execution timeouts (seconds). A hanging Gemini call or stuck Qdrant
# query previously blocked the entire pipeline indefinitely.
AGENT_TIMEOUTS_S: Dict[str, float] = {
    "discovery": 30.0,    # CLIP encode + Qdrant ANN
    "financial": 20.0,    # RAG + arithmetic
    "pathfinder": 20.0,   # synthesis when budget blocked
    "recommender": 25.0,  # Thompson + collab + ranking
    "explainer": 35.0,    # Gemini LLM (slowest, top-3)
}

# Single shared executor — agents run sequentially per request, so a 4-worker
# pool comfortably covers concurrent requests without thread thrash.
_agent_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")


def _run_with_timeout(name: str, fn: Callable[[AgentState], AgentState], state: AgentState) -> AgentState:
    """Run an agent under a wall-clock timeout. On timeout, record the error
    and return the state unchanged so downstream nodes can still make a best
    effort (e.g. Agent 4 will produce template explanations even if Agent 3
    is empty).
    """
    timeout = AGENT_TIMEOUTS_S.get(name, 30.0)
    future = _agent_executor.submit(fn, state)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeout:
        logger.error(f"Agent '{name}' exceeded {timeout}s timeout — abandoning")
        # Note: the worker thread keeps running until it returns naturally.
        # We can't kill a Python thread safely; this is the documented trade-off.
        state.setdefault("errors", []).append(f"{name} timed out after {timeout}s")
        return state
    except Exception as e:
        logger.error(f"Agent '{name}' raised: {e}", exc_info=True)
        state.setdefault("errors", []).append(f"{name}: {e}")
        return state


# ============================================================================
# AGENT WRAPPER FUNCTIONS
# ============================================================================

def run_discovery(state: AgentState) -> AgentState:
    """Execute Agent 1: Discovery under timeout. Input: query, user_profile."""
    logger.info("=== EXECUTING AGENT 1: DISCOVERY ===")
    result = _run_with_timeout("discovery", product_discovery_agent.execute, state)
    result.setdefault("candidate_products", [])
    logger.info(f"Agent 1 complete: {len(result.get('candidate_products', []))} candidates found")
    return result


def run_financial(state: AgentState) -> AgentState:
    """Execute Agent 2: Financial Analysis under timeout."""
    logger.info("=== EXECUTING AGENT 2: FINANCIAL ANALYSIS ===")
    result = _run_with_timeout("financial", financial_analyzer_agent.execute, state)
    result.setdefault("affordable_products", [])
    result.setdefault("all_unaffordable", False)
    logger.info(
        f"Agent 2 complete: {len(result.get('affordable_products', []))} affordable, "
        f"all_unaffordable={result.get('all_unaffordable', False)}"
    )
    return result


def run_pathfinder(state: AgentState) -> AgentState:
    """Execute Agent 2.5: Budget PathFinder under timeout (conditional)."""
    logger.info("=== EXECUTING AGENT 2.5: BUDGET PATHFINDER ===")
    result = _run_with_timeout("pathfinder", budget_pathfinder_agent.execute, state)
    result.setdefault("alternative_paths", [])
    logger.info(
        f"Agent 2.5 complete: {len(result.get('alternative_paths', []))} paths generated"
    )
    return result


def run_recommender(state: AgentState) -> AgentState:
    """Execute Agent 3: Smart Recommender under timeout."""
    logger.info("=== EXECUTING AGENT 3: SMART RECOMMENDER ===")
    result = _run_with_timeout("recommender", smart_recommender_agent.execute, state)
    result.setdefault("final_recommendations", [])
    logger.info(
        f"Agent 3 complete: {len(result.get('final_recommendations', []))} recommendations"
    )
    return result


def run_explainer(state: AgentState) -> AgentState:
    """Execute Agent 4: Explainer under timeout (slowest, hits Gemini)."""
    logger.info("=== EXECUTING AGENT 4: EXPLAINER ===")
    result = _run_with_timeout("explainer", explainer_agent.execute, state)
    logger.info("Agent 4 complete: Explanations generated")
    return result


# ============================================================================
# CONDITIONAL ROUTING
# ============================================================================

def should_run_pathfinder(state: AgentState) -> Literal["pathfinder", "recommender"]:
    """
    Decide if Agent 2.5 (PathFinder) should run

    Logic:
    - IF all_unaffordable = True → run pathfinder
    - ELSE → skip to recommender

    Returns:
        "pathfinder" | "recommender"
    """
    all_unaffordable = state.get('all_unaffordable', False)

    if all_unaffordable:
        logger.info("ROUTING: All products unaffordable → Agent 2.5 (PathFinder)")
        return "pathfinder"
    else:
        logger.info("ROUTING: Products affordable → Agent 3 (Recommender)")
        return "recommender"


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def create_recommendation_graph() -> StateGraph:
    """
    Create LangGraph workflow for PriceSense

    Graph structure:
    START → Agent1 → Agent2 → [conditional] → Agent3 → Agent4 → END
                              ↓
                         all_unaffordable?
                         ↓YES        ↓NO
                      Agent2.5       skip
                         ↓____________↓
                         Agent3

    Returns:
        Compiled StateGraph
    """
    # Create graph with AgentState
    workflow = StateGraph(AgentState)

    # Add agent nodes
    workflow.add_node("discovery", run_discovery)
    workflow.add_node("financial", run_financial)
    workflow.add_node("pathfinder", run_pathfinder)
    workflow.add_node("recommender", run_recommender)
    workflow.add_node("explainer", run_explainer)

    # Define edges
    workflow.set_entry_point("discovery")

    # Agent 1 → Agent 2 (always)
    workflow.add_edge("discovery", "financial")

    # Agent 2 → conditional routing
    workflow.add_conditional_edges(
        "financial",
        should_run_pathfinder,
        {
            "pathfinder": "pathfinder",
            "recommender": "recommender"
        }
    )

    # Agent 2.5 → Agent 3 (if pathfinder ran)
    workflow.add_edge("pathfinder", "recommender")

    # Agent 3 → Agent 4 (always)
    workflow.add_edge("recommender", "explainer")

    # Agent 4 → END (always)
    workflow.add_edge("explainer", END)

    # Compile graph with memory saver (for state persistence)
    memory = MemorySaver()
    compiled_graph = workflow.compile(checkpointer=memory)

    logger.info("LangGraph workflow compiled successfully")

    return compiled_graph


# ============================================================================
# PUBLIC API
# ============================================================================

# Global graph instance (compiled once)
_recommendation_graph = None


def get_recommendation_graph() -> StateGraph:
    """
    Get or create the compiled recommendation graph

    Returns:
        Compiled StateGraph (singleton)
    """
    global _recommendation_graph
    if _recommendation_graph is None:
        _recommendation_graph = create_recommendation_graph()
    return _recommendation_graph


def run_recommendation_pipeline(
    query: str,
    user_profile: Dict[str, Any],
    image_embedding: Optional[Any] = None,
    config: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Execute the complete recommendation pipeline

    This is the main entry point for running recommendations.

    Args:
        query: User's search query
        user_profile: User's financial profile dict
        config: Optional LangGraph config (for checkpointing)

    Returns:
        Final state dict with recommendations and explanations

    Example:
        >>> result = run_recommendation_pipeline(
        ...     query="laptop for programming",
        ...     user_profile={
        ...         "monthly_income": 5000,
        ...         "credit_score": 720,
        ...         ...
        ...     }
        ... )
        >>> recommendations = result['final_recommendations']
    """
    start_time = time.time()

    logger.info("=" * 80)
    logger.info("STARTING RECOMMENDATION PIPELINE")
    logger.info(f"Query: {query}")
    logger.info("=" * 80)

    # Create initial state
    initial_state = {
        'query': query,
        'user_profile': UserProfile(**(user_profile or {})),
        'image_embedding': image_embedding,
        'candidate_products': [],
        'affordable_products': [],
        'final_recommendations': [],
        'errors': []
    }

    # Get graph
    graph = get_recommendation_graph()

    # Per-user thread_id so concurrent users do not share LangGraph checkpoints.
    # Falls back to "anon" only when the profile is missing a user_id.
    if config is None:
        user_id = (user_profile or {}).get('user_id') or 'anon'
        config = {"configurable": {"thread_id": f"user:{user_id}"}}

    # Execute graph
    try:
        # Run the graph
        final_state = graph.invoke(initial_state, config=config)

        # Calculate total execution time
        total_time = int((time.time() - start_time) * 1000)
        final_state['total_execution_time_ms'] = total_time

        # Log summary
        logger.info("=" * 80)
        logger.info("PIPELINE COMPLETE")
        logger.info(f"Total time: {total_time}ms")
        logger.info(f"Candidates: {len(final_state.get('candidate_products', []))}")
        logger.info(f"Affordable: {len(final_state.get('affordable_products', []))}")
        logger.info(f"Final recommendations: {len(final_state.get('final_recommendations', []))}")
        logger.info(f"Errors: {len(final_state.get('errors', []))}")

        if final_state.get('errors'):
            for error in final_state['errors']:
                logger.warning(f"  - {error}")

        logger.info("=" * 80)

        return final_state

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)

        # Return error state
        return {
            'query': query,
            'final_recommendations': [],
            'errors': [f"Pipeline failed: {str(e)}"],
            'total_execution_time_ms': int((time.time() - start_time) * 1000)
        }


# ============================================================================
# VISUALIZATION (Optional)
# ============================================================================

def visualize_graph(output_path: str = "recommendation_graph.png"):
    """
    Generate visual representation of the graph

    Args:
        output_path: Where to save the image
    """
    try:
        from IPython.display import Image, display

        graph = get_recommendation_graph()

        # Generate graph visualization
        graph_image = graph.get_graph().draw_mermaid_png()

        # Save to file
        with open(output_path, 'wb') as f:
            f.write(graph_image)

        logger.info(f"Graph visualization saved to {output_path}")

        # Display if in notebook
        try:
            display(Image(graph_image))
        except:
            pass

    except ImportError:
        logger.warning("IPython not installed, cannot visualize graph")
    except Exception as e:
        logger.error(f"Error visualizing graph: {e}")
