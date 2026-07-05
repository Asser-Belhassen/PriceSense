"""
Agent 3: Smart Recommender
Applies Thompson Sampling, collaborative filtering, and diversity injection
to rank and recommend products

ARCHITECTURE:
Uses MCP tools abstraction for loose coupling:
- thompson_sample_ranking tool (instead of direct ThompsonSamplingEngine)
- Clean separation of concerns
- Testable with mocked tools
"""
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
import numpy as np

# Optional imports for type hints (fallback to Any if not available)
try:
    from models.state import AgentState
    from models.schemas import UserProfile, Product, Recommendation
except ImportError:
    AgentState = Dict[str, Any]
    UserProfile = Any
    Product = Any
    Recommendation = Any

# MCP Tools (Model Context Protocol abstraction)
from tools.mcp_tools import thompson_sample_ranking

try:
    from core.qdrant_client import qdrant_manager
    from core.embeddings import MultimodalEmbedder
    from qdrant_client.models import Filter, FieldCondition, Range
    QDRANT_AVAILABLE = True
except ImportError:
    qdrant_manager = None
    MultimodalEmbedder = None
    Filter = None
    FieldCondition = None
    Range = None
    QDRANT_AVAILABLE = False

try:
    from core.redis_client import redis_manager
    REDIS_AVAILABLE = True
except ImportError:
    redis_manager = None
    REDIS_AVAILABLE = False

try:
    from collaborative_filtering import CollaborativeFilter
    COLLAB_AVAILABLE = True
except ImportError:
    CollaborativeFilter = None
    COLLAB_AVAILABLE = False

from core.config import settings

logger = logging.getLogger(__name__)


class SmartRecommenderAgent:
    """
    Agent 3: Intelligent Product Ranking

    Responsibilities:
    1. Thompson Sampling scoring from Redis α,β parameters
    2. Financial scoring from Agent 2 (0.0-1.0)
    3. RAGAS re-ranking for answer quality
    4. K-Means cluster alternatives for serendipity
    5. Epsilon-Greedy diversity injection
    6. Return top 10 ranked recommendations

    🔒 SCORE CONTRACT (LOCKED):
    - Thompson Sampling (0.4 weight): Bandit-based exploration
    - Financial Score (0.3 weight): From Agent 2 (0.0-1.0)
    - RAGAS Relevancy (0.2 weight): Query-product match quality
    - Diversity Bonus (0.1 weight): Cluster variety

    All scores normalized to 0.0-1.0 before weighting.
    """

    def __init__(self):
        self.epsilon = 0.15  # 15% exploration rate

        # 🔒 SCORE CONTRACT: These weights are LOCKED (sum to 1.0)
        self.thompson_weight = 0.4
        self.financial_weight = 0.3
        self.ragas_weight = 0.2
        self.collaborative_weight = 0.1  # Replaces unused diversity slot in composite

        # Collaborative filter (singleton)
        self._collab = CollaborativeFilter() if COLLAB_AVAILABLE else None

        logger.info("Smart Recommender Agent initialized with MCP tools")

    def execute(self, state: Union[Dict[str, Any], AgentState]) -> Union[Dict[str, Any], AgentState]:
        """
        Rank affordable products using multi-factor intelligence

        Args:
            state: Current agent state with affordable_products

        Returns:
            Updated state with top 10 recommendations
        """
        start_time = self._get_timestamp()
        logger.info("Agent 3: Starting smart recommendation")

        try:
            affordable_products = state.get('affordable_products', [])

            if not affordable_products:
                logger.warning("Agent 3: No affordable products to recommend")
                state['final_recommendations'] = []
                return state

            logger.info(f"Ranking {len(affordable_products)} affordable products")

            # Step 1: Collect all product IDs for batch Thompson ranking
            product_ids = [
                item['product'].product_id if hasattr(item['product'], 'product_id')
                else item['product']['product_id']
                for item in affordable_products
            ]

            # Get Thompson scores in one batch call (production-safe)
            thompson_scores = self._get_thompson_scores(product_ids)
            logger.info(f"Thompson Sampling: Ranked {len(thompson_scores)} products")

            # Step 2: Calculate all scores for each product
            scored_products = []
            user_profile = state.get('user_profile')

            # Pre-load collaborative filtering context once (avoids N Qdrant calls)
            collab_ctx = self._load_collab_context(user_profile)

            for item in affordable_products:
                product = item['product']
                product_id = product.product_id if hasattr(product, 'product_id') else product['product_id']

                # Get financial score from Agent 2 (already 0.0-1.0)
                financial_score = item.get('financial_score', 0.5)

                # 🔒 CONTRACT: All scores MUST be normalized to 0.0-1.0 before weighting
                scores = {
                    'thompson': thompson_scores.get(product_id, 50.0) / 100.0,
                    'financial': financial_score,
                    'ragas': self._calculate_ragas_score(
                        product=product,
                        query=state['query']
                    ) / 100.0,
                    'collaborative': self._calculate_collaborative_score(
                        product=product,
                        ctx=collab_ctx
                    ) / 100.0,
                }

                # Composite (weights locked, sum = 1.0)
                composite_score = (
                    scores['thompson'] * self.thompson_weight +
                    scores['financial'] * self.financial_weight +
                    scores['ragas'] * self.ragas_weight +
                    scores['collaborative'] * self.collaborative_weight
                )

                scored_products.append({
                    'product': product,
                    'affordability': item['affordability'],
                    'financial_score': financial_score,
                    'thompson_score': scores['thompson'] * 100.0,
                    'ragas_score': scores['ragas'] * 100.0,
                    'collaborative_score': scores['collaborative'] * 100.0,
                    'composite_score': composite_score,
                    'diversity_bonus': 0.0,
                    'final_score': composite_score
                })

            # Step 3: Apply diversity injection (epsilon-greedy) if user profile available
            if user_profile:
                scored_products = self._apply_diversity_injection(scored_products, user_profile)

            # Step 4: Sort by final score
            ranked_products = sorted(scored_products, key=lambda x: x['final_score'], reverse=True)

            # Step 5: Take top 10
            top_10 = ranked_products[:10]

            # Log top 3 for debugging
            logger.info("Top 3 recommendations:")
            for i, item in enumerate(top_10[:3], 1):
                prod = item['product']
                prod_name = prod.name if hasattr(prod, 'name') else prod['name']
                logger.info(f"  {i}. {prod_name} (Thompson: {item['thompson_score']:.1f}, Final: {item['final_score']:.1f})")

            # Step 6: Find cluster alternatives for each top product
            enriched_recommendations = []
            for rank, item in enumerate(top_10, 1):
                product = item['product']
                alternatives = self._find_cluster_alternatives(product, limit=2)

                recommendation = {
                    'rank': rank,
                    'product': product,
                    'scores': {
                        'thompson': item['thompson_score'],
                        'ragas': item['ragas_score'],
                        'collaborative': item.get('collaborative_score', 0.0),
                        'diversity_bonus': item['diversity_bonus'],
                        'composite': item['composite_score'] * 100.0,
                        'financial': item['financial_score']
                    },
                    'final_score': item['final_score'] * 100.0,  # Display as 0-100
                    'affordability': item['affordability'],
                    'cluster_alternatives': alternatives,
                    'explanation': self._generate_explanation(item, rank)
                }

                enriched_recommendations.append(recommendation)

            # Update state
            state['final_recommendations'] = enriched_recommendations
            state['recommender_time_ms'] = int(self._get_timestamp() - start_time)

            logger.info(f"Agent 3 complete: Generated {len(enriched_recommendations)} recommendations in {state['recommender_time_ms']}ms")
            logger.info(f"Agent 3 DEBUG: State now has {len(state.get('final_recommendations', []))} recommendations")

            return state

        except Exception as e:
            logger.error(f"Agent 3 error: {e}", exc_info=True)
            state['errors'] = state.get('errors', []) + [f"Recommendation failed: {str(e)}"]
            state['final_recommendations'] = []
            return state

    def _get_thompson_scores(self, product_ids: List[str]) -> Dict[str, float]:
        """
        Get Thompson Sampling scores for a batch of products.

        Uses MCP tool abstraction for loose coupling.

        Args:
            product_ids: List of product identifiers

        Returns:
            Dictionary mapping product_id to Thompson score (0-100 scale)
        """
        try:
            if not product_ids:
                return {}

            # Use Thompson Sampling tool (loose coupling)
            tool_result = thompson_sample_ranking.invoke({
                "product_ids": product_ids
            })

            # Handle tool failure gracefully
            if not tool_result["success"]:
                logger.warning(f"Thompson ranking tool failed: {tool_result['error']}")
                # Return uniform scores (50.0) on error - never crash Agent 3
                return {product_id: 50.0 for product_id in product_ids}

            # Extract scores from tool result
            # Tool returns scores in [0, 1] range, scale to [0, 100]
            thompson_scores = {
                product_id: score * 100
                for product_id, score in tool_result["data"]["scores"].items()
            }

            logger.debug(f"Thompson batch ranking: {len(thompson_scores)} products scored")
            return thompson_scores

        except Exception as e:
            logger.warning(f"Error in Thompson batch ranking: {e}")
            # Return uniform scores (50.0) on error - never crash Agent 3
            return {product_id: 50.0 for product_id in product_ids}

    def _load_collab_context(self, user_profile: Optional[Any]) -> Optional[Dict[str, Any]]:
        """Pull user vectors + purchase history from Qdrant once per request.

        Returns None when collaborative filtering can't run (no profile,
        no Qdrant, or cold-start with no transactions).
        """
        if not (self._collab and QDRANT_AVAILABLE and qdrant_manager and user_profile):
            return None

        user_id = getattr(user_profile, 'user_id', None)
        if not user_id:
            return None

        try:
            # Pull current user's embedding
            user_vec = self._fetch_user_vector(user_id)
            if user_vec is None:
                return None

            # Pull a sample of other users and their purchase history.
            # Kept small (top 50) to bound latency.
            all_user_vectors, purchase_history = self._fetch_users_and_history(
                exclude_user_id=user_id, limit=50
            )
            if not all_user_vectors or not purchase_history:
                return None

            return {
                'user_vector': user_vec,
                'all_user_vectors': all_user_vectors,
                'purchase_history': purchase_history,
            }
        except Exception as e:
            logger.warning(f"Collab context unavailable: {e}")
            return None

    def _fetch_user_vector(self, user_id: str) -> Optional[List[float]]:
        """Retrieve a user's embedding from Qdrant users collection."""
        try:
            point_id = self._stable_id(user_id)
            points = qdrant_manager.client.retrieve(
                collection_name=settings.qdrant_collection_users,
                ids=[point_id],
                with_vectors=True,
                with_payload=False,
            )
            if points and points[0].vector:
                vec = points[0].vector
                return list(vec.values())[0] if isinstance(vec, dict) else list(vec)
        except Exception as e:
            logger.debug(f"User vector fetch failed for {user_id}: {e}")
        return None

    def _fetch_users_and_history(
        self, exclude_user_id: str, limit: int
    ) -> Tuple[Dict[str, List[float]], Dict[str, List[str]]]:
        """Fetch a bounded set of (user_id → vector) and (user_id → product_ids)."""
        user_vectors: Dict[str, List[float]] = {}
        try:
            scroll_result = qdrant_manager.client.scroll(
                collection_name=settings.qdrant_collection_users,
                limit=limit,
                with_vectors=True,
                with_payload=True,
            )
            for point in scroll_result[0]:
                uid = point.payload.get('user_id') if point.payload else None
                if not uid or uid == exclude_user_id:
                    continue
                vec = point.vector
                if vec is None:
                    continue
                user_vectors[uid] = list(vec.values())[0] if isinstance(vec, dict) else list(vec)
        except Exception as e:
            logger.debug(f"User scroll failed: {e}")
            return {}, {}

        purchase_history: Dict[str, List[str]] = {}
        for uid in user_vectors:
            try:
                txns = qdrant_manager.get_user_transactions(uid, action='purchase')
                pids = [t.get('product_id') for t in txns if t.get('product_id')]
                if pids:
                    purchase_history[uid] = pids
            except Exception:
                continue

        return user_vectors, purchase_history

    @staticmethod
    def _stable_id(key: str) -> int:
        import hashlib
        return int(hashlib.sha1(str(key).encode('utf-8')).hexdigest()[:15], 16)

    def _calculate_collaborative_score(
        self,
        product: Any,
        ctx: Optional[Dict[str, Any]]
    ) -> float:
        """Collaborative filtering score for a product, 0-100.

        Returns 50.0 (neutral) when context is unavailable so cold-start users
        aren't penalized.
        """
        if not ctx or not self._collab:
            return 50.0
        try:
            product_id = product.product_id if hasattr(product, 'product_id') else product['product_id']
            return float(self._collab.calculate_product_score_for_user(
                product_id=product_id,
                user_vector=ctx['user_vector'],
                all_user_vectors=ctx['all_user_vectors'],
                purchase_history=ctx['purchase_history'],
            ))
        except Exception as e:
            logger.debug(f"Collab score failed for product: {e}")
            return 50.0

    def _calculate_ragas_score(
        self,
        product: Any,
        query: str
    ) -> float:
        """RAGAS-style query-product relevancy, 0-100.

        Uses the cosine similarity already computed by Qdrant during Agent 1's
        vector search (stored as `similarity_score` on the Product object).
        This is what RAGAS `answer_relevancy` measures over embeddings, without
        the per-product LLM call latency that the full RAGAS pipeline imposes.
        """
        sim = getattr(product, 'similarity_score', None)
        if sim is None and isinstance(product, dict):
            sim = product.get('similarity_score') or product.get('score')
        if sim is None:
            return 50.0  # Neutral when relevancy signal is missing

        try:
            sim = float(sim)
        except (TypeError, ValueError):
            return 50.0

        # Cosine similarity from Qdrant is already in [0, 1]; clip and scale.
        sim = max(0.0, min(1.0, sim))
        return sim * 100.0

    def _apply_diversity_injection(
        self,
        scored_products: List[Dict[str, Any]],
        user_profile: UserProfile
    ) -> List[Dict[str, Any]]:
        """
        Apply epsilon-greedy exploration for diversity

        Strategy:
        - Positions 1-7: Keep best scores (exploitation)
        - Positions 8-9: Moderate randomization
        - Position 10: Force different cluster (serendipity)

        Args:
            scored_products: All scored products
            user_profile: User profile for cluster preference

        Returns:
            Products with diversity bonus applied
        """
        if len(scored_products) < 3:
            return scored_products  # Can't apply diversity with < 3 products

        # Sort by composite score first
        ranked = sorted(scored_products, key=lambda x: x['composite_score'], reverse=True)

        # Top 7: Keep as is (exploitation)
        top_7 = ranked[:7]
        remaining = ranked[7:]

        # Positions 8-9: Add randomization
        if len(remaining) >= 2:
            # Add noise to scores
            for item in remaining[:2]:
                noise = np.random.normal(0, 0.05)  # ±5% noise
                item['diversity_bonus'] = noise * 10
                item['final_score'] = item['composite_score'] + item['diversity_bonus']

        # Position 10: Force different cluster
        if len(remaining) >= 3:
            # Find a product from different cluster than top pick
            top_cluster = top_7[0]['product'].cluster_id if hasattr(top_7[0]['product'], 'cluster_id') else top_7[0]['product'].get('cluster_id')

            different_cluster_idx = None
            for i, item in enumerate(remaining):
                cluster = item['product'].cluster_id if hasattr(item['product'], 'cluster_id') else item['product'].get('cluster_id')
                if cluster != top_cluster:
                    different_cluster_idx = i
                    break

            if different_cluster_idx is not None:
                # Boost score for serendipity
                remaining[different_cluster_idx]['diversity_bonus'] = 15
                remaining[different_cluster_idx]['final_score'] = remaining[different_cluster_idx]['composite_score'] + 15

        return top_7 + remaining

    def _find_cluster_alternatives(
        self,
        product: Any,
        limit: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Find 2-3 similar products in same cluster

        Args:
            product: Reference product
            limit: Number of alternatives to return

        Returns:
            List of alternative products
        """
        try:
            cluster_id = product.cluster_id if hasattr(product, 'cluster_id') else product.get('cluster_id')
            product_id = product.product_id if hasattr(product, 'product_id') else product['product_id']

            if cluster_id is None:
                return []

            # Query for products in same cluster
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="cluster_id",
                        match={'value': cluster_id}
                    ),
                    FieldCondition(
                        key="in_stock",
                        match={'value': True}
                    )
                ]
            )

            results = qdrant_manager.client.scroll(
                collection_name=settings.qdrant_collection_products,
                scroll_filter=filter_condition,
                limit=limit + 2,  # Get extra to filter out the main product
                with_vectors=False
            )

            alternatives = []
            if results:
                for point in results[0]:
                    payload = point.payload
                    if payload['product_id'] != product_id:  # Skip the main product
                        alternatives.append({
                            'product_id': payload['product_id'],
                            'name': payload['name'],
                            'price': payload['price'],
                            'rating': payload.get('rating', 0),
                            'num_reviews': payload.get('num_reviews', 0)
                        })

                        if len(alternatives) >= limit:
                            break

            return alternatives

        except Exception as e:
            logger.warning(f"Error finding cluster alternatives: {e}")
            return []

    def _generate_explanation(
        self,
        item: Dict[str, Any],
        rank: int
    ) -> str:
        """
        Generate human-readable explanation for recommendation

        Args:
            item: Scored product item
            rank: Ranking position

        Returns:
            Explanation string
        """
        product = item['product']
        product_name = product.name if hasattr(product, 'name') else product['name']
        product_rating = product.rating if hasattr(product, 'rating') else product.get('rating', 0)
        scores = item

        # Build explanation based on top factors
        reasons = []

        # Thompson Sampling
        if scores['thompson_score'] > 70:
            reasons.append("✅ Popular choice (high engagement)")

        # Collaborative filtering
        if scores.get('collaborative_score', 0) > 60:
            reasons.append("✅ Similar users love this")

        # RAGAS relevancy
        if scores['ragas_score'] > 70:
            reasons.append("✅ Perfect match for your search")

        # Rating
        if product_rating > 4.5:
            reasons.append(f"⭐ Highly rated ({product_rating}/5)")

        # Financial
        affordability = item['affordability']
        if affordability.get('can_afford_cash'):
            reasons.append("💰 Affordable with cash")
        elif affordability.get('can_afford_financing'):
            reasons.append("💳 Available with financing")

        if not reasons:
            reasons.append("🎯 Strong overall match")

        reason_text = " • ".join(reasons)

        return f"#{rank} {product_name} - {reason_text}"

    def _get_timestamp(self) -> float:
        """Get current timestamp in milliseconds"""
        import time
        return time.time() * 1000


# Global agent instance
smart_recommender_agent = SmartRecommenderAgent()
