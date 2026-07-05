"""
Integration Tests for PriceSense API
Tests authentication, profile, search, and trace endpoints
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


# =============================================================================
# Test Data
# =============================================================================
TEST_USER = {
    "email": "test@example.com",
    "password": "TestPass123",
    "name": "Test User"
}

TEST_PROFILE = {
    "monthly_income": 5000.0,
    "monthly_expenses": 2500.0,
    "current_debt": 10000.0,
    "savings": 15000.0,
    "credit_score_range": "good",
    "risk_tolerance": "moderate"
}


# =============================================================================
# Authentication Tests
# =============================================================================
class TestAuthentication:
    """Test authentication endpoints"""

    def test_register_success(self):
        """Test user registration"""
        response = client.post(
            "/api/v1/auth/register",
            json=TEST_USER
        )
        assert response.status_code == 201
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert "refresh_token" in response.cookies

    def test_register_duplicate_email(self):
        """Test registration with existing email"""
        # Register first time
        client.post("/api/v1/auth/register", json=TEST_USER)

        # Try again with same email
        response = client.post("/api/v1/auth/register", json=TEST_USER)
        assert response.status_code == 409
        data = response.json()
        assert data["error_code"] == "USER_EXISTS"

    def test_login_success(self):
        """Test successful login"""
        # Register user first
        client.post("/api/v1/auth/register", json=TEST_USER)

        # Login
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": TEST_USER["email"],
                "password": TEST_USER["password"]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data

    def test_login_invalid_credentials(self):
        """Test login with wrong password"""
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": TEST_USER["email"],
                "password": "WrongPassword123"
            }
        )
        assert response.status_code == 401
        data = response.json()
        assert data["error_code"] == "INVALID_CREDENTIALS"

    def test_get_current_user(self):
        """Test /auth/me endpoint"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Get current user
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == TEST_USER["email"]
        assert data["name"] == TEST_USER["name"]
        assert data["role"] == "USER"

    def test_unauthorized_access(self):
        """Test accessing protected endpoint without token"""
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 401
        data = response.json()
        assert data["error_code"] == "UNAUTHORIZED"


# =============================================================================
# Profile Tests
# =============================================================================
class TestProfile:
    """Test profile endpoints"""

    def test_create_profile(self):
        """Test creating financial profile"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Create profile
        response = client.post(
            "/api/v1/profile",
            headers={"Authorization": f"Bearer {token}"},
            json=TEST_PROFILE
        )
        assert response.status_code == 201
        data = response.json()
        assert data["monthly_income"] == TEST_PROFILE["monthly_income"]
        assert "id" in data
        assert "created_at" in data

    def test_get_profile(self):
        """Test retrieving profile"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Create profile
        client.post(
            "/api/v1/profile",
            headers={"Authorization": f"Bearer {token}"},
            json=TEST_PROFILE
        )

        # Get profile
        response = client.get(
            "/api/v1/profile",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["monthly_income"] == TEST_PROFILE["monthly_income"]

    def test_get_financial_health(self):
        """Test financial health calculation"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Create profile
        client.post(
            "/api/v1/profile",
            headers={"Authorization": f"Bearer {token}"},
            json=TEST_PROFILE
        )

        # Get financial health
        response = client.get(
            "/api/v1/profile/health",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "debt_to_income_ratio" in data
        assert "disposable_income" in data
        assert "safe_purchase_limit" in data
        assert "dti_status" in data
        assert data["debt_to_income_ratio"] >= 0


# =============================================================================
# Search Tests
# =============================================================================
class TestSearch:
    """Test search endpoints"""

    def test_search_without_profile(self):
        """Test search without financial profile"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Search
        response = client.post(
            "/api/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "query": "wireless headphones",
                "search_type": "text",
                "page": 1,
                "page_size": 10
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "trace_id" in data
        assert "products" in data
        assert isinstance(data["products"], list)

    def test_search_with_profile(self):
        """Test search with financial profile"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Create profile
        client.post(
            "/api/v1/profile",
            headers={"Authorization": f"Bearer {token}"},
            json=TEST_PROFILE
        )

        # Search
        response = client.post(
            "/api/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "query": "laptop",
                "search_type": "text",
                "filters": {
                    "min_price": 100,
                    "max_price": 500
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "products" in data

        # Check financial analysis is present
        if len(data["products"]) > 0:
            product = data["products"][0]
            assert "financial_analysis" in product
            assert "affordability_status" in product["financial_analysis"]

    def test_record_interaction(self):
        """Test recording user interaction"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Search first to get products and trace_id
        search_response = client.post(
            "/api/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "headphones"}
        )
        trace_id = search_response.json()["trace_id"]

        # Record interaction
        response = client.post(
            "/api/v1/search/interaction",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "product_id": "prod_001",
                "interaction_type": "click",
                "trace_id": trace_id
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "reward_signal" in data


# =============================================================================
# Trace Tests
# =============================================================================
class TestTrace:
    """Test trace/observability endpoints"""

    def test_get_trace(self):
        """Test retrieving agent trace"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Perform search to generate trace
        search_response = client.post(
            "/api/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            json={"query": "laptop"}
        )
        trace_id = search_response.json()["trace_id"]

        # Get trace
        response = client.get(
            f"/api/v1/trace/{trace_id}",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["trace_id"] == trace_id
        assert "agents" in data
        assert len(data["agents"]) > 0
        assert data["agents"][0]["agent"] == "discovery"

    def test_list_user_traces(self):
        """Test listing user's traces"""
        # Register and get token
        reg_response = client.post("/api/v1/auth/register", json=TEST_USER)
        token = reg_response.json()["access_token"]

        # Perform multiple searches
        for query in ["laptop", "headphones", "mouse"]:
            client.post(
                "/api/v1/search",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": query}
            )

        # List traces
        response = client.get(
            "/api/v1/trace",
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "traces" in data
        assert data["total"] >= 3


# =============================================================================
# Health Tests
# =============================================================================
class TestHealth:
    """Test health endpoints"""

    def test_health_check(self):
        """Test basic health endpoint"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_readiness_check(self):
        """Test readiness probe"""
        response = client.get("/api/v1/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data
        assert "checks" in data

    def test_liveness_check(self):
        """Test liveness probe"""
        response = client.get("/api/v1/health/live")
        assert response.status_code == 200
        data = response.json()
        assert data["alive"] is True


# =============================================================================
# OpenAPI Tests
# =============================================================================
class TestOpenAPI:
    """Test OpenAPI documentation"""

    def test_openapi_json(self):
        """Test OpenAPI schema endpoint"""
        response = client.get("/api/v1/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "paths" in data
        assert data["info"]["title"] == "PriceSense API"

    def test_docs_available(self):
        """Test Swagger UI is available"""
        response = client.get("/api/v1/docs")
        assert response.status_code == 200
        assert "swagger" in response.text.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
