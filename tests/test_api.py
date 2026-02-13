"""Tests for FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from chamber_spot.api import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


def test_root_endpoint(client):
    """Test health check endpoint."""
    response = client.get("/")
    
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Chamber Spot Advisor"
    assert data["status"] == "healthy"


def test_get_current_prices(client):
    """Test fetching current prices."""
    response = client.get("/prices/current?providers=aws&gpu_types=h100")
    
    assert response.status_code == 200
    data = response.json()
    assert "prices" in data
    assert data["count"] > 0
    assert all(p["provider"] == "aws" for p in data["prices"])
    assert all(p["gpu_type"] == "h100" for p in data["prices"])


def test_get_price_trend(client):
    """Test price trend analysis endpoint."""
    # First fetch some prices
    client.get("/prices/current?providers=aws&regions=us-east-1&gpu_types=h100")
    
    # Then get trend
    response = client.get("/prices/trend?provider=aws&region=us-east-1&gpu_type=h100")
    
    assert response.status_code == 200
    data = response.json()
    assert "current_price" in data
    assert "interruption_probability" in data
    assert "trend_direction" in data


def test_get_cheapest_option(client):
    """Test cheapest instance finder."""
    # Fetch prices first
    client.get("/prices/current?gpu_types=a100")
    
    response = client.get("/prices/cheapest?gpu_type=a100")
    
    assert response.status_code == 200
    data = response.json()
    assert data["gpu_type"] == "a100"
    assert data["spot_price"] > 0
    assert data["savings_percent"] > 0


def test_checkpoint_recommendation(client):
    """Test checkpoint strategy recommendation."""
    # Fetch prices first
    client.get("/prices/current?providers=aws&regions=us-east-1&gpu_types=h100")
    
    response = client.post("/checkpoint/recommend", json={
        "provider": "aws",
        "region": "us-east-1",
        "gpu_type": "h100",
        "model_size_gb": 50.0,
        "training_duration_hours": 24.0
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "strategy" in data
    assert "interval_minutes" in data
    assert "risk_level" in data
    assert "reasoning" in data


def test_migration_plan(client):
    """Test migration plan creation."""
    # Fetch prices first
    client.get("/prices/current")
    
    response = client.post("/migration/plan", json={
        "current_provider": "aws",
        "current_region": "us-east-1",
        "current_gpu": "h100",
        "current_price": 3.5,
        "interruption_warning_seconds": 300
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "strategy" in data
    assert "primary_target" in data
    assert "urgency" in data
    assert "reasoning" in data


def test_record_training_session(client):
    """Test recording a training session."""
    response = client.post("/savings/record-session", json={
        "session_id": "test-123",
        "start_time": "2026-02-12T10:00:00",
        "end_time": "2026-02-12T20:00:00",
        "provider": "aws",
        "region": "us-east-1",
        "gpu_type": "h100",
        "instance_type": "spot",
        "price_per_hour": 3.5,
        "interruptions": 1,
        "checkpoint_count": 40,
        "checkpoint_overhead_seconds": 2400,
        "migration_overhead_seconds": 300
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "recorded"
    assert data["session_id"] == "test-123"


def test_savings_report(client):
    """Test savings report generation."""
    # First record a session
    client.post("/savings/record-session", json={
        "session_id": "test-456",
        "start_time": "2026-02-12T08:00:00",
        "end_time": "2026-02-12T18:00:00",
        "provider": "aws",
        "region": "us-east-1",
        "gpu_type": "a100",
        "instance_type": "spot",
        "price_per_hour": 1.2,
        "interruptions": 0,
        "checkpoint_count": 20,
        "checkpoint_overhead_seconds": 1200,
        "migration_overhead_seconds": 0
    })
    
    # Get report
    response = client.post("/savings/report", json={})
    
    assert response.status_code == 200
    data = response.json()
    assert "total_compute_hours" in data
    assert "net_savings" in data
    assert "compute_efficiency_percent" in data


def test_compare_strategies(client):
    """Test strategy comparison."""
    response = client.get(
        "/savings/compare?"
        "spot_price=3.5&"
        "on_demand_price=12.0&"
        "training_hours=48&"
        "interruption_probability=0.2&"
        "checkpoint_interval_minutes=15"
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "on_demand_cost" in data
    assert "spot_cost" in data
    assert "savings_percent" in data
    assert "recommendation" in data


def test_invalid_provider(client):
    """Test error handling for invalid provider."""
    response = client.get("/prices/current?providers=invalid")
    
    assert response.status_code == 400


def test_missing_required_params(client):
    """Test error for missing required parameters."""
    response = client.post("/checkpoint/recommend", json={})
    
    assert response.status_code == 422  # Unprocessable Entity
