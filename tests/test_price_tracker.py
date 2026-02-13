"""Tests for price tracking functionality."""

import asyncio
from datetime import datetime

import pytest

from chamber_spot.price_tracker import (
    CloudProvider,
    GPUType,
    PriceTracker,
)


@pytest.fixture
def tracker():
    """Create a price tracker instance."""
    return PriceTracker()


@pytest.mark.asyncio
async def test_fetch_current_prices(tracker):
    """Test fetching current prices."""
    prices = await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        regions=["us-east-1"],
        gpu_types=[GPUType.H100]
    )
    
    assert len(prices) > 0
    assert all(p.provider == CloudProvider.AWS for p in prices)
    assert all(p.gpu_type == GPUType.H100 for p in prices)
    assert all(p.spot_price > 0 for p in prices)
    assert all(p.on_demand_price > p.spot_price for p in prices)


@pytest.mark.asyncio
async def test_fetch_multiple_providers(tracker):
    """Test fetching from multiple providers."""
    prices = await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS, CloudProvider.GCP],
        regions=["us-east-1"],
        gpu_types=[GPUType.A100]
    )
    
    providers = {p.provider for p in prices}
    assert CloudProvider.AWS in providers
    assert CloudProvider.GCP in providers


@pytest.mark.asyncio
async def test_analyze_price_trend(tracker):
    """Test price trend analysis."""
    # Fetch some prices first
    await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        regions=["us-east-1"],
        gpu_types=[GPUType.H100]
    )
    
    # Analyze trend
    trend = tracker.analyze_price_trend(
        CloudProvider.AWS,
        "us-east-1",
        GPUType.H100
    )
    
    assert trend is not None
    assert trend.current_price > 0
    assert 0 <= trend.interruption_probability <= 1.0
    assert trend.trend_direction in ["rising", "falling", "stable"]


@pytest.mark.asyncio
async def test_get_cheapest_option(tracker):
    """Test finding cheapest spot instance."""
    # Fetch prices
    await tracker.fetch_current_prices(
        gpu_types=[GPUType.A100]
    )
    
    cheapest = tracker.get_cheapest_option(GPUType.A100)
    
    assert cheapest is not None
    assert cheapest.gpu_type == GPUType.A100
    assert cheapest.availability is True
    
    # Verify it's actually cheapest
    all_a100_prices = [
        history[-1].spot_price
        for history in tracker.price_history.values()
        if history and history[-1].gpu_type == GPUType.A100 and history[-1].availability
    ]
    assert cheapest.spot_price == min(all_a100_prices)


@pytest.mark.asyncio
async def test_get_savings_potential(tracker):
    """Test savings calculation."""
    await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        regions=["us-east-1"],
        gpu_types=[GPUType.H100]
    )
    
    savings = tracker.get_savings_potential(
        CloudProvider.AWS,
        "us-east-1",
        GPUType.H100
    )
    
    assert savings["spot_price"] > 0
    assert savings["on_demand_price"] > savings["spot_price"]
    assert savings["savings_percent"] > 0


@pytest.mark.asyncio
async def test_price_history_accumulation(tracker):
    """Test that price history accumulates over time."""
    await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        regions=["us-east-1"],
        gpu_types=[GPUType.A100]
    )
    
    initial_count = len(tracker.price_history["aws:us-east-1:a100"])
    
    await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        regions=["us-east-1"],
        gpu_types=[GPUType.A100]
    )
    
    final_count = len(tracker.price_history["aws:us-east-1:a100"])
    assert final_count > initial_count
