"""Tests for migration planner functionality."""

import pytest

from chamber_spot.migration_planner import MigrationPlanner, MigrationStrategy
from chamber_spot.price_tracker import CloudProvider, GPUType, PriceTracker


@pytest.fixture
def tracker():
    """Create price tracker."""
    return PriceTracker()


@pytest.fixture
def planner(tracker):
    """Create migration planner."""
    return MigrationPlanner(tracker)


@pytest.mark.asyncio
async def test_create_migration_plan_spot_to_spot(planner, tracker):
    """Test migration plan from spot to spot."""
    # Populate price data
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.AWS,
        current_region="us-east-1",
        current_gpu=GPUType.H100,
        current_price=3.5,
        interruption_warning_seconds=600
    )
    
    assert plan.strategy in [MigrationStrategy.SPOT_TO_SPOT, MigrationStrategy.SPOT_TO_ON_DEMAND]
    assert plan.primary_target is not None
    assert plan.estimated_downtime_seconds > 0
    assert plan.urgency in ["immediate", "high", "medium", "low"]


@pytest.mark.asyncio
async def test_immediate_interruption_uses_on_demand(planner, tracker):
    """Test that immediate interruption favors on-demand."""
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.AWS,
        current_region="us-east-1",
        current_gpu=GPUType.A100,
        current_price=1.2,
        interruption_warning_seconds=60  # Only 1 minute!
    )
    
    assert plan.urgency == "immediate"
    assert plan.strategy == MigrationStrategy.SPOT_TO_ON_DEMAND
    assert plan.primary_target.instance_type == "on-demand"


@pytest.mark.asyncio
async def test_migration_stays_in_provider_when_restricted(planner, tracker):
    """Test that migration respects provider restrictions."""
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.AWS,
        current_region="us-east-1",
        current_gpu=GPUType.H100,
        current_price=3.5,
        allow_provider_switch=False
    )
    
    # Primary and all fallbacks should be AWS
    assert plan.primary_target.provider == CloudProvider.AWS
    for fallback in plan.fallback_targets:
        # On-demand fallback might exist
        if fallback.instance_type == "spot":
            assert fallback.provider == CloudProvider.AWS


@pytest.mark.asyncio
async def test_migration_has_fallbacks(planner, tracker):
    """Test that migration plan includes fallback options."""
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.GCP,
        current_region="us-west-2",
        current_gpu=GPUType.A100,
        current_price=1.0
    )
    
    assert len(plan.fallback_targets) > 0


@pytest.mark.asyncio
async def test_estimate_migration_cost(planner, tracker):
    """Test migration cost estimation."""
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.AWS,
        current_region="us-east-1",
        current_gpu=GPUType.H100,
        current_price=3.5
    )
    
    cost = planner.estimate_migration_cost(plan, remaining_training_hours=10)
    
    assert cost["migration_compute_cost"] > 0
    assert cost["downtime_cost"] >= 0
    assert cost["total_cost"] > 0
    assert cost["cost_per_hour"] > 0


@pytest.mark.asyncio
async def test_price_constraint_respected(planner, tracker):
    """Test that migration respects price constraints."""
    await tracker.fetch_current_prices()
    
    plan = await planner.create_migration_plan(
        current_provider=CloudProvider.AWS,
        current_region="us-east-1",
        current_gpu=GPUType.H100,
        current_price=3.0,
        max_price_increase_percent=20.0  # Only allow 20% increase
    )
    
    # Primary target should not exceed constraint (unless it's the only option)
    if plan.primary_target.instance_type == "spot":
        assert plan.primary_target.price_per_hour <= 3.0 * 1.2
