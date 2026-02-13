"""Tests for checkpoint advisor functionality."""

import pytest

from chamber_spot.checkpoint_advisor import CheckpointAdvisor, CheckpointStrategy
from chamber_spot.price_tracker import CloudProvider, GPUType, PriceTrend


@pytest.fixture
def advisor():
    """Create checkpoint advisor instance."""
    return CheckpointAdvisor(checkpoint_duration_seconds=60)


@pytest.fixture
def high_risk_trend():
    """Create high-risk price trend."""
    return PriceTrend(
        gpu_type=GPUType.H100,
        provider=CloudProvider.AWS,
        region="us-east-1",
        current_price=5.0,
        avg_price_24h=4.5,
        min_price_24h=3.0,
        max_price_24h=6.0,
        price_volatility=1.2,
        trend_direction="rising",
        interruption_probability=0.6
    )


@pytest.fixture
def low_risk_trend():
    """Create low-risk price trend."""
    return PriceTrend(
        gpu_type=GPUType.H100,
        provider=CloudProvider.AWS,
        region="us-east-1",
        current_price=3.0,
        avg_price_24h=3.2,
        min_price_24h=2.8,
        max_price_24h=3.5,
        price_volatility=0.2,
        trend_direction="stable",
        interruption_probability=0.1
    )


def test_recommend_aggressive_for_high_risk(advisor, high_risk_trend):
    """Test that high risk leads to aggressive checkpointing."""
    recommendation = advisor.recommend_strategy(high_risk_trend)
    
    assert recommendation.strategy == CheckpointStrategy.AGGRESSIVE
    assert recommendation.interval_minutes == 5
    assert recommendation.risk_level == "high"
    assert recommendation.interruption_probability == 0.6


def test_recommend_conservative_for_low_risk(advisor, low_risk_trend):
    """Test that low risk leads to conservative checkpointing."""
    recommendation = advisor.recommend_strategy(low_risk_trend)
    
    assert recommendation.strategy in [CheckpointStrategy.CONSERVATIVE, CheckpointStrategy.MINIMAL]
    assert recommendation.interval_minutes >= 30
    assert recommendation.risk_level == "low"


def test_model_size_affects_overhead(advisor, low_risk_trend):
    """Test that large models have higher overhead estimates."""
    small_model = advisor.recommend_strategy(low_risk_trend, model_size_gb=10)
    large_model = advisor.recommend_strategy(low_risk_trend, model_size_gb=200)
    
    # Both should have low risk strategy
    assert small_model.risk_level == large_model.risk_level
    
    # But overhead calculation should differ (though strategy might be same)
    assert "Large model" in large_model.reasoning


def test_calculate_expected_progress_loss(advisor):
    """Test progress loss calculation."""
    loss = advisor.calculate_expected_progress_loss(
        interruption_probability=0.3,
        checkpoint_interval_minutes=15,
        training_duration_hours=10
    )
    
    assert loss["expected_interruptions"] > 0
    assert loss["expected_progress_loss_minutes"] > 0
    assert loss["recovery_overhead_minutes"] > 0
    assert loss["total_overhead_minutes"] > 0
    assert 0 <= loss["overhead_percent"] <= 100


def test_optimize_checkpoint_interval(advisor):
    """Test checkpoint interval optimization."""
    optimal_interval = advisor.optimize_checkpoint_interval(
        interruption_probability=0.2,
        checkpoint_duration_seconds=60,
        training_duration_hours=24,
        target_overhead_percent=5.0
    )
    
    assert 5 <= optimal_interval <= 60
    assert optimal_interval in [5, 10, 15, 20, 30, 45, 60]


def test_medium_risk_gets_moderate_strategy(advisor):
    """Test medium risk scenarios."""
    medium_risk = PriceTrend(
        gpu_type=GPUType.A100,
        provider=CloudProvider.GCP,
        region="us-west-1",
        current_price=1.8,
        avg_price_24h=1.7,
        min_price_24h=1.5,
        max_price_24h=2.0,
        price_volatility=0.3,
        trend_direction="rising",
        interruption_probability=0.35
    )
    
    recommendation = advisor.recommend_strategy(medium_risk)
    
    assert recommendation.strategy == CheckpointStrategy.MODERATE
    assert recommendation.interval_minutes == 15
    assert recommendation.risk_level == "medium"
