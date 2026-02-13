"""Tests for savings calculator functionality."""

from datetime import datetime, timedelta

import pytest

from chamber_spot.price_tracker import CloudProvider, GPUType
from chamber_spot.savings_calculator import SavingsCalculator, TrainingSession


@pytest.fixture
def calculator():
    """Create savings calculator."""
    return SavingsCalculator()


@pytest.fixture
def sample_spot_session():
    """Create sample spot training session."""
    start = datetime.now() - timedelta(hours=10)
    end = datetime.now()
    
    return TrainingSession(
        session_id="test-spot-1",
        start_time=start,
        end_time=end,
        provider=CloudProvider.AWS,
        region="us-east-1",
        gpu_type=GPUType.H100,
        instance_type="spot",
        price_per_hour=3.5,
        interruptions=2,
        checkpoint_count=40,
        checkpoint_overhead_seconds=2400,  # 40 min
        migration_overhead_seconds=600  # 10 min
    )


@pytest.fixture
def sample_on_demand_session():
    """Create sample on-demand session."""
    start = datetime.now() - timedelta(hours=5)
    end = datetime.now()
    
    return TrainingSession(
        session_id="test-od-1",
        start_time=start,
        end_time=end,
        provider=CloudProvider.AWS,
        region="us-east-1",
        gpu_type=GPUType.H100,
        instance_type="on-demand",
        price_per_hour=12.0,
        interruptions=0,
        checkpoint_count=10,
        checkpoint_overhead_seconds=600,
        migration_overhead_seconds=0
    )


def test_record_session(calculator, sample_spot_session):
    """Test recording training sessions."""
    calculator.record_session(sample_spot_session)
    
    assert len(calculator.sessions) == 1
    assert calculator.sessions[0].session_id == "test-spot-1"


def test_calculate_session_cost(calculator, sample_spot_session):
    """Test single session cost calculation."""
    cost = calculator.calculate_session_cost(sample_spot_session)
    
    assert cost["duration_hours"] == 10.0
    assert cost["compute_cost"] == 35.0  # 10 hours * $3.5/hr
    assert cost["overhead_hours"] > 0
    assert cost["interruptions"] == 2


def test_generate_savings_report(calculator, sample_spot_session, sample_on_demand_session):
    """Test comprehensive savings report generation."""
    calculator.record_session(sample_spot_session)
    calculator.record_session(sample_on_demand_session)
    
    report = calculator.generate_savings_report()
    
    assert report.total_compute_hours == 15.0  # 10 + 5
    assert report.spot_hours == 10.0
    assert report.on_demand_hours == 5.0
    assert report.actual_cost > 0
    assert report.on_demand_equivalent_cost > report.actual_cost
    assert report.gross_savings > 0
    assert report.net_savings > 0
    assert report.interruption_count == 2


def test_empty_report(calculator):
    """Test report generation with no sessions."""
    report = calculator.generate_savings_report()
    
    assert report.total_compute_hours == 0
    assert report.actual_cost == 0
    assert report.net_savings == 0


def test_savings_report_with_date_filter(calculator, sample_spot_session):
    """Test report filtering by date."""
    calculator.record_session(sample_spot_session)
    
    # Report for future dates (should be empty)
    future_report = calculator.generate_savings_report(
        start_date=datetime.now() + timedelta(days=1)
    )
    
    assert future_report.total_compute_hours == 0
    
    # Report including the session
    past_report = calculator.generate_savings_report(
        start_date=datetime.now() - timedelta(days=1)
    )
    
    assert past_report.total_compute_hours > 0


def test_compare_strategies(calculator):
    """Test spot vs on-demand comparison."""
    comparison = calculator.compare_strategies(
        spot_price=3.5,
        on_demand_price=12.0,
        training_hours=48,
        interruption_probability=0.2,
        checkpoint_interval_minutes=15
    )
    
    assert comparison["on_demand_cost"] > 0
    assert comparison["spot_cost"] > 0
    assert comparison["savings"] > 0
    assert comparison["savings_percent"] > 0
    assert 0 <= comparison["spot_efficiency"] <= 100
    assert "recommendation" in comparison


def test_high_interruption_reduces_savings(calculator):
    """Test that high interruption rate reduces net savings."""
    low_interruption = calculator.compare_strategies(
        spot_price=3.0,
        on_demand_price=10.0,
        training_hours=24,
        interruption_probability=0.1,
        checkpoint_interval_minutes=30
    )
    
    high_interruption = calculator.compare_strategies(
        spot_price=3.0,
        on_demand_price=10.0,
        training_hours=24,
        interruption_probability=0.8,
        checkpoint_interval_minutes=30
    )
    
    # High interruption should have lower efficiency and higher overhead
    assert low_interruption["spot_efficiency"] > high_interruption["spot_efficiency"]
    assert low_interruption["total_overhead_hours"] < high_interruption["total_overhead_hours"]


def test_compute_efficiency_calculation(calculator, sample_spot_session):
    """Test compute efficiency calculation."""
    calculator.record_session(sample_spot_session)
    
    report = calculator.generate_savings_report()
    
    # Efficiency should be less than 100% due to overhead
    assert 0 < report.compute_efficiency_percent < 100
    
    # Overhead should be accounted for
    assert report.total_overhead_hours > 0
    assert report.overhead_cost > 0
