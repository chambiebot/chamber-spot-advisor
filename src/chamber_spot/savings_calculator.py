"""Calculate actual savings from spot usage vs on-demand."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

from .price_tracker import CloudProvider, GPUType


@dataclass
class TrainingSession:
    """Record of a training session."""
    session_id: str
    start_time: datetime
    end_time: Optional[datetime]
    provider: CloudProvider
    region: str
    gpu_type: GPUType
    instance_type: str  # "spot" or "on-demand"
    price_per_hour: float
    interruptions: int
    checkpoint_count: int
    checkpoint_overhead_seconds: int
    migration_overhead_seconds: int


@dataclass
class SavingsReport:
    """Comprehensive savings analysis."""
    total_compute_hours: float
    spot_hours: float
    on_demand_hours: float
    
    # Costs
    actual_cost: float
    on_demand_equivalent_cost: float
    gross_savings: float
    
    # Overhead
    interruption_count: int
    checkpoint_overhead_hours: float
    migration_overhead_hours: float
    total_overhead_hours: float
    overhead_cost: float
    
    # Net savings
    net_savings: float
    net_savings_percent: float
    
    # Efficiency
    compute_efficiency_percent: float  # Actual compute / total time
    cost_per_compute_hour: float


class SavingsCalculator:
    """Calculate and track spot instance savings."""
    
    def __init__(self):
        self.sessions: List[TrainingSession] = []
    
    def record_session(self, session: TrainingSession):
        """Record a training session."""
        self.sessions.append(session)
    
    def calculate_session_cost(self, session: TrainingSession) -> dict:
        """Calculate cost for a single session."""
        if session.end_time is None:
            duration_hours = 0
        else:
            duration = session.end_time - session.start_time
            duration_hours = duration.total_seconds() / 3600
        
        compute_cost = session.price_per_hour * duration_hours
        
        # Calculate overhead
        total_overhead_seconds = (
            session.checkpoint_overhead_seconds +
            session.migration_overhead_seconds
        )
        overhead_hours = total_overhead_seconds / 3600
        
        return {
            "duration_hours": round(duration_hours, 2),
            "compute_cost": round(compute_cost, 2),
            "overhead_hours": round(overhead_hours, 2),
            "interruptions": session.interruptions
        }
    
    def generate_savings_report(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> SavingsReport:
        """
        Generate comprehensive savings report.
        
        Args:
            start_date: Report start date (default: all sessions)
            end_date: Report end date (default: now)
        
        Returns:
            SavingsReport with detailed analysis
        """
        # Filter sessions by date range
        filtered_sessions = self.sessions
        if start_date:
            filtered_sessions = [s for s in filtered_sessions if s.start_time >= start_date]
        if end_date:
            filtered_sessions = [s for s in filtered_sessions if s.start_time <= end_date]
        
        if not filtered_sessions:
            return self._empty_report()
        
        # Calculate totals
        total_compute_hours = 0
        spot_hours = 0
        on_demand_hours = 0
        actual_cost = 0
        on_demand_equivalent_cost = 0
        total_interruptions = 0
        total_checkpoint_overhead = 0
        total_migration_overhead = 0
        
        for session in filtered_sessions:
            if session.end_time is None:
                continue
            
            duration = session.end_time - session.start_time
            hours = duration.total_seconds() / 3600
            
            total_compute_hours += hours
            
            if session.instance_type == "spot":
                spot_hours += hours
            else:
                on_demand_hours += hours
            
            # Actual cost
            actual_cost += session.price_per_hour * hours
            
            # What it would have cost on-demand
            # Use a reference on-demand price (simplified)
            on_demand_price = self._get_reference_on_demand_price(
                session.provider, session.gpu_type
            )
            on_demand_equivalent_cost += on_demand_price * hours
            
            # Overhead
            total_interruptions += session.interruptions
            total_checkpoint_overhead += session.checkpoint_overhead_seconds
            total_migration_overhead += session.migration_overhead_seconds
        
        # Calculate savings
        gross_savings = on_demand_equivalent_cost - actual_cost
        
        # Calculate overhead costs
        checkpoint_overhead_hours = total_checkpoint_overhead / 3600
        migration_overhead_hours = total_migration_overhead / 3600
        total_overhead_hours = checkpoint_overhead_hours + migration_overhead_hours
        
        # Overhead cost = time spent not training
        avg_price = actual_cost / total_compute_hours if total_compute_hours > 0 else 0
        overhead_cost = avg_price * total_overhead_hours
        
        # Net savings after accounting for overhead
        net_savings = gross_savings - overhead_cost
        net_savings_percent = (
            (net_savings / on_demand_equivalent_cost * 100)
            if on_demand_equivalent_cost > 0 else 0
        )
        
        # Efficiency
        productive_hours = total_compute_hours - total_overhead_hours
        compute_efficiency = (
            (productive_hours / total_compute_hours * 100)
            if total_compute_hours > 0 else 0
        )
        
        cost_per_compute_hour = (
            actual_cost / productive_hours
            if productive_hours > 0 else 0
        )
        
        return SavingsReport(
            total_compute_hours=round(total_compute_hours, 2),
            spot_hours=round(spot_hours, 2),
            on_demand_hours=round(on_demand_hours, 2),
            actual_cost=round(actual_cost, 2),
            on_demand_equivalent_cost=round(on_demand_equivalent_cost, 2),
            gross_savings=round(gross_savings, 2),
            interruption_count=total_interruptions,
            checkpoint_overhead_hours=round(checkpoint_overhead_hours, 2),
            migration_overhead_hours=round(migration_overhead_hours, 2),
            total_overhead_hours=round(total_overhead_hours, 2),
            overhead_cost=round(overhead_cost, 2),
            net_savings=round(net_savings, 2),
            net_savings_percent=round(net_savings_percent, 1),
            compute_efficiency_percent=round(compute_efficiency, 1),
            cost_per_compute_hour=round(cost_per_compute_hour, 2)
        )
    
    def _get_reference_on_demand_price(
        self,
        provider: CloudProvider,
        gpu_type: GPUType
    ) -> float:
        """Get reference on-demand price for cost comparison."""
        # Simplified reference prices
        reference_prices = {
            (CloudProvider.AWS, GPUType.A100): 4.1,
            (CloudProvider.AWS, GPUType.H100): 12.0,
            (CloudProvider.AWS, GPUType.H200): 15.0,
            (CloudProvider.GCP, GPUType.A100): 3.9,
            (CloudProvider.GCP, GPUType.H100): 11.5,
            (CloudProvider.GCP, GPUType.H200): 14.5,
            (CloudProvider.AZURE, GPUType.A100): 4.2,
            (CloudProvider.AZURE, GPUType.H100): 12.2,
            (CloudProvider.AZURE, GPUType.H200): 15.2,
        }
        return reference_prices.get((provider, gpu_type), 10.0)
    
    def _empty_report(self) -> SavingsReport:
        """Return empty report when no sessions."""
        return SavingsReport(
            total_compute_hours=0,
            spot_hours=0,
            on_demand_hours=0,
            actual_cost=0,
            on_demand_equivalent_cost=0,
            gross_savings=0,
            interruption_count=0,
            checkpoint_overhead_hours=0,
            migration_overhead_hours=0,
            total_overhead_hours=0,
            overhead_cost=0,
            net_savings=0,
            net_savings_percent=0,
            compute_efficiency_percent=0,
            cost_per_compute_hour=0
        )
    
    def compare_strategies(
        self,
        spot_price: float,
        on_demand_price: float,
        training_hours: float,
        interruption_probability: float,
        checkpoint_interval_minutes: int,
        checkpoint_duration_seconds: int = 60
    ) -> dict:
        """
        Compare cost and efficiency of spot vs on-demand for a hypothetical job.
        
        Returns:
            Comparison dictionary with recommendations
        """
        # On-demand scenario (simple)
        on_demand_cost = on_demand_price * training_hours
        on_demand_efficiency = 100.0  # No overhead
        
        # Spot scenario (with overhead)
        expected_interruptions = interruption_probability * training_hours
        
        # Checkpoint overhead
        checkpoints_per_hour = 60 / checkpoint_interval_minutes
        total_checkpoints = checkpoints_per_hour * training_hours
        checkpoint_overhead_hours = (total_checkpoints * checkpoint_duration_seconds) / 3600
        
        # Migration overhead (5 min per interruption)
        migration_overhead_hours = (expected_interruptions * 300) / 3600
        
        # Progress loss (average half of checkpoint interval per interruption)
        progress_loss_hours = (expected_interruptions * checkpoint_interval_minutes / 2) / 60
        
        total_overhead_hours = checkpoint_overhead_hours + migration_overhead_hours + progress_loss_hours
        
        # Effective training time
        effective_hours = training_hours + total_overhead_hours
        spot_cost = spot_price * effective_hours
        
        spot_efficiency = (training_hours / effective_hours * 100) if effective_hours > 0 else 0
        
        # Comparison
        savings = on_demand_cost - spot_cost
        savings_percent = (savings / on_demand_cost * 100) if on_demand_cost > 0 else 0
        
        # Recommendation
        if savings_percent > 40 and spot_efficiency > 85:
            recommendation = "Strongly recommend spot: High savings with acceptable overhead"
        elif savings_percent > 20 and spot_efficiency > 75:
            recommendation = "Recommend spot: Good savings with moderate overhead"
        elif savings_percent > 10:
            recommendation = "Consider spot: Modest savings, evaluate based on urgency"
        else:
            recommendation = "Consider on-demand: Low savings may not justify interruption risk"
        
        return {
            "on_demand_cost": round(on_demand_cost, 2),
            "spot_cost": round(spot_cost, 2),
            "savings": round(savings, 2),
            "savings_percent": round(savings_percent, 1),
            "spot_efficiency": round(spot_efficiency, 1),
            "expected_interruptions": round(expected_interruptions, 2),
            "total_overhead_hours": round(total_overhead_hours, 2),
            "recommendation": recommendation
        }
