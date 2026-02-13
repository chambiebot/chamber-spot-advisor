"""Recommend checkpoint frequency based on interruption risk."""

from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from typing import Optional

from .price_tracker import PriceTrend


class CheckpointStrategy(Enum):
    """Checkpoint strategies based on risk level."""
    AGGRESSIVE = "aggressive"  # Every 5 minutes
    MODERATE = "moderate"      # Every 15 minutes
    CONSERVATIVE = "conservative"  # Every 30 minutes
    MINIMAL = "minimal"        # Every hour


@dataclass
class CheckpointRecommendation:
    """Checkpoint frequency recommendation."""
    strategy: CheckpointStrategy
    interval_minutes: int
    interruption_probability: float
    risk_level: str  # "high", "medium", "low"
    reasoning: str
    estimated_overhead_percent: float  # % of training time spent checkpointing


class CheckpointAdvisor:
    """Recommend optimal checkpoint frequency for spot instances."""
    
    def __init__(self, checkpoint_duration_seconds: int = 60):
        """
        Initialize advisor.
        
        Args:
            checkpoint_duration_seconds: Time it takes to save a checkpoint
        """
        self.checkpoint_duration = checkpoint_duration_seconds
    
    def recommend_strategy(
        self,
        price_trend: PriceTrend,
        model_size_gb: Optional[float] = None,
        training_duration_hours: Optional[float] = None
    ) -> CheckpointRecommendation:
        """
        Recommend checkpoint strategy based on interruption probability.
        
        Args:
            price_trend: Current price trend analysis
            model_size_gb: Model size in GB (affects checkpoint time)
            training_duration_hours: Expected training duration
        
        Returns:
            CheckpointRecommendation with strategy and reasoning
        """
        interruption_prob = price_trend.interruption_probability
        
        # Adjust checkpoint duration based on model size
        checkpoint_time = self.checkpoint_duration
        if model_size_gb:
            # Larger models take longer to checkpoint
            # Assume 10GB/min write speed
            checkpoint_time = max(30, int(model_size_gb * 6))
        
        # Determine strategy based on risk
        if interruption_prob >= 0.5:
            # High risk: checkpoint frequently
            strategy = CheckpointStrategy.AGGRESSIVE
            interval_minutes = 5
            risk_level = "high"
            reasoning = (
                f"High interruption probability ({interruption_prob:.1%}). "
                f"Price trend is {price_trend.trend_direction} with high volatility "
                f"({price_trend.price_volatility:.2f}). Frequent checkpoints minimize lost work."
            )
        elif interruption_prob >= 0.3:
            # Medium risk: moderate checkpointing
            strategy = CheckpointStrategy.MODERATE
            interval_minutes = 15
            risk_level = "medium"
            reasoning = (
                f"Moderate interruption probability ({interruption_prob:.1%}). "
                f"Price trend is {price_trend.trend_direction}. "
                f"Balance between safety and overhead."
            )
        elif interruption_prob >= 0.15:
            # Low-medium risk: conservative approach
            strategy = CheckpointStrategy.CONSERVATIVE
            interval_minutes = 30
            risk_level = "low"
            reasoning = (
                f"Low interruption probability ({interruption_prob:.1%}). "
                f"Price is {price_trend.trend_direction} and relatively stable. "
                f"Minimize checkpoint overhead."
            )
        else:
            # Very low risk: minimal checkpointing
            strategy = CheckpointStrategy.MINIMAL
            interval_minutes = 60
            risk_level = "low"
            reasoning = (
                f"Very low interruption probability ({interruption_prob:.1%}). "
                f"Stable pricing. Checkpoint hourly to minimize overhead."
            )
        
        # Calculate overhead
        # Overhead = (checkpoint_time / interval) * 100
        overhead_percent = (checkpoint_time / (interval_minutes * 60)) * 100
        
        # For very large models, may need to adjust strategy
        if model_size_gb and model_size_gb > 100:
            reasoning += f" Large model ({model_size_gb:.1f}GB) requires ~{checkpoint_time}s per checkpoint."
        
        return CheckpointRecommendation(
            strategy=strategy,
            interval_minutes=interval_minutes,
            interruption_probability=interruption_prob,
            risk_level=risk_level,
            reasoning=reasoning,
            estimated_overhead_percent=round(overhead_percent, 2)
        )
    
    def calculate_expected_progress_loss(
        self,
        interruption_probability: float,
        checkpoint_interval_minutes: int,
        training_duration_hours: float
    ) -> dict:
        """
        Calculate expected progress loss from interruptions.
        
        Returns:
            Dictionary with expected loss metrics
        """
        # Expected number of interruptions
        expected_interruptions = interruption_probability * training_duration_hours
        
        # Expected time lost per interruption (average)
        # On average, interruption happens halfway through checkpoint interval
        avg_time_lost_per_interruption = checkpoint_interval_minutes / 2
        
        # Total expected time lost
        total_expected_loss_minutes = expected_interruptions * avg_time_lost_per_interruption
        
        # Recovery overhead per interruption (spin up new instance, restore checkpoint)
        recovery_overhead_minutes = 5  # Assume 5 min to migrate
        total_recovery_time = expected_interruptions * recovery_overhead_minutes
        
        total_overhead = total_expected_loss_minutes + total_recovery_time
        
        return {
            "expected_interruptions": round(expected_interruptions, 2),
            "expected_progress_loss_minutes": round(total_expected_loss_minutes, 1),
            "recovery_overhead_minutes": round(total_recovery_time, 1),
            "total_overhead_minutes": round(total_overhead, 1),
            "overhead_percent": round((total_overhead / (training_duration_hours * 60)) * 100, 2)
        }
    
    def optimize_checkpoint_interval(
        self,
        interruption_probability: float,
        checkpoint_duration_seconds: int,
        training_duration_hours: float,
        target_overhead_percent: float = 5.0
    ) -> int:
        """
        Find optimal checkpoint interval that balances safety and overhead.
        
        Args:
            interruption_probability: Probability of interruption per hour
            checkpoint_duration_seconds: Time to save checkpoint
            training_duration_hours: Total training time
            target_overhead_percent: Maximum acceptable overhead
        
        Returns:
            Optimal checkpoint interval in minutes
        """
        # Try different intervals and find the sweet spot
        intervals = [5, 10, 15, 20, 30, 45, 60]
        best_interval = 30
        best_score = float('inf')
        
        for interval_min in intervals:
            # Checkpoint overhead
            checkpoint_overhead = (checkpoint_duration_seconds / (interval_min * 60)) * 100
            
            # Progress loss from interruptions
            loss_metrics = self.calculate_expected_progress_loss(
                interruption_probability,
                interval_min,
                training_duration_hours
            )
            
            total_overhead = checkpoint_overhead + loss_metrics["overhead_percent"]
            
            # Score: minimize total overhead while staying under target
            if total_overhead <= target_overhead_percent:
                score = abs(total_overhead - target_overhead_percent / 2)
            else:
                score = total_overhead * 2  # Penalize exceeding target
            
            if score < best_score:
                best_score = score
                best_interval = interval_min
        
        return best_interval
