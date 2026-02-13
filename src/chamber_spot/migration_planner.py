"""Plan migration when spot instance is about to be reclaimed."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List, Optional

from .price_tracker import CloudProvider, GPUType, PricePoint, PriceTracker


class MigrationStrategy(Enum):
    """Migration strategies."""
    SPOT_TO_SPOT = "spot_to_spot"  # Migrate to another spot instance
    SPOT_TO_ON_DEMAND = "spot_to_on_demand"  # Failover to on-demand
    WAIT_AND_RETRY = "wait_and_retry"  # Wait for spot capacity


@dataclass
class MigrationTarget:
    """Target instance for migration."""
    provider: CloudProvider
    region: str
    gpu_type: GPUType
    instance_type: str  # "spot" or "on-demand"
    price_per_hour: float
    estimated_availability: float
    migration_time_seconds: int


@dataclass
class MigrationPlan:
    """Complete migration plan."""
    strategy: MigrationStrategy
    primary_target: MigrationTarget
    fallback_targets: List[MigrationTarget]
    checkpoint_required: bool
    estimated_downtime_seconds: int
    estimated_cost_increase: float  # $ per hour difference
    reasoning: str
    urgency: str  # "immediate", "high", "medium", "low"


class MigrationPlanner:
    """Plan and execute spot instance migrations."""
    
    def __init__(self, price_tracker: PriceTracker):
        self.price_tracker = price_tracker
        self.migration_overhead_seconds = 120  # Time to migrate between instances
    
    async def create_migration_plan(
        self,
        current_provider: CloudProvider,
        current_region: str,
        current_gpu: GPUType,
        current_price: float,
        interruption_warning_seconds: Optional[int] = None,
        allow_provider_switch: bool = True,
        max_price_increase_percent: float = 50.0
    ) -> MigrationPlan:
        """
        Create migration plan when spot instance is being reclaimed.
        
        Args:
            current_provider: Current cloud provider
            current_region: Current region
            current_gpu: Current GPU type
            current_price: Current spot price
            interruption_warning_seconds: Time until interruption (if known)
            allow_provider_switch: Whether to consider other providers
            max_price_increase_percent: Max acceptable price increase
        
        Returns:
            MigrationPlan with recommended strategy
        """
        # Fetch current prices
        await self.price_tracker.fetch_current_prices(
            providers=list(CloudProvider) if allow_provider_switch else [current_provider],
            regions=[current_region],
            gpu_types=[current_gpu]
        )
        
        # Find alternative spot instances
        spot_alternatives = self._find_spot_alternatives(
            current_gpu,
            current_region,
            current_provider if not allow_provider_switch else None
        )
        
        # Filter by price constraint
        max_price = current_price * (1 + max_price_increase_percent / 100)
        affordable_spots = [s for s in spot_alternatives if s.spot_price <= max_price]
        
        # Sort by price and availability
        affordable_spots.sort(key=lambda p: (p.spot_price, -int(p.availability)))
        
        # Determine urgency
        if interruption_warning_seconds is not None:
            if interruption_warning_seconds <= 120:
                urgency = "immediate"
            elif interruption_warning_seconds <= 300:
                urgency = "high"
            elif interruption_warning_seconds <= 600:
                urgency = "medium"
            else:
                urgency = "low"
        else:
            # No warning, assume we have time
            urgency = "medium"
        
        # Choose strategy
        if affordable_spots and urgency != "immediate":
            # Try spot-to-spot migration
            strategy = MigrationStrategy.SPOT_TO_SPOT
            primary = self._price_point_to_target(affordable_spots[0], "spot")
            fallbacks = [self._price_point_to_target(p, "spot") for p in affordable_spots[1:3]]
            
            # Add on-demand as final fallback
            on_demand_target = self._create_on_demand_target(
                current_provider, current_region, current_gpu
            )
            if on_demand_target:
                fallbacks.append(on_demand_target)
            
            checkpoint_required = True
            downtime = self.migration_overhead_seconds
            cost_increase = primary.price_per_hour - current_price
            
            reasoning = (
                f"Found affordable spot alternative in {primary.region} "
                f"at ${primary.price_per_hour:.2f}/hr (vs current ${current_price:.2f}/hr). "
                f"Will checkpoint and migrate. {len(fallbacks)} fallback options available."
            )
            
        elif urgency == "immediate":
            # Emergency: go straight to on-demand
            strategy = MigrationStrategy.SPOT_TO_ON_DEMAND
            primary = self._create_on_demand_target(current_provider, current_region, current_gpu)
            fallbacks = []
            
            checkpoint_required = True
            downtime = 60  # Faster failover
            cost_increase = primary.price_per_hour - current_price
            
            reasoning = (
                f"Immediate interruption warning. Failing over to on-demand "
                f"at ${primary.price_per_hour:.2f}/hr to avoid job loss. "
                f"No time for spot-to-spot migration."
            )
            
        else:
            # No good alternatives: use on-demand
            strategy = MigrationStrategy.SPOT_TO_ON_DEMAND
            primary = self._create_on_demand_target(current_provider, current_region, current_gpu)
            
            # Include expensive spot options as fallbacks
            fallbacks = [self._price_point_to_target(p, "spot") for p in spot_alternatives[:2]]
            
            checkpoint_required = True
            downtime = self.migration_overhead_seconds
            cost_increase = primary.price_per_hour - current_price
            
            reasoning = (
                f"No affordable spot capacity available. "
                f"Migrating to on-demand at ${primary.price_per_hour:.2f}/hr "
                f"(${cost_increase:.2f}/hr increase). "
                f"Will monitor for spot capacity to migrate back."
            )
        
        return MigrationPlan(
            strategy=strategy,
            primary_target=primary,
            fallback_targets=fallbacks,
            checkpoint_required=checkpoint_required,
            estimated_downtime_seconds=downtime,
            estimated_cost_increase=round(cost_increase, 2),
            reasoning=reasoning,
            urgency=urgency
        )
    
    def _find_spot_alternatives(
        self,
        gpu_type: GPUType,
        preferred_region: str,
        provider_filter: Optional[CloudProvider] = None
    ) -> List[PricePoint]:
        """Find alternative spot instances."""
        alternatives = []
        
        for key, history in self.price_tracker.price_history.items():
            if not history:
                continue
            
            latest = history[-1]
            
            # Filter by GPU type
            if latest.gpu_type != gpu_type:
                continue
            
            # Filter by provider if specified
            if provider_filter and latest.provider != provider_filter:
                continue
            
            # Only consider available instances
            if not latest.availability:
                continue
            
            alternatives.append(latest)
        
        return alternatives
    
    def _price_point_to_target(
        self,
        price_point: PricePoint,
        instance_type: str
    ) -> MigrationTarget:
        """Convert PricePoint to MigrationTarget."""
        return MigrationTarget(
            provider=price_point.provider,
            region=price_point.region,
            gpu_type=price_point.gpu_type,
            instance_type=instance_type,
            price_per_hour=price_point.spot_price if instance_type == "spot" else price_point.on_demand_price,
            estimated_availability=0.9 if price_point.availability else 0.0,
            migration_time_seconds=self.migration_overhead_seconds
        )
    
    def _create_on_demand_target(
        self,
        provider: CloudProvider,
        region: str,
        gpu_type: GPUType
    ) -> MigrationTarget:
        """Create on-demand target from price history."""
        key = self.price_tracker._get_key(provider, region, gpu_type)
        history = self.price_tracker.price_history.get(key, [])
        
        if history:
            latest = history[-1]
            on_demand_price = latest.on_demand_price
        else:
            # Fallback to base price
            base = self.price_tracker._mock_base_prices.get(
                (provider, gpu_type),
                {"on_demand": 10.0}
            )
            on_demand_price = base["on_demand"]
        
        return MigrationTarget(
            provider=provider,
            region=region,
            gpu_type=gpu_type,
            instance_type="on-demand",
            price_per_hour=on_demand_price,
            estimated_availability=1.0,  # On-demand is always available
            migration_time_seconds=60  # Faster provisioning
        )
    
    def estimate_migration_cost(
        self,
        migration_plan: MigrationPlan,
        remaining_training_hours: float
    ) -> dict:
        """
        Estimate total cost of migration vs staying on current instance.
        
        Args:
            migration_plan: The migration plan
            remaining_training_hours: Hours of training left
        
        Returns:
            Cost comparison dictionary
        """
        # Cost if we migrate
        migration_cost = (
            migration_plan.primary_target.price_per_hour * remaining_training_hours
        )
        
        # Downtime cost (lost compute time)
        downtime_hours = migration_plan.estimated_downtime_seconds / 3600
        downtime_cost = migration_plan.primary_target.price_per_hour * downtime_hours
        
        total_migration_cost = migration_cost + downtime_cost
        
        # Compare to not migrating (but risk interruption with progress loss)
        # This is a simplified model
        
        return {
            "migration_compute_cost": round(migration_cost, 2),
            "downtime_cost": round(downtime_cost, 2),
            "total_cost": round(total_migration_cost, 2),
            "cost_per_hour": round(migration_plan.primary_target.price_per_hour, 2),
            "downtime_hours": round(downtime_hours, 3)
        }
