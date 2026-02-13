"""Track spot prices across cloud providers and predict interruption probability."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional
import statistics


class CloudProvider(Enum):
    """Supported cloud providers."""
    AWS = "aws"
    GCP = "gcp"
    AZURE = "azure"


class GPUType(Enum):
    """Supported GPU types."""
    A100 = "a100"
    H100 = "h100"
    H200 = "h200"


@dataclass
class PricePoint:
    """Single price observation."""
    timestamp: datetime
    provider: CloudProvider
    region: str
    gpu_type: GPUType
    spot_price: float
    on_demand_price: float
    availability: bool  # Whether capacity is available


@dataclass
class PriceTrend:
    """Price trend analysis."""
    gpu_type: GPUType
    provider: CloudProvider
    region: str
    current_price: float
    avg_price_24h: float
    min_price_24h: float
    max_price_24h: float
    price_volatility: float  # Standard deviation
    trend_direction: str  # "rising", "falling", "stable"
    interruption_probability: float  # 0.0 to 1.0


class PriceTracker:
    """Track and analyze spot instance prices across providers."""
    
    def __init__(self):
        self.price_history: Dict[str, List[PricePoint]] = {}
        self._mock_base_prices = {
            # Base prices per hour for reference
            (CloudProvider.AWS, GPUType.A100): {"spot": 1.2, "on_demand": 4.1},
            (CloudProvider.AWS, GPUType.H100): {"spot": 3.5, "on_demand": 12.0},
            (CloudProvider.AWS, GPUType.H200): {"spot": 4.2, "on_demand": 15.0},
            (CloudProvider.GCP, GPUType.A100): {"spot": 1.1, "on_demand": 3.9},
            (CloudProvider.GCP, GPUType.H100): {"spot": 3.2, "on_demand": 11.5},
            (CloudProvider.GCP, GPUType.H200): {"spot": 4.0, "on_demand": 14.5},
            (CloudProvider.AZURE, GPUType.A100): {"spot": 1.3, "on_demand": 4.2},
            (CloudProvider.AZURE, GPUType.H100): {"spot": 3.6, "on_demand": 12.2},
            (CloudProvider.AZURE, GPUType.H200): {"spot": 4.3, "on_demand": 15.2},
        }
    
    def _get_key(self, provider: CloudProvider, region: str, gpu_type: GPUType) -> str:
        """Generate cache key for price history."""
        return f"{provider.value}:{region}:{gpu_type.value}"
    
    async def fetch_current_prices(
        self,
        providers: Optional[List[CloudProvider]] = None,
        regions: Optional[List[str]] = None,
        gpu_types: Optional[List[GPUType]] = None
    ) -> List[PricePoint]:
        """
        Fetch current spot prices from cloud providers.
        
        In production, this would call actual cloud provider APIs:
        - AWS: EC2 describe_spot_price_history
        - GCP: Compute Engine instances.getEffectivePrice
        - Azure: Spot VMs pricing API
        """
        if providers is None:
            providers = list(CloudProvider)
        if regions is None:
            regions = ["us-east-1", "us-west-2", "eu-west-1"]
        if gpu_types is None:
            gpu_types = list(GPUType)
        
        prices = []
        now = datetime.now()
        
        # Simulate API calls
        for provider in providers:
            for region in regions:
                for gpu_type in gpu_types:
                    # Simulate API latency
                    await asyncio.sleep(0.01)
                    
                    # Mock pricing with some variability
                    base = self._mock_base_prices.get((provider, gpu_type), {"spot": 1.0, "on_demand": 3.0})
                    # Add ±20% variability to simulate market fluctuations
                    import random
                    variability = random.uniform(0.85, 1.15)
                    
                    price_point = PricePoint(
                        timestamp=now,
                        provider=provider,
                        region=region,
                        gpu_type=gpu_type,
                        spot_price=round(base["spot"] * variability, 2),
                        on_demand_price=base["on_demand"],
                        availability=random.random() > 0.1  # 90% availability
                    )
                    prices.append(price_point)
                    
                    # Store in history
                    key = self._get_key(provider, region, gpu_type)
                    if key not in self.price_history:
                        self.price_history[key] = []
                    self.price_history[key].append(price_point)
        
        return prices
    
    def analyze_price_trend(
        self,
        provider: CloudProvider,
        region: str,
        gpu_type: GPUType,
        lookback_hours: int = 24
    ) -> Optional[PriceTrend]:
        """Analyze price trends and predict interruption probability."""
        key = self._get_key(provider, region, gpu_type)
        history = self.price_history.get(key, [])
        
        if not history:
            return None
        
        # Filter to lookback window
        cutoff = datetime.now() - timedelta(hours=lookback_hours)
        recent = [p for p in history if p.timestamp >= cutoff]
        
        if not recent:
            recent = history[-10:]  # Fall back to last 10 points
        
        if not recent:
            return None
        
        # Calculate statistics
        prices = [p.spot_price for p in recent]
        current = recent[-1].spot_price
        avg_price = statistics.mean(prices)
        min_price = min(prices)
        max_price = max(prices)
        volatility = statistics.stdev(prices) if len(prices) > 1 else 0.0
        
        # Determine trend
        if len(prices) >= 3:
            recent_trend = prices[-3:]
            if all(recent_trend[i] <= recent_trend[i+1] for i in range(len(recent_trend)-1)):
                trend = "rising"
            elif all(recent_trend[i] >= recent_trend[i+1] for i in range(len(recent_trend)-1)):
                trend = "falling"
            else:
                trend = "stable"
        else:
            trend = "stable"
        
        # Predict interruption probability
        # Higher prices and lower volatility = lower interruption risk
        # Lower prices and higher volatility = higher interruption risk
        base_risk = 0.15  # 15% base interruption rate for spot
        
        # Price factor: higher relative price = more expensive = less demand = lower risk
        price_ratio = current / recent[-1].on_demand_price
        price_factor = max(0.5, min(1.5, 1.0 - (price_ratio - 0.3) / 0.4))
        
        # Volatility factor: higher volatility = higher risk
        volatility_factor = 1.0 + (volatility / current) * 2.0 if current > 0 else 1.0
        
        # Availability factor
        availability_rate = sum(1 for p in recent if p.availability) / len(recent)
        availability_factor = 2.0 - availability_rate  # Low availability = high risk
        
        interruption_prob = min(0.95, base_risk * price_factor * volatility_factor * availability_factor)
        
        return PriceTrend(
            gpu_type=gpu_type,
            provider=provider,
            region=region,
            current_price=current,
            avg_price_24h=round(avg_price, 2),
            min_price_24h=min_price,
            max_price_24h=max_price,
            price_volatility=round(volatility, 2),
            trend_direction=trend,
            interruption_probability=round(interruption_prob, 3)
        )
    
    def get_cheapest_option(
        self,
        gpu_type: GPUType,
        min_availability: float = 0.8
    ) -> Optional[PricePoint]:
        """Find the cheapest available spot instance across all providers."""
        candidates = []
        
        for key, history in self.price_history.items():
            if not history:
                continue
            
            latest = history[-1]
            if latest.gpu_type != gpu_type:
                continue
            
            if not latest.availability:
                continue
            
            # Check historical availability
            recent = history[-10:] if len(history) >= 10 else history
            availability_rate = sum(1 for p in recent if p.availability) / len(recent)
            
            if availability_rate >= min_availability:
                candidates.append(latest)
        
        if not candidates:
            return None
        
        return min(candidates, key=lambda p: p.spot_price)
    
    def get_savings_potential(
        self,
        provider: CloudProvider,
        region: str,
        gpu_type: GPUType
    ) -> Dict[str, float]:
        """Calculate potential savings from using spot vs on-demand."""
        key = self._get_key(provider, region, gpu_type)
        history = self.price_history.get(key, [])
        
        if not history:
            return {"spot_price": 0, "on_demand_price": 0, "savings_percent": 0}
        
        latest = history[-1]
        savings = (latest.on_demand_price - latest.spot_price) / latest.on_demand_price * 100
        
        return {
            "spot_price": latest.spot_price,
            "on_demand_price": latest.on_demand_price,
            "savings_percent": round(savings, 1)
        }
