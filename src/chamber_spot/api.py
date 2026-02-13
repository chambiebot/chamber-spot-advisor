"""FastAPI application for Chamber Spot Advisor."""

from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .checkpoint_advisor import CheckpointAdvisor
from .migration_planner import MigrationPlanner
from .price_tracker import CloudProvider, GPUType, PriceTracker
from .savings_calculator import SavingsCalculator, TrainingSession


# Pydantic models for API
class PriceQuery(BaseModel):
    """Query parameters for price tracking."""
    providers: Optional[List[str]] = None
    regions: Optional[List[str]] = None
    gpu_types: Optional[List[str]] = None


class CheckpointRequest(BaseModel):
    """Request for checkpoint recommendation."""
    provider: str
    region: str
    gpu_type: str
    model_size_gb: Optional[float] = None
    training_duration_hours: Optional[float] = None


class MigrationRequest(BaseModel):
    """Request for migration plan."""
    current_provider: str
    current_region: str
    current_gpu: str
    current_price: float
    interruption_warning_seconds: Optional[int] = None
    allow_provider_switch: bool = True
    max_price_increase_percent: float = 50.0


class SessionRecord(BaseModel):
    """Training session record."""
    session_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    provider: str
    region: str
    gpu_type: str
    instance_type: str
    price_per_hour: float
    interruptions: int = 0
    checkpoint_count: int = 0
    checkpoint_overhead_seconds: int = 0
    migration_overhead_seconds: int = 0


class SavingsQuery(BaseModel):
    """Query for savings report."""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None


# Initialize FastAPI app
app = FastAPI(
    title="Chamber Spot Advisor",
    description="Intelligent spot instance advisor for GPU training jobs",
    version="0.1.0"
)

# Initialize components
price_tracker = PriceTracker()
checkpoint_advisor = CheckpointAdvisor()
migration_planner = MigrationPlanner(price_tracker)
savings_calculator = SavingsCalculator()


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "Chamber Spot Advisor",
        "version": "0.1.0",
        "status": "healthy"
    }


@app.get("/prices/current")
async def get_current_prices(
    providers: Optional[str] = Query(None, description="Comma-separated providers (aws,gcp,azure)"),
    regions: Optional[str] = Query(None, description="Comma-separated regions"),
    gpu_types: Optional[str] = Query(None, description="Comma-separated GPU types (a100,h100,h200)")
):
    """
    Fetch current spot prices across cloud providers.
    
    Example: /prices/current?providers=aws,gcp&gpu_types=h100
    """
    try:
        provider_list = [CloudProvider(p.strip()) for p in providers.split(",")] if providers else None
        region_list = [r.strip() for r in regions.split(",")] if regions else None
        gpu_list = [GPUType(g.strip()) for g in gpu_types.split(",")] if gpu_types else None
        
        prices = await price_tracker.fetch_current_prices(
            providers=provider_list,
            regions=region_list,
            gpu_types=gpu_list
        )
        
        return {
            "count": len(prices),
            "prices": [
                {
                    "provider": p.provider.value,
                    "region": p.region,
                    "gpu_type": p.gpu_type.value,
                    "spot_price": p.spot_price,
                    "on_demand_price": p.on_demand_price,
                    "availability": p.availability,
                    "timestamp": p.timestamp.isoformat()
                }
                for p in prices
            ]
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/prices/trend")
async def get_price_trend(
    provider: str = Query(..., description="Cloud provider (aws/gcp/azure)"),
    region: str = Query(..., description="Region"),
    gpu_type: str = Query(..., description="GPU type (a100/h100/h200)"),
    lookback_hours: int = Query(24, description="Hours to analyze")
):
    """
    Analyze price trends and predict interruption probability.
    
    Example: /prices/trend?provider=aws&region=us-east-1&gpu_type=h100
    """
    try:
        provider_enum = CloudProvider(provider)
        gpu_enum = GPUType(gpu_type)
        
        trend = price_tracker.analyze_price_trend(
            provider_enum, region, gpu_enum, lookback_hours
        )
        
        if not trend:
            raise HTTPException(
                status_code=404,
                detail=f"No price data available for {provider}/{region}/{gpu_type}"
            )
        
        return {
            "provider": trend.provider.value,
            "region": trend.region,
            "gpu_type": trend.gpu_type.value,
            "current_price": trend.current_price,
            "avg_price_24h": trend.avg_price_24h,
            "min_price_24h": trend.min_price_24h,
            "max_price_24h": trend.max_price_24h,
            "price_volatility": trend.price_volatility,
            "trend_direction": trend.trend_direction,
            "interruption_probability": trend.interruption_probability
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/prices/cheapest")
async def get_cheapest_option(
    gpu_type: str = Query(..., description="GPU type (a100/h100/h200)"),
    min_availability: float = Query(0.8, description="Minimum availability (0.0-1.0)")
):
    """
    Find the cheapest available spot instance.
    
    Example: /prices/cheapest?gpu_type=h100&min_availability=0.9
    """
    try:
        gpu_enum = GPUType(gpu_type)
        cheapest = price_tracker.get_cheapest_option(gpu_enum, min_availability)
        
        if not cheapest:
            raise HTTPException(
                status_code=404,
                detail=f"No available instances found for {gpu_type}"
            )
        
        return {
            "provider": cheapest.provider.value,
            "region": cheapest.region,
            "gpu_type": cheapest.gpu_type.value,
            "spot_price": cheapest.spot_price,
            "on_demand_price": cheapest.on_demand_price,
            "availability": cheapest.availability,
            "savings_percent": round(
                (cheapest.on_demand_price - cheapest.spot_price) / cheapest.on_demand_price * 100, 1
            )
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/checkpoint/recommend")
async def recommend_checkpoint_strategy(request: CheckpointRequest):
    """
    Get checkpoint frequency recommendation based on interruption risk.
    
    Provide current instance details to get optimal checkpointing strategy.
    """
    try:
        provider_enum = CloudProvider(request.provider)
        gpu_enum = GPUType(request.gpu_type)
        
        # Get price trend
        trend = price_tracker.analyze_price_trend(provider_enum, request.region, gpu_enum)
        
        if not trend:
            raise HTTPException(
                status_code=404,
                detail=f"No price data for {request.provider}/{request.region}/{request.gpu_type}"
            )
        
        # Get recommendation
        recommendation = checkpoint_advisor.recommend_strategy(
            trend,
            request.model_size_gb,
            request.training_duration_hours
        )
        
        return {
            "strategy": recommendation.strategy.value,
            "interval_minutes": recommendation.interval_minutes,
            "interruption_probability": recommendation.interruption_probability,
            "risk_level": recommendation.risk_level,
            "reasoning": recommendation.reasoning,
            "estimated_overhead_percent": recommendation.estimated_overhead_percent
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/migration/plan")
async def create_migration_plan(request: MigrationRequest):
    """
    Create migration plan when spot instance is being reclaimed.
    
    Returns optimal migration strategy with primary and fallback targets.
    """
    try:
        provider_enum = CloudProvider(request.current_provider)
        gpu_enum = GPUType(request.current_gpu)
        
        plan = await migration_planner.create_migration_plan(
            provider_enum,
            request.current_region,
            gpu_enum,
            request.current_price,
            request.interruption_warning_seconds,
            request.allow_provider_switch,
            request.max_price_increase_percent
        )
        
        return {
            "strategy": plan.strategy.value,
            "urgency": plan.urgency,
            "primary_target": {
                "provider": plan.primary_target.provider.value,
                "region": plan.primary_target.region,
                "gpu_type": plan.primary_target.gpu_type.value,
                "instance_type": plan.primary_target.instance_type,
                "price_per_hour": plan.primary_target.price_per_hour,
                "estimated_availability": plan.primary_target.estimated_availability
            },
            "fallback_targets": [
                {
                    "provider": t.provider.value,
                    "region": t.region,
                    "gpu_type": t.gpu_type.value,
                    "instance_type": t.instance_type,
                    "price_per_hour": t.price_per_hour
                }
                for t in plan.fallback_targets
            ],
            "checkpoint_required": plan.checkpoint_required,
            "estimated_downtime_seconds": plan.estimated_downtime_seconds,
            "estimated_cost_increase": plan.estimated_cost_increase,
            "reasoning": plan.reasoning
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/savings/record-session")
async def record_training_session(session: SessionRecord):
    """Record a training session for savings tracking."""
    try:
        training_session = TrainingSession(
            session_id=session.session_id,
            start_time=session.start_time,
            end_time=session.end_time,
            provider=CloudProvider(session.provider),
            region=session.region,
            gpu_type=GPUType(session.gpu_type),
            instance_type=session.instance_type,
            price_per_hour=session.price_per_hour,
            interruptions=session.interruptions,
            checkpoint_count=session.checkpoint_count,
            checkpoint_overhead_seconds=session.checkpoint_overhead_seconds,
            migration_overhead_seconds=session.migration_overhead_seconds
        )
        
        savings_calculator.record_session(training_session)
        
        return {"status": "recorded", "session_id": session.session_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/savings/report")
async def get_savings_report(query: SavingsQuery):
    """
    Generate comprehensive savings report.
    
    Analyzes all recorded training sessions and calculates net savings.
    """
    report = savings_calculator.generate_savings_report(
        query.start_date,
        query.end_date
    )
    
    return {
        "total_compute_hours": report.total_compute_hours,
        "spot_hours": report.spot_hours,
        "on_demand_hours": report.on_demand_hours,
        "actual_cost": report.actual_cost,
        "on_demand_equivalent_cost": report.on_demand_equivalent_cost,
        "gross_savings": report.gross_savings,
        "interruption_count": report.interruption_count,
        "checkpoint_overhead_hours": report.checkpoint_overhead_hours,
        "migration_overhead_hours": report.migration_overhead_hours,
        "total_overhead_hours": report.total_overhead_hours,
        "overhead_cost": report.overhead_cost,
        "net_savings": report.net_savings,
        "net_savings_percent": report.net_savings_percent,
        "compute_efficiency_percent": report.compute_efficiency_percent,
        "cost_per_compute_hour": report.cost_per_compute_hour
    }


@app.get("/savings/compare")
async def compare_strategies(
    spot_price: float = Query(..., description="Spot price per hour"),
    on_demand_price: float = Query(..., description="On-demand price per hour"),
    training_hours: float = Query(..., description="Expected training duration"),
    interruption_probability: float = Query(..., description="Interruption probability (0.0-1.0)"),
    checkpoint_interval_minutes: int = Query(15, description="Checkpoint interval in minutes")
):
    """
    Compare spot vs on-demand for a hypothetical training job.
    
    Example: /savings/compare?spot_price=3.5&on_demand_price=12.0&training_hours=48&interruption_probability=0.2
    """
    comparison = savings_calculator.compare_strategies(
        spot_price,
        on_demand_price,
        training_hours,
        interruption_probability,
        checkpoint_interval_minutes
    )
    
    return comparison


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
