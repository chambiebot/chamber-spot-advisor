# Chamber Spot Advisor

**Intelligent spot instance advisor for GPU training jobs on Chamber (usechamber.io, YC W26)**

Chamber manages GPU infrastructure on Kubernetes. Spot instances can save 60-70% on compute costs but come with interruption risk. Chamber Spot Advisor helps you optimize spot usage by:

- 📊 **Tracking real-time spot prices** across AWS, GCP, and Azure
- ⚠️ **Predicting interruption probability** based on price trends
- 💾 **Recommending checkpoint frequency** to minimize lost work
- 🔄 **Planning smart migrations** when instances are reclaimed
- 💰 **Calculating actual savings** accounting for overhead

## Features

### 1. Price Tracker
Monitor spot prices for A100, H100, and H200 GPUs across cloud providers.

```python
from chamber_spot.price_tracker import PriceTracker, CloudProvider, GPUType

tracker = PriceTracker()
prices = await tracker.fetch_current_prices(
    providers=[CloudProvider.AWS, CloudProvider.GCP],
    gpu_types=[GPUType.H100]
)

# Analyze trends and predict interruptions
trend = tracker.analyze_price_trend(
    CloudProvider.AWS, "us-east-1", GPUType.H100
)
print(f"Interruption probability: {trend.interruption_probability:.1%}")
```

### 2. Checkpoint Advisor
Get intelligent checkpoint frequency recommendations based on interruption risk.

```python
from chamber_spot.checkpoint_advisor import CheckpointAdvisor

advisor = CheckpointAdvisor()
recommendation = advisor.recommend_strategy(
    price_trend=trend,
    model_size_gb=50.0,
    training_duration_hours=24.0
)

print(f"Strategy: {recommendation.strategy.value}")
print(f"Checkpoint every {recommendation.interval_minutes} minutes")
print(f"Reasoning: {recommendation.reasoning}")
```

**High risk (>50%)**: Checkpoint every 5 minutes  
**Medium risk (30-50%)**: Checkpoint every 15 minutes  
**Low risk (<30%)**: Checkpoint every 30-60 minutes

### 3. Migration Planner
When spot capacity is reclaimed, get an intelligent migration plan.

```python
from chamber_spot.migration_planner import MigrationPlanner

planner = MigrationPlanner(tracker)
plan = await planner.create_migration_plan(
    current_provider=CloudProvider.AWS,
    current_region="us-east-1",
    current_gpu=GPUType.H100,
    current_price=3.5,
    interruption_warning_seconds=300
)

print(f"Strategy: {plan.strategy.value}")
print(f"Migrate to: {plan.primary_target.provider.value} {plan.primary_target.region}")
print(f"New price: ${plan.primary_target.price_per_hour}/hr")
print(f"Fallbacks available: {len(plan.fallback_targets)}")
```

### 4. Savings Calculator
Track actual savings accounting for interruption overhead.

```python
from chamber_spot.savings_calculator import SavingsCalculator

calculator = SavingsCalculator()

# Record training sessions
calculator.record_session(session)

# Generate comprehensive report
report = calculator.generate_savings_report()
print(f"Net savings: ${report.net_savings:.2f} ({report.net_savings_percent:.1f}%)")
print(f"Compute efficiency: {report.compute_efficiency_percent:.1f}%")
```

## REST API

Start the FastAPI server:

```bash
uvicorn chamber_spot.api:app --reload
```

### Endpoints

#### Get Current Prices
```bash
curl "http://localhost:8000/prices/current?providers=aws,gcp&gpu_types=h100"
```

#### Analyze Price Trend
```bash
curl "http://localhost:8000/prices/trend?provider=aws&region=us-east-1&gpu_type=h100"
```

#### Get Checkpoint Recommendation
```bash
curl -X POST "http://localhost:8000/checkpoint/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "aws",
    "region": "us-east-1",
    "gpu_type": "h100",
    "model_size_gb": 50.0,
    "training_duration_hours": 24.0
  }'
```

#### Create Migration Plan
```bash
curl -X POST "http://localhost:8000/migration/plan" \
  -H "Content-Type: application/json" \
  -d '{
    "current_provider": "aws",
    "current_region": "us-east-1",
    "current_gpu": "h100",
    "current_price": 3.5,
    "interruption_warning_seconds": 300
  }'
```

#### Compare Spot vs On-Demand
```bash
curl "http://localhost:8000/savings/compare?spot_price=3.5&on_demand_price=12.0&training_hours=48&interruption_probability=0.2"
```

Full API documentation available at `http://localhost:8000/docs`

## Installation

### Development Installation

```bash
# Clone the repository
git clone https://github.com/chamber/spot-advisor.git
cd chamber-spot-advisor

# Install with dev dependencies
pip install -e ".[dev]"
```

### Production Installation

```bash
pip install chamber-spot-advisor
```

## Testing

Run the comprehensive test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=chamber_spot --cov-report=html
```

## Architecture

```
chamber-spot-advisor/
├── src/chamber_spot/
│   ├── __init__.py
│   ├── price_tracker.py      # Track spot prices & predict interruptions
│   ├── checkpoint_advisor.py  # Recommend checkpoint frequency
│   ├── migration_planner.py   # Plan migrations when interrupted
│   ├── savings_calculator.py  # Calculate net savings
│   └── api.py                 # FastAPI application
├── tests/
│   ├── test_price_tracker.py
│   ├── test_checkpoint_advisor.py
│   ├── test_migration_planner.py
│   ├── test_savings_calculator.py
│   └── test_api.py
├── README.md
└── pyproject.toml
```

## Use Cases

### 1. Training Job Orchestration
Integrate with Chamber's Kubernetes orchestrator to automatically:
- Choose optimal spot instances based on price and availability
- Set checkpoint intervals dynamically based on interruption risk
- Execute migrations seamlessly when capacity is reclaimed

### 2. Cost Optimization Dashboard
Build dashboards showing:
- Real-time spot price trends across providers
- Potential savings for your workload mix
- Historical interruption rates and recovery times

### 3. Training Job Simulator
Estimate costs before running expensive training:
```python
comparison = calculator.compare_strategies(
    spot_price=3.5,
    on_demand_price=12.0,
    training_hours=72,
    interruption_probability=0.15,
    checkpoint_interval_minutes=20
)
```

## Example: End-to-End Workflow

```python
import asyncio
from chamber_spot import *

async def optimize_training_job():
    # 1. Find cheapest spot instance
    tracker = PriceTracker()
    await tracker.fetch_current_prices(gpu_types=[GPUType.H100])
    cheapest = tracker.get_cheapest_option(GPUType.H100)
    
    print(f"💰 Cheapest H100: {cheapest.provider.value} {cheapest.region}")
    print(f"   ${cheapest.spot_price}/hr (save {
        (cheapest.on_demand_price - cheapest.spot_price) / cheapest.on_demand_price * 100:.0f}%)")
    
    # 2. Get checkpoint recommendation
    trend = tracker.analyze_price_trend(
        cheapest.provider, cheapest.region, cheapest.gpu_type
    )
    
    advisor = CheckpointAdvisor()
    checkpoint = advisor.recommend_strategy(trend, model_size_gb=75.0)
    
    print(f"\n💾 Checkpoint Strategy: {checkpoint.strategy.value}")
    print(f"   Every {checkpoint.interval_minutes} min")
    print(f"   Risk: {checkpoint.risk_level} ({trend.interruption_probability:.1%})")
    
    # 3. If interrupted, plan migration
    if trend.interruption_probability > 0.3:
        planner = MigrationPlanner(tracker)
        migration = await planner.create_migration_plan(
            cheapest.provider,
            cheapest.region,
            cheapest.gpu_type,
            cheapest.spot_price
        )
        
        print(f"\n🔄 Migration Plan: {migration.strategy.value}")
        print(f"   Target: {migration.primary_target.provider.value}")
        print(f"   +${migration.estimated_cost_increase:.2f}/hr")

asyncio.run(optimize_training_job())
```

## Roadmap

- [ ] Real cloud provider API integrations (AWS EC2, GCP Compute, Azure VMs)
- [ ] Machine learning for interruption prediction
- [ ] Spot instance bidding strategies
- [ ] Multi-region job distribution
- [ ] Integration with Chamber's control plane
- [ ] Webhook notifications for interruption warnings
- [ ] Cost forecasting and budget alerts

## Contributing

We welcome contributions! Areas we'd love help with:
- Real cloud provider integrations
- Enhanced interruption prediction models
- Additional checkpoint strategies
- Performance optimizations

## License

MIT License - see LICENSE file for details

## About Chamber

Chamber (usechamber.io, YC W26) provides GPU infrastructure management on Kubernetes. We make it easy to run AI/ML workloads at scale with optimal cost and performance.

**Questions?** Reach out to team@usechamber.io

---

Built with ❤️ for the ML community
