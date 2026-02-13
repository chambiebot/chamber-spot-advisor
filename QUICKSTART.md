# Quick Start Guide

Get up and running with Chamber Spot Advisor in 5 minutes.

## Installation

```bash
cd chamber-spot-advisor
pip install -e ".[dev]"
```

## Run Tests

```bash
pytest tests/ -v
```

Expected output: All tests passing ✅

## Start the API Server

```bash
uvicorn chamber_spot.api:app --reload
```

Visit http://localhost:8000/docs for interactive API documentation.

## Example Usage

### 1. Find the Cheapest Spot Instance

```bash
curl "http://localhost:8000/prices/current?gpu_types=h100"
curl "http://localhost:8000/prices/cheapest?gpu_type=h100"
```

### 2. Get Checkpoint Recommendation

```bash
# First fetch prices
curl "http://localhost:8000/prices/current?providers=aws&regions=us-east-1&gpu_types=h100"

# Then get recommendation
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

### 3. Plan a Migration

```bash
curl -X POST "http://localhost:8000/migration/plan" \
  -H "Content-Type: application/json" \
  -d '{
    "current_provider": "aws",
    "current_region": "us-east-1",
    "current_gpu": "h100",
    "current_price": 3.5,
    "interruption_warning_seconds": 300,
    "allow_provider_switch": true
  }'
```

### 4. Compare Strategies

```bash
curl "http://localhost:8000/savings/compare?\
spot_price=3.5&\
on_demand_price=12.0&\
training_hours=48&\
interruption_probability=0.2&\
checkpoint_interval_minutes=15"
```

## Python SDK Usage

```python
import asyncio
from chamber_spot.price_tracker import PriceTracker, CloudProvider, GPUType
from chamber_spot.checkpoint_advisor import CheckpointAdvisor

async def main():
    # Track prices
    tracker = PriceTracker()
    await tracker.fetch_current_prices(
        providers=[CloudProvider.AWS],
        gpu_types=[GPUType.H100]
    )
    
    # Find cheapest
    cheapest = tracker.get_cheapest_option(GPUType.H100)
    print(f"Cheapest: {cheapest.provider.value} @ ${cheapest.spot_price}/hr")
    
    # Get checkpoint advice
    trend = tracker.analyze_price_trend(
        cheapest.provider, cheapest.region, cheapest.gpu_type
    )
    
    advisor = CheckpointAdvisor()
    rec = advisor.recommend_strategy(trend, model_size_gb=50.0)
    print(f"Checkpoint every {rec.interval_minutes} min ({rec.risk_level} risk)")

asyncio.run(main())
```

## Project Structure

```
chamber-spot-advisor/
├── src/chamber_spot/          # Source code
│   ├── price_tracker.py       # Track spot prices
│   ├── checkpoint_advisor.py  # Recommend checkpoints
│   ├── migration_planner.py   # Plan migrations
│   ├── savings_calculator.py  # Calculate savings
│   └── api.py                 # FastAPI app
├── tests/                     # Comprehensive tests
├── README.md                  # Full documentation
├── QUICKSTART.md             # This file
└── pyproject.toml            # Package config
```

## Common Workflows

### Training Job Setup
1. Fetch current prices for your GPU type
2. Find the cheapest available spot instance
3. Get checkpoint recommendation based on interruption risk
4. Start training with appropriate checkpoint interval

### Interruption Handling
1. Receive interruption warning from cloud provider
2. Create migration plan with Chamber Spot Advisor
3. Save checkpoint
4. Migrate to new instance (spot or on-demand)
5. Resume training from checkpoint

### Cost Analysis
1. Record training sessions as they complete
2. Generate savings report
3. Compare actual savings vs on-demand costs
4. Factor in interruption overhead

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the [API documentation](http://localhost:8000/docs) (after starting the server)
- Check out [tests/](tests/) for more usage examples
- Integrate with your training orchestration system

## Support

Questions or issues? Open an issue on GitHub or reach out to team@usechamber.io

---

**Happy training! 🚀**
