# Adaptive Recovery Cascade (ARC) - Cooling System Energy Recovery

A complete Python implementation of the **Adaptive Recovery Cascade**, a reconfigurable cooling-system energy recovery architecture with adaptive exergy routing, as described in the research paper: *"The Adaptive Recovery Cascade: A Reconfigurable, Exergy-Costed Dispatch Architecture for Cooling-System Waste-Heat Recovery"*.

## Overview

The Adaptive Recovery Cascade (ARC) places three proven recovery pathways in parallel behind an actuated valve network:

- **Branch A**: Direct counter-flow heat exchange (effectiveness-NTU bounded, ε_A = 0.75)
- **Branch B**: Transcritical CO₂ heat-pump upgrade (Carnot COP bounded, γ_B = 0.775)
- **Branch C**: Organic Rankine Cycle (ORC) power generation (Carnot efficiency bounded, γ_C = 0.40)

The system uses an exergy-costed model predictive controller (MPC) to route recovered energy among these pathways in real time based on forecast conditions, sink demand, and price signals.

## Key Features

- **Paper-Calibrated Models**: Branch models calibrated against literature data (Nekså et al. 1998, Wang et al. 2019)
- **Linear Program Controller**: Receding-horizon LP with buffer dynamics and backup/shortfall variable
- **Monte Carlo Simulation**: 30-scenario ensemble (10 seeds × 3 seasons) with 2025-2026 U.S. EIA price anchoring
- **Heuristic Baseline**: Rule-based controller for comparison
- **Sensitivity Analysis**: Forecast error, control horizon, and buffer capacity analysis
- **Decision Map Visualization**: Analytical branch selection map
- **Second-Law Verification**: Ensures no branch exceeds Carnot bounds

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
cd Cooling-system-energy-recovery
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import src; print('Installation successful')"
```

## How to Run the Scripts

### 1. Monte Carlo Simulation

Runs the 30-scenario ensemble simulation comparing ARC against heuristic and fixed-pathway baselines.

```bash
python run_monte_carlo.py
```

**Output:**
- `monte_carlo_results.csv`: Full results for all 150 scenarios (30 scenarios × 5 controllers)
- Console output with summary statistics by season and controller type

**Expected Results (from paper):**
- ARC mean value: $44.90/day
- Best fixed pathway: $28.63/day
- Heuristic: $28.64/day
- ARC improvement over best fixed: 34.4%
- ARC improvement over heuristic: 59.4%

### 2. Sensitivity Analysis

Analyzes sensitivity to forecast error, control horizon, and buffer capacity.

```bash
python run_sensitivity.py
```

**Output:**
- `sensitivity_results.csv`: Sensitivity analysis results
- `sensitivity_analysis.png`: Sensitivity plots

**Expected Results (from paper):**
- Forecast error: Smooth degradation from perfect foresight ($49.50/day) to 8× noise ($32.89/day)
- Control horizon: Plateau at 6-24 hours ($43.5-45.0/day)
- Buffer capacity: Monotonic increase from 50 kWh ($39.83/day) to 1600 kWh ($51.71/day)

### 3. Decision Map Visualization

Creates the analytical decision map showing optimal branch selection as a function of source temperature and price ratio.

```bash
python -m src.decision_map
```

**Output:**
- `decision_map.png`: Decision map visualization
- Console output with region percentages

**Expected Results (from paper):**
- Direct exchange: 44.8% of region
- Heat pump: 30.1% of region
- ORC: 25.1% of region

### 4. Basic Examples

Run basic thermodynamic and branch performance examples:

```bash
python -m src.examples
```

This runs 10 examples demonstrating:
1. Basic thermodynamic calculations
2. Individual branch performance
3. Branch selection logic
4. Simple ARC simulation
5. Predefined scenario simulation
6. Parameter sweep analysis
7. Comparison with conventional systems
8. System visualization
9. Paper case study reproduction
10. Comprehensive demo

## Project Structure

```
Cooling-system-energy-recovery/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── thermodynamics.py        # Core thermodynamic models
│   ├── branches.py              # Three recovery branch implementations
│   ├── controller.py            # Original MPC controller
│   ├── controller_arc.py        # Paper-calibrated LP controller
│   ├── system.py                # System-level integration
│   ├── visualization.py         # 3D visualization and dashboards
│   ├── simulation.py            # Original simulation engine
│   ├── examples.py              # Example scripts
│   ├── monte_carlo.py          # Monte Carlo simulation (30 scenarios)
│   ├── sensitivity_analysis.py  # Sensitivity analysis
│   └── decision_map.py         # Decision map visualization
├── paper/                       # Research paper (LaTeX)
├── requirements.txt             # Python dependencies
├── run_monte_carlo.py          # Monte Carlo run script
├── run_sensitivity.py          # Sensitivity analysis run script
└── README_ARC.md               # This file
```

## Calibration Constants (from Paper)

The implementation uses the following calibration constants from the paper:

- **Branch A**: ε_A = 0.75 (realistic effectiveness for well-sized counter-flow core)
- **Branch B**: γ_B = 0.775 (Nekså et al. 1998 real-to-Carnot ratio), COP_max = 7.5
- **Branch C**: γ_C = 0.40 (Wang et al. 2019 real-to-Carnot ratio)

## Price Anchoring (2025-2026 U.S. EIA)

- **Electricity**: Base 8.5¢/kWh, Peak 14.5¢/kWh (16:00-21:00), Shoulder 11¢/kWh
- **Heat**: 2¢/kWh (from natural gas at 85% boiler efficiency)

## Seasonal Regimes

- **Winter**: Source 15-35°C, Ambient 5°C, High demand
- **Summer**: Source 35-60°C, Ambient 25°C, Moderate demand
- **Shoulder**: Source 25-45°C, Ambient 15°C, Moderate demand

## Controller Formulation

The MPC solves:

```
max Σ [p_heat(j)(D(j)-sf(j)) + p_elec(j)W_C(j) - p_elec(j)W_B(j)]
```

Subject to:
- Branch models (linearized)
- Buffer balance: S(j) = S(j-1) + Δt(Q_A + Q_H,B - D + sf)
- 0 ≤ S(j) ≤ S_max
- x_A + x_B + x_C ≤ 1
- Slew-rate limits: |x_i(j) - x_i(j-1)| ≤ 0.35
- sf(j) ≥ 0 (backup/shortfall variable)

## Quick Start Example

```python
from src import ARCMPC, BranchA_DirectExchange, BranchB_HeatPump, BranchC_ORC
from src.controller_arc import ControlConstraints
from src.thermodynamics import ThermodynamicState

# Initialize branches with paper calibration
branch_a = BranchA_DirectExchange(effectiveness=0.75)
branch_b = BranchB_HeatPump(gamma_B=0.775, cop_max=7.5)
branch_c = BranchC_ORC(gamma_C=0.40)

# Initialize controller
constraints = ControlConstraints(buffer_capacity=400.0, slew_rate_limit=0.35)
mpc = ARCMPC(branch_a, branch_b, branch_c, constraints, horizon=24, time_step=3600)

# Get control action
source_state = ThermodynamicState(temperature=308.15, mass_flow_rate=10.0)  # 35°C
sink_state = ThermodynamicState(temperature=315.15, mass_flow_rate=5.0)  # 42°C

dispatch_a, dispatch_b, dispatch_c = mpc.get_control_action(
    source_state, sink_state, demand=50.0, available_heat=50.0,
    price_heat=0.02, price_electricity=0.12, ambient=288.15
)

print(f"Dispatch fractions: A={dispatch_a:.2f}, B={dispatch_b:.2f}, C={dispatch_c:.2f}")
```

## Results Interpretation

### Monte Carlo Results

The simulation produces a CSV file with columns:
- `season`: winter, summer, shoulder
- `seed`: Random seed (0-9)
- `controller_type`: ARC, Heuristic, A-only, B-only, C-only
- `total_value`: Total operating value ($/day)
- `heat_recovered`: Total heat recovered (kWh/day)
- `power_generated`: Total power generated (kWh/day)
- `power_consumed`: Total power consumed (kWh/day)
- `dispatch_a/b/c`: Average dispatch fractions
- `buffer_utilization`: Average buffer utilization (0-1)
- `second_law_violations`: Number of Second-Law violations (should be 0)

### Sensitivity Results

The sensitivity analysis shows:
- **Forecast error**: Performance degrades smoothly, not catastrophically
- **Control horizon**: 6-hour horizon captures most value
- **Buffer capacity**: Larger buffers provide significant value

## Verification

The implementation includes Second-Law verification:
- Branch B COP never exceeds Carnot COP
- Branch C efficiency never exceeds Carnot efficiency
- ARC weakly dominates all fixed-pathway baselines in all scenarios

## Citation

If you use this implementation in your research, please cite the paper:

```
@article{arc2026,
  title={The Adaptive Recovery Cascade: A Reconfigurable, 
         Exergy-Costed Dispatch Architecture for Cooling-System 
         Waste-Heat Recovery},
  journal={Journal of Energy Systems},
  year={2026}
}
```

## References

The implementation is based on:

- Nekså, P. et al. (1998). "CO₂-heat pump water heater: characteristics, system design and experimental results"
- Wang, R. et al. (2019). "Experimental Investigation of a 300 kW Organic Rankine Cycle Unit"
- Kays, W. M. & London, A. L. (1984). "Compact Heat Exchangers"

## License

This project is provided for research and educational purposes.

## Contact

For questions about the Adaptive Recovery Cascade implementation, please refer to the research paper.
