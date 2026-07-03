# AmirHosseinRasti Cascade (ARC) - Cooling System Energy Recovery

A complete Python implementation of the AmirHosseinRasti Cascade, a reconfigurable cooling-system energy recovery architecture with adaptive exergy routing. This system implements the thermodynamic principles and control strategies described in the research paper on adaptive exergy routing for waste heat recovery.

## Overview

The AmirHosseinRasti Cascade (ARC) is an innovative energy recovery system that places three proven recovery pathways in parallel behind an actuated valve network:

- **Branch A**: Direct counter-flow heat exchange (effectiveness-NTU bounded)
- **Branch B**: Transcritical CO₂ heat-pump upgrade (Carnot COP bounded)
- **Branch C**: Organic Rankine Cycle (ORC) power generation (Carnot efficiency bounded)

The system uses an exergy-costed model predictive controller (MPC) to route recovered energy among these pathways in real time based on forecast conditions, sink demand, and price signals.

## Features

- **Complete Thermodynamic Models**: Exergy calculations, effectiveness-NTU relations, Carnot bounds
- **Three Recovery Branches**: Fully implemented models for direct exchange, heat pump, and ORC
- **Model Predictive Control**: Real-time optimization with receding-horizon controller
- **Multi-Port Valve Network**: Simulated valve routing with ramp-rate constraints
- **3D Visualization**: Interactive 3D system layout and performance dashboards
- **Comprehensive Simulation**: Time-series data generation, scenario testing, parameter sweeps
- **Scenario Library**: Predefined scenarios for building ventilation, industrial processes, data centers, etc.
- **Analysis Tools**: Energy balance, economic analysis, exergy analysis, and reporting

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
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

## Quick Start

### Basic Usage

```python
from src import ARCCascade, ThermodynamicState
from src.simulation import SimulationEngine, ScenarioType

# Create ARC system
arc_system = ARCCascade(header_max_flow=20.0)

# Add waste heat source
arc_system.add_source("exhaust_air", flow_rate=10.0, temperature=308.15)  # 35°C

# Run a simple simulation
results = arc_system.run_simulation(duration=86400.0)  # 24 hours

# Get summary statistics
summary = arc_system.get_summary_statistics()
print(f"Total Heat Recovered: {summary['total_heat_recovered']:.2f} kWh")
print(f"Average Exergy Efficiency: {summary['average_exergy_efficiency']*100:.1f}%")
```

### Running Examples

The package includes comprehensive example scripts demonstrating all features:

```bash
python -m src.examples
```

This will run a series of examples including:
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
│   ├── controller.py            # MPC and routing controller
│   ├── system.py                # System-level integration
│   ├── visualization.py         # 3D visualization and dashboards
│   ├── simulation.py            # Simulation engine and scenarios
│   └── examples.py              # Example scripts
├── paper/                       # Research paper (LaTeX)
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Core Modules

### Thermodynamic Models (`thermodynamics.py`)

Implements fundamental thermodynamic equations:

- **ExergyCalculator**: Calculates flow exergy and second-law efficiency
- **EffectivenessNTU**: Heat exchanger effectiveness-NTU relations
- **CarnotBounds**: Carnot efficiency and COP bounds
- **Psychrometrics**: Moist air properties for ERV calculations
- **FluidProperties**: Properties of air, water, CO₂, and ORC working fluids

```python
from src.thermodynamics import ExergyCalculator, ThermodynamicState

# Create state
state = ThermodynamicState.from_celsius(35, mass_flow_rate=10.0)

# Calculate exergy
exergy_calc = ExergyCalculator(T0=278.15)
exergy_rate = exergy_calc.sensible_flow_exergy(state)
```

### Recovery Branches (`branches.py`)

Implements the three parallel recovery pathways:

- **BranchA_DirectExchange**: Counter-flow heat exchange
- **BranchB_HeatPump**: Transcritical CO₂ heat pump
- **BranchC_ORC**: Organic Rankine Cycle power generation

```python
from src.branches import BranchA_DirectExchange, BranchB_HeatPump, BranchC_ORC

# Create branches
branch_a = BranchA_DirectExchange(NTU=3.0)
branch_b = BranchB_HeatPump(compressor_power=50000)
branch_c = BranchC_ORC(turbine_power=300000)

# Calculate performance
perf_a = branch_a.calculate_performance(source_state, sink_state, 1.0, T0)
```

### Controller (`controller.py`)

Implements the exergy-costed model predictive controller:

- **ExergyCostedMPC**: Receding-horizon optimization
- **RoutingController**: High-level coordination
- **ForecastLayer**: Price and demand forecasting

```python
from src.controller import ExergyCostedMPC, ControlConstraints

# Create MPC
constraints = ControlConstraints(max_flow_rate=20.0)
mpc = ExergyCostedMPC(branch_a, branch_b, branch_c, constraints, horizon=24)

# Get optimal control action
dispatch_a, dispatch_b, dispatch_c = mpc.get_control_action(
    source_state, sink_state, price_heat, price_electricity
)
```

### System Integration (`system.py`)

Complete ARC system implementation:

- **ARCCascade**: Full system integration
- **WasteHeatHeader**: Combined waste-heat source
- **MultiPortValve**: Routing valve network
- **SystemComparison**: Comparison with conventional systems

```python
from src.system import ARCCascade

# Create complete system
arc = ARCCascade(header_max_flow=20.0, mpc_horizon=24)

# Add sources and run
arc.add_source("exhaust_air", 10.0, 308.15)
result = arc.step(price_heat=0.05, price_electricity=0.15)
```

### Visualization (`visualization.py`)

3D visualization and performance dashboards:

- **ARCVisualizer**: Main visualization class
- **SystemLayout3D**: 3D system layout
- **PerformanceDashboard**: Real-time performance metrics

```python
from src.visualization import ARCVisualizer, VisualizationConfig

# Create visualizer
config = VisualizationConfig(figure_size=(14, 10))
visualizer = ARCVisualizer(arc_system, config)

# Create views
visualizer.create_static_3d_view(save_path="layout.png")
visualizer.create_dashboard(save_path="dashboard.png")
visualizer.create_combined_view(save_path="combined.png")
```

### Simulation Engine (`simulation.py`)

Comprehensive simulation framework:

- **SimulationEngine**: Main simulation engine
- **TimeSeriesGenerator**: Realistic data generation
- **ScenarioLibrary**: Predefined scenarios
- **AnalysisTools**: Energy, economic, and exergy analysis

```python
from src.simulation import SimulationEngine, ScenarioType

# Create simulation engine
sim_engine = SimulationEngine(arc_system)

# Run predefined scenario
summary = sim_engine.run_scenario(ScenarioType.INDUSTRIAL_PROCESS)

# Parameter sweep
results = sim_engine.run_parameter_sweep(
    "source_temperature", 
    np.linspace(303.15, 353.15, 10)
)

# Export results
sim_engine.export_results("results.csv", format="csv")
```

## Predefined Scenarios

The simulation engine includes several predefined scenarios:

- **BUILDING_VENTILATION**: ERV/HRV system for building ventilation
- **INDUSTRIAL_PROCESS**: Industrial waste heat recovery
- **DATA_CENTER**: Data center cooling heat recovery
- **DISTRICT_HEATING**: District heating integration
- **MIXED_USE**: Mixed-use development scenario

```python
from src.simulation import ScenarioType

# Run industrial process scenario
summary = sim_engine.run_scenario(ScenarioType.INDUSTRIAL_PROCESS)
```

## Thermodynamic Background

### Exergy Calculation

The available exergy in a thermal stream is calculated as:

```
Ẋ = ṁ·cp·[(T - T₀) - T₀·ln(T/T₀)]
```

Where:
- ṁ = mass flow rate
- cp = specific heat capacity
- T = stream temperature
- T₀ = dead-state (ambient) temperature

### Effectiveness-NTU

For counter-flow heat exchangers:

```
ε = [1 - exp(-NTU·(1 - Cᵣ))] / [1 - Cᵣ·exp(-NTU·(1 - Cᵣ))]
```

Where:
- NTU = Number of Transfer Units
- Cᵣ = capacity rate ratio

### Carnot Bounds

- **Power Generation**: η_Carnot = 1 - T_cold/T_hot
- **Heat Pump COP**: COP_Carnot = T_hot/(T_hot - T_cold)

## Control Strategy

The MPC solves the following optimization problem at each time step:

```
max Σ [p_heat(k)·(Q_A(k) + Q_B(k)) + p_elec(k)·W_C(k) - p_elec(k)·W_B(k)]
```

Subject to:
- Branch physical models
- Capacity limits
- Valve ramp-rate constraints
- x_A + x_B + x_C ≤ 1

## Case Study Example

Reproducing the paper's case study (35°C source, 5°C ambient):

```python
from src import ThermodynamicState
from src.branches import BranchB_HeatPump, BranchC_ORC

# Case conditions
T_source = 308.15  # 35°C
T0 = 278.15        # 5°C
T_sink = 338.15    # 65°C

source_state = ThermodynamicState(temperature=T_source, mass_flow_rate=10.0)

# Branch B: Heat pump to 65°C
branch_b = BranchB_HeatPump()
perf_b = branch_b.calculate_performance(source_state, T_sink, 1.0, T0)
print(f"Branch B COP: {perf_b.cop:.2f}")

# Branch C: ORC power generation
branch_c = BranchC_ORC()
perf_c = branch_c.calculate_performance(source_state, T0, 1.0, T0)
print(f"Branch C Efficiency: {perf_c.efficiency*100:.1f}%")
```

## Advanced Usage

### Custom Scenarios

```python
from src.simulation import SimulationParameters

# Create custom parameters
params = SimulationParameters(
    duration=86400.0,
    time_step=300.0,
    source_temperature_profile=custom_temp_profile,
    demand_profile=custom_demand_profile,
    price_electricity_profile=custom_price_profile
)

# Run custom scenario
summary = sim_engine.run_scenario(ScenarioType.CUSTOM, params)
```

### Parameter Sweeps

```python
# Sweep source temperature
temp_values = np.linspace(303.15, 353.15, 10)  # 30°C to 80°C
results = sim_engine.run_parameter_sweep(
    "source_temperature",
    temp_values,
    ScenarioType.BUILDING_VENTILATION
)

# Analyze results
print(results)
```

### Comparison Analysis

```python
from src.system import SystemComparison

# Compare ARC with conventional systems
comparison_tool = SystemComparison(arc_system)
comparison = comparison_tool.compare_systems(
    source_state, sink_state, sink_temperature
)
improvement = comparison_tool.calculate_improvement(comparison)
```

### Visualization Customization

```python
from src.visualization import VisualizationConfig

config = VisualizationConfig(
    figure_size=(16, 12),
    dpi=150,
    animation_interval=50,
    show_labels=True,
    show_flow_arrows=True,
    show_temperature_gradient=True
)

visualizer = ARCVisualizer(arc_system, config)
```

## Performance Analysis

### Energy Balance

```python
from src.simulation import AnalysisTools

energy_balance = AnalysisTools.calculate_energy_balance(results)
print(f"Heat Recovery Efficiency: {energy_balance['heat_recovery_efficiency']*100:.1f}%")
```

### Economic Analysis

```python
economic = AnalysisTools.calculate_economic_analysis(results)
print(f"Net Revenue: ${economic['net_revenue_usd']:.2f}")
```

### Exergy Analysis

```python
exergy = AnalysisTools.calculate_exergy_analysis(results)
print(f"Average Exergy Efficiency: {exergy['average_exergy_efficiency_percent']:.1f}%")
```

### Generate Report

```python
report = AnalysisTools.generate_report(
    results,
    "My Scenario",
    "report.txt"
)
```

## Output Formats

The simulation engine supports multiple export formats:

- **CSV**: Time-series data in comma-separated values
- **JSON**: Complete results in JSON format
- **Pickle**: Serialized Python objects

```python
sim_engine.export_results("data.csv", format="csv")
sim_engine.export_results("data.json", format="json")
sim_engine.export_results("data.pkl", format="pickle")
```

## Visualization Outputs

The visualization module can generate:

- **3D System Layout**: Static 3D view of the complete system
- **Performance Dashboard**: Real-time performance metrics
- **Combined View**: 3D layout with performance summary
- **Animation**: Real-time animated visualization
- **JSON Export**: System state for external tools

## Limitations and Assumptions

1. **Thermodynamic Models**: Simplified models based on first and second law principles
2. **Component Performance**: Uses quality factors based on literature data
3. **Forecasting**: Simplified forecasting patterns (can be replaced with external APIs)
4. **Optimization**: Uses scipy.optimize (can be upgraded to dedicated solvers)
5. **Visualization**: 3D rendering uses matplotlib (limited interactivity)

## Citation

If you use this implementation in your research, please cite the original paper:

```
@article{rasti2024arc,
  title={Cooling-System Energy Recovery: Thermodynamic Principles, 
         System Architectures, and the AmirHosseinRasti Cascade 
         for Adaptive Exergy Routing},
  author={AmirHosseinRasti},
  journal={Journal of Energy Systems},
  year={2024}
}
```

## References

The implementation is based on the following research:

- Lorentzen, G. (1994). "Revival of carbon dioxide as a refrigerant"
- Nekså, P. et al. (1998). "CO₂-heat pump water heater: characteristics, system design and experimental results"
- Wang, R. et al. (2019). "Experimental Investigation of a 300 kW Organic Rankine Cycle Unit"
- Sayadi, S. et al. (2019). "Exergy-based control strategies for the efficient operation of building energy systems"
- Kays, W. M. & London, A. L. (1984). "Compact Heat Exchangers"

## License

This project is provided for research and educational purposes.

## Contributing

Contributions are welcome! Areas for improvement:

- Integration with real building automation systems
- Advanced forecasting (machine learning, weather APIs)
- Higher-fidelity component models
- Web-based visualization dashboard
- Real-time hardware integration
- Additional working fluids for ORC

## Contact

For questions or feedback about the AmirHosseinRasti Cascade implementation, please refer to the research paper or open an issue in the repository.

## Acknowledgments

This implementation is based on the theoretical framework developed in the research paper on adaptive exergy routing for cooling-system energy recovery. The thermodynamic models and control strategies are grounded in established first and second law principles and experimental data from the literature.
