"""
Example Scripts for the AmirHosseinRasti Cascade

This module provides example usage scripts demonstrating various
capabilities of the ARC system implementation.
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from .thermodynamics import (
    ThermodynamicState,
    ExergyCalculator,
    EffectivenessNTU,
    CarnotBounds
)
from .branches import (
    BranchA_DirectExchange,
    BranchB_HeatPump,
    BranchC_ORC,
    BranchSelector
)
from .system import ARCCascade
from .simulation import (
    SimulationEngine,
    SimulationParameters,
    ScenarioType,
    ScenarioLibrary,
    AnalysisTools
)
from .visualization import ARCVisualizer, VisualizationConfig


def example_1_basic_thermodynamics():
    """
    Example 1: Basic Thermodynamic Calculations
    
    Demonstrates fundamental thermodynamic calculations including
    exergy, effectiveness-NTU, and Carnot bounds.
    """
    print("="*70)
    print("Example 1: Basic Thermodynamic Calculations")
    print("="*70)
    
    # Create thermodynamic states
    source_state = ThermodynamicState.from_celsius(35, mass_flow_rate=10.0)  # 35°C waste heat
    sink_state = ThermodynamicState.from_celsius(20, mass_flow_rate=8.0)    # 20°C sink
    
    print(f"\nSource State:")
    print(f"  Temperature: {source_state.temperature - 273.15:.1f}°C")
    print(f"  Mass Flow Rate: {source_state.mass_flow_rate:.1f} kg/s")
    print(f"  Specific Heat: {source_state.specific_heat:.1f} J/(kg·K)")
    
    print(f"\nSink State:")
    print(f"  Temperature: {sink_state.temperature - 273.15:.1f}°C")
    print(f"  Mass Flow Rate: {sink_state.mass_flow_rate:.1f} kg/s")
    
    # Calculate exergy
    exergy_calc = ExergyCalculator(T0=278.15)  # 5°C dead state
    exergy_rate = exergy_calc.sensible_flow_exergy(source_state)
    
    print(f"\nExergy Analysis:")
    print(f"  Available Exergy Rate: {exergy_rate/1000:.2f} kW")
    print(f"  Exergy per kg: {exergy_rate/source_state.mass_flow_rate:.1f} J/kg")
    
    # Calculate effectiveness-NTU
    ntu_calc = EffectivenessNTU(configuration="counter_flow")
    effectiveness = ntu_calc.calculate_effectiveness(NTU=3.0, C_hot=10050, C_cold=8040)
    
    print(f"\nHeat Exchanger Performance:")
    print(f"  NTU: 3.0")
    print(f"  Effectiveness: {effectiveness:.3f} ({effectiveness*100:.1f}%)")
    
    # Calculate Carnot bounds
    carnot = CarnotBounds()
    carnot_eff = carnot.carnot_efficiency(T_hot=353.15, T_cold=293.15)
    carnot_cop = carnot.carnot_cop_heating(T_hot=338.15, T_cold=298.15)
    
    print(f"\nCarnot Bounds:")
    print(f"  Power Generation Efficiency (80°C source, 20°C sink): {carnot_eff*100:.1f}%")
    print(f"  Heat Pump COP (65°C delivery, 25°C source): {carnot_cop:.2f}")
    
    print("\n" + "="*70)


def example_2_branch_performance():
    """
    Example 2: Individual Branch Performance
    
    Demonstrates the performance of each branch individually.
    """
    print("="*70)
    print("Example 2: Individual Branch Performance")
    print("="*70)
    
    # Create test conditions
    source_state = ThermodynamicState.from_celsius(35, mass_flow_rate=10.0)
    sink_state = ThermodynamicState.from_celsius(20, mass_flow_rate=8.0)
    T0 = 278.15
    
    # Branch A - Direct Exchange
    print("\n--- Branch A: Direct Counter-Flow Heat Exchange ---")
    branch_a = BranchA_DirectExchange(NTU=3.0)
    perf_a = branch_a.calculate_performance(source_state, sink_state, 1.0, T0)
    
    print(f"Heat Transfer Rate: {perf_a.heat_transfer_rate/1000:.2f} kW")
    print(f"Power Input: {perf_a.power_input/1000:.2f} kW")
    print(f"Exergy Efficiency: {perf_a.exergy_efficiency*100:.1f}%")
    print(f"COP: {perf_a.cop:.2f}")
    
    # Branch B - Heat Pump
    print("\n--- Branch B: CO2 Heat-Pump Upgrade ---")
    branch_b = BranchB_HeatPump(compressor_power=50000)
    perf_b = branch_b.calculate_performance(source_state, 338.15, 1.0, T0)  # 65°C sink
    
    print(f"Heat Delivery Rate: {perf_b.heat_transfer_rate/1000:.2f} kW")
    print(f"Power Input: {perf_b.power_input/1000:.2f} kW")
    print(f"COP: {perf_b.cop:.2f}")
    print(f"Exergy Efficiency: {perf_b.exergy_efficiency*100:.1f}%")
    
    # Branch C - ORC
    print("\n--- Branch C: ORC Power Generation ---")
    branch_c = BranchC_ORC(turbine_power=300000)
    perf_c = branch_c.calculate_performance(source_state, T0, 1.0, T0)
    
    print(f"Power Output: {perf_c.power_output/1000:.2f} kW")
    print(f"Heat Input: {perf_c.heat_transfer_rate/1000:.2f} kW")
    print(f"Efficiency: {perf_c.efficiency*100:.1f}%")
    print(f"Exergy Efficiency: {perf_c.exergy_efficiency*100:.1f}%")
    
    print("\n" + "="*70)


def example_3_branch_selection():
    """
    Example 3: Branch Selection Logic
    
    Demonstrates the branch selection logic based on economic value.
    """
    print("="*70)
    print("Example 3: Branch Selection Logic")
    print("="*70)
    
    # Create branch selector
    selector = BranchSelector()
    
    # Test different conditions
    conditions = [
        {
            "name": "Low temp source, low lift sink",
            "source_temp": 308.15,  # 35°C
            "sink_temp": 318.15,    # 45°C
            "price_heat": 0.05,
            "price_elec": 0.15
        },
        {
            "name": "High temp source, high lift sink",
            "source_temp": 353.15,  # 80°C
            "sink_temp": 338.15,    # 65°C
            "price_heat": 0.05,
            "price_elec": 0.15
        },
        {
            "name": "Low temp source, high electricity price",
            "source_temp": 308.15,  # 35°C
            "sink_temp": 318.15,    # 45°C
            "price_heat": 0.05,
            "price_elec": 0.30      # Peak pricing
        }
    ]
    
    for condition in conditions:
        print(f"\n--- {condition['name']} ---")
        
        source_state = ThermodynamicState(
            temperature=condition["source_temp"],
            mass_flow_rate=10.0
        )
        sink_state = ThermodynamicState(
            temperature=condition["sink_temp"],
            mass_flow_rate=5.0
        )
        
        values = selector.evaluate_branches(
            source_state,
            condition["sink_temp"],
            sink_state,
            condition["price_heat"],
            condition["price_elec"]
        )
        
        recommendation = selector.recommend_branch(
            source_state,
            condition["sink_temp"],
            sink_state,
            condition["price_heat"],
            condition["price_elec"]
        )
        
        print(f"Economic Values ($/hour):")
        for branch, value in values.items():
            print(f"  {branch}: ${value:.2f}")
        print(f"Recommended: {recommendation}")
    
    print("\n" + "="*70)


def example_4_simple_simulation():
    """
    Example 4: Simple ARC System Simulation
    
    Runs a simple 24-hour simulation of the complete ARC system.
    """
    print("="*70)
    print("Example 4: Simple ARC System Simulation")
    print("="*70)
    
    # Create ARC system
    arc_system = ARCCascade(
        header_max_flow=20.0,
        valve_ramp_rate=0.1,
        mpc_horizon=24,
        mpc_time_step=3600
    )
    
    # Add waste heat source
    arc_system.add_source(
        "exhaust_air",
        flow_rate=10.0,
        temperature=308.15  # 35°C
    )
    
    # Run 24-hour simulation
    print("\nRunning 24-hour simulation...")
    results = arc_system.run_simulation(duration=86400.0)
    
    # Get summary statistics
    summary = arc_system.get_summary_statistics()
    
    print(f"\nSimulation Results:")
    print(f"  Total Heat Recovered: {summary['total_heat_recovered']:.2f} kWh")
    print(f"  Total Power Generated: {summary['total_power_generated']:.2f} kWh")
    print(f"  Total Power Consumed: {summary['total_power_consumed']:.2f} kWh")
    print(f"  Net Power: {summary['net_power']:.2f} kWh")
    print(f"  Average Exergy Efficiency: {summary['average_exergy_efficiency']*100:.1f}%")
    print(f"  Control Updates: {summary['control_updates']}")
    
    print("\n" + "="*70)
    
    return arc_system


def example_5_scenario_simulation():
    """
    Example 5: Predefined Scenario Simulation
    
    Runs a predefined scenario (e.g., industrial process).
    """
    print("="*70)
    print("Example 5: Predefined Scenario Simulation")
    print("="*70)
    
    # Create ARC system
    arc_system = ARCCascade(header_max_flow=25.0)
    
    # Create simulation engine
    sim_engine = SimulationEngine(arc_system)
    
    # Run industrial process scenario
    print("\nRunning industrial process scenario...")
    summary = sim_engine.run_scenario(ScenarioType.INDUSTRIAL_PROCESS)
    
    print(f"\nScenario Results:")
    print(f"  Scenario Type: {summary['scenario_type']}")
    print(f"  Duration: {summary['duration']/3600:.1f} hours")
    print(f"  Total Heat Recovered: {summary['total_heat_recovered']:.2f} kWh")
    print(f"  Total Power Generated: {summary['total_power_generated']:.2f} kWh")
    print(f"  Average Exergy Efficiency: {summary['average_exergy_efficiency']*100:.1f}%")
    
    # Generate detailed report
    latest_results = sim_engine.simulation_results[-1]
    report = AnalysisTools.generate_report(
        latest_results,
        "Industrial Process Scenario",
        "industrial_process_report.txt"
    )
    print(f"\nDetailed report saved to: industrial_process_report.txt")
    
    print("\n" + "="*70)
    
    return arc_system, sim_engine


def example_6_parameter_sweep():
    """
    Example 6: Parameter Sweep Analysis
    
    Performs a parameter sweep to analyze system sensitivity.
    """
    print("="*70)
    print("Example 6: Parameter Sweep Analysis")
    print("="*70)
    
    # Create ARC system
    arc_system = ARCCascade(header_max_flow=20.0)
    
    # Create simulation engine
    sim_engine = SimulationEngine(arc_system)
    
    # Sweep source temperature
    print("\nSweeping source temperature from 30°C to 80°C...")
    temp_values = np.linspace(303.15, 353.15, 10)  # 30°C to 80°C
    
    results_df = sim_engine.run_parameter_sweep(
        "source_temperature",
        temp_values,
        ScenarioType.BUILDING_VENTILATION
    )
    
    print("\nParameter Sweep Results:")
    print(results_df.to_string())
    
    # Find optimal temperature
    best_idx = results_df["total_cost_savings_usd"].idxmax()
    best_temp = results_df.loc[best_idx, "source_temperature"]
    best_savings = results_df.loc[best_idx, "total_cost_savings_usd"]
    
    print(f"\nOptimal Source Temperature: {best_temp - 273.15:.1f}°C")
    print(f"Maximum Cost Savings: ${best_savings:.2f}")
    
    print("\n" + "="*70)
    
    return results_df


def example_7_comparison_with_conventional():
    """
    Example 7: Comparison with Conventional Systems
    
    Compares ARC performance against conventional single-pathway systems.
    """
    print("="*70)
    print("Example 7: Comparison with Conventional Systems")
    print("="*70)
    
    # Create ARC system
    arc_system = ARCCascade(header_max_flow=20.0)
    
    # Create simulation engine
    sim_engine = SimulationEngine(arc_system)
    
    # Run comparison
    print("\nRunning comparison analysis...")
    comparison_results = sim_engine.compare_with_conventional(
        ScenarioType.BUILDING_VENTILATION
    )
    
    comparison = comparison_results["comparison"]
    improvement = comparison_results["improvement"]
    
    print("\nPerformance Comparison:")
    for system, metrics in comparison.items():
        print(f"\n{system}:")
        print(f"  Heat Recovery: {metrics['heat_recovery']/1000:.2f} kW")
        print(f"  Power Generation: {metrics['power_generation']/1000:.2f} kW")
        print(f"  Power Consumption: {metrics['power_consumption']/1000:.2f} kW")
        print(f"  Exergy Efficiency: {metrics['exergy_efficiency']*100:.1f}%")
    
    print(f"\nARC Improvement Over Best Conventional:")
    print(f"  Heat Recovery: {improvement['heat_recovery_improvement']:+.1f}%")
    print(f"  Power Generation: {improvement['power_generation_improvement']:+.1f}%")
    print(f"  Exergy Efficiency: {improvement['exergy_efficiency_improvement']:+.1f}%")
    
    print("\n" + "="*70)


def example_8_visualization():
    """
    Example 8: System Visualization
    
    Demonstrates visualization capabilities.
    """
    print("="*70)
    print("Example 8: System Visualization")
    print("="*70)
    
    # Create and run ARC system
    arc_system = ARCCascade(header_max_flow=20.0)
    arc_system.add_source("exhaust_air", 10.0, 308.15)
    arc_system.step()  # Run one step to initialize
    
    # Create visualizer
    config = VisualizationConfig(
        figure_size=(14, 10),
        show_labels=True,
        show_flow_arrows=True
    )
    visualizer = ARCVisualizer(arc_system, config)
    
    # Create static 3D view
    print("\nCreating 3D system layout...")
    fig_3d = visualizer.create_static_3d_view(save_path="arc_3d_layout.png")
    print("3D layout saved to: arc_3d_layout.png")
    
    # Create dashboard
    print("\nCreating performance dashboard...")
    fig_dashboard = visualizer.create_dashboard(save_path="arc_dashboard.png")
    print("Dashboard saved to: arc_dashboard.png")
    
    # Create combined view
    print("\nCreating combined view...")
    fig_combined = visualizer.create_combined_view(save_path="arc_combined.png")
    print("Combined view saved to: arc_combined.png")
    
    # Export to JSON
    print("\nExporting system state to JSON...")
    visualizer.export_to_json("arc_state.json")
    print("System state saved to: arc_state.json")
    
    print("\n" + "="*70)


def example_9_case_study():
    """
    Example 9: Paper Case Study
    
    Reproduces the case study from the research paper.
    """
    print("="*70)
    print("Example 9: Paper Case Study Reproduction")
    print("="*70)
    
    # Case study conditions from paper
    T_source = 308.15  # 35°C
    T0 = 278.15        # 5°C dead state
    T_sink_high = 338.15  # 65°C process heat sink
    
    print(f"\nCase Study Conditions:")
    print(f"  Source Temperature: {T_source - 273.15:.1f}°C")
    print(f"  Dead-State Temperature: {T0 - 273.15:.1f}°C")
    print(f"  High-Lift Sink Temperature: {T_sink_high - 273.15:.1f}°C")
    
    # Create source state
    source_state = ThermodynamicState(
        temperature=T_source,
        mass_flow_rate=10.0
    )
    
    # Case 1: 65°C process heat sink available
    print(f"\n--- Case 1: 65°C Process Heat Sink Available ---")
    branch_b = BranchB_HeatPump()
    perf_b = branch_b.calculate_performance(
        source_state, T_sink_high, 1.0, T0
    )
    
    print(f"Branch B (Heat Pump):")
    print(f"  Heat Delivery: {perf_b.heat_transfer_rate/1000:.2f} kW")
    print(f"  Power Input: {perf_b.power_input/1000:.2f} kW")
    print(f"  COP: {perf_b.cop:.2f}")
    
    carnot_cop = branch_b.calculate_carnot_cop(T_source - 5, T_sink_high + 5)
    print(f"  Carnot COP: {carnot_cop:.2f}")
    print(f"  Real/Carnot Ratio: {perf_b.cop/carnot_cop:.2f}")
    
    # Case 2: No local heat sink, export electricity
    print(f"\n--- Case 2: No Local Heat Sink, Export Electricity ---")
    branch_c = BranchC_ORC()
    perf_c = branch_c.calculate_performance(source_state, T0, 1.0, T0)
    
    print(f"Branch C (ORC):")
    print(f"  Power Output: {perf_c.power_output/1000:.2f} kW")
    print(f"  Heat Input: {perf_c.heat_transfer_rate/1000:.2f} kW")
    print(f"  Efficiency: {perf_c.efficiency*100:.1f}%")
    
    carnot_eff = branch_c.calculate_carnot_efficiency(T_source, T0)
    print(f"  Carnot Efficiency: {carnot_eff*100:.1f}%")
    print(f"  Real/Carnot Ratio: {perf_c.efficiency/carnot_eff:.2f}")
    
    # Routing conclusion
    print(f"\n--- Routing Conclusion ---")
    heat_value = perf_b.heat_transfer_rate * 0.05 / 1000  # $/hour at $0.05/kWh
    power_cost = perf_b.power_input * 0.15 / 1000  # $/hour at $0.15/kWh
    net_value_b = heat_value - power_cost
    
    power_value = perf_c.power_output * 0.15 / 1000  # $/hour at $0.15/kWh
    
    print(f"Branch B Net Value: ${net_value_b:.2f}/hour")
    print(f"Branch C Value: ${power_value:.2f}/hour")
    
    if net_value_b > power_value:
        print(f"Conclusion: Controller selects Branch B (Heat Pump)")
        price_ratio_threshold = net_value_b / power_value if power_value > 0 else float('inf')
        print(f"Price ratio threshold: {price_ratio_threshold:.1f}")
    else:
        print(f"Conclusion: Controller selects Branch C (ORC)")
    
    print("\n" + "="*70)


def example_10_comprehensive_demo():
    """
    Example 10: Comprehensive Demo
    
    A comprehensive demonstration combining multiple features.
    """
    print("="*70)
    print("Example 10: Comprehensive Demo")
    print("="*70)
    
    # Create ARC system
    arc_system = ARCCascade(
        header_max_flow=25.0,
        valve_ramp_rate=0.1,
        mpc_horizon=24,
        mpc_time_step=3600
    )
    
    # Add multiple sources
    arc_system.add_source("exhaust_air", 8.0, 308.15)  # Building exhaust
    arc_system.add_source("condenser", 7.0, 323.15)   # Industrial condenser
    
    # Create simulation engine
    sim_engine = SimulationEngine(arc_system)
    
    # Run multiple scenarios
    scenarios = [
        ScenarioType.BUILDING_VENTILATION,
        ScenarioType.INDUSTRIAL_PROCESS,
        ScenarioType.DATA_CENTER
    ]
    
    print("\nRunning multiple scenarios...")
    all_results = []
    
    for scenario in scenarios:
        print(f"\n--- {scenario.value} ---")
        summary = sim_engine.run_scenario(scenario)
        all_results.append(summary)
        
        print(f"  Heat Recovered: {summary['total_heat_recovered']:.2f} kWh")
        print(f"  Power Generated: {summary['total_power_generated']:.2f} kWh")
        print(f"  Exergy Efficiency: {summary['average_exergy_efficiency']*100:.1f}%")
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualizer = ARCVisualizer(arc_system)
    visualizer.create_combined_view(save_path="demo_combined.png")
    
    # Export data
    sim_engine.export_results("demo_results.csv", format="csv")
    sim_engine.export_results("demo_results.json", format="json")
    
    print("\nResults exported to demo_results.csv and demo_results.json")
    
    print("\n" + "="*70)
    print("Comprehensive Demo Complete!")
    print("="*70)


def main():
    """
    Main function to run all examples.
    """
    print("\n")
    print("*"*70)
    print("* AmirHosseinRasti Cascade - Example Scripts")
    print("*"*70)
    print("\n")
    
    # Run selected examples
    example_1_basic_thermodynamics()
    example_2_branch_performance()
    example_3_branch_selection()
    example_4_simple_simulation()
    example_9_case_study()
    
    print("\n")
    print("*"*70)
    print("* Examples Complete!")
    print("*"*70)
    print("\n")


if __name__ == "__main__":
    main()
