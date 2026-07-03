"""
Comprehensive Simulation Engine for the AmirHosseinRasti Cascade

This module provides a complete simulation framework for the ARC system,
including time-series data generation, scenario testing, parameter sweeps,
and detailed analysis capabilities.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
from enum import Enum
import json
import pickle

from .thermodynamics import ThermodynamicState
from .system import ARCCascade, SystemComparison
from .visualization import ARCVisualizer, VisualizationConfig


class ScenarioType(Enum):
    """Enumeration of simulation scenario types"""
    BUILDING_VENTILATION = "building_ventilation"
    INDUSTRIAL_PROCESS = "industrial_process"
    DATA_CENTER = "data_center"
    DISTRICT_HEATING = "district_heating"
    MIXED_USE = "mixed_use"
    CUSTOM = "custom"


@dataclass
class SimulationParameters:
    """
    Parameters for simulation configuration.
    
    Attributes:
        duration: Simulation duration in seconds
        time_step: Simulation time step in seconds
        ambient_temperature: Ambient temperature in Kelvin
        source_temperature_profile: Source temperature profile over time
        demand_profile: Heat demand profile over time
        price_heat_profile: Heat price profile over time ($/kWh)
        price_electricity_profile: Electricity price profile over time ($/kWh)
        source_flow_rate: Source flow rate in kg/s
        sink_temperature: Required sink temperature in Kelvin
        sink_flow_rate: Sink flow rate in kg/s
    """
    duration: float = 86400.0  # 24 hours
    time_step: float = 300.0  # 5 minutes
    ambient_temperature: float = 278.15  # 5°C
    source_temperature_profile: Optional[np.ndarray] = None
    demand_profile: Optional[np.ndarray] = None
    price_heat_profile: Optional[np.ndarray] = None
    price_electricity_profile: Optional[np.ndarray] = None
    source_flow_rate: float = 10.0
    sink_temperature: float = 308.15  # 35°C
    sink_flow_rate: float = 5.0


class TimeSeriesGenerator:
    """
    Generates realistic time-series data for simulation scenarios.
    """
    
    def __init__(self, duration: float, time_step: float):
        """
        Initialize time series generator.
        
        Args:
            duration: Total duration in seconds
            time_step: Time step in seconds
        """
        self.duration = duration
        self.time_step = time_step
        self.num_steps = int(duration / time_step)
        self.time_array = np.arange(self.num_steps) * time_step
    
    def generate_daily_temperature_profile(self,
                                           base_temp: float,
                                           amplitude: float = 10.0,
                                           phase_offset: float = 0.0) -> np.ndarray:
        """
        Generate daily temperature variation profile.
        
        Args:
            base_temp: Base temperature in Kelvin
            amplitude: Temperature amplitude in Kelvin
            phase_offset: Phase offset in hours
            
        Returns:
            Temperature profile array
        """
        hours = self.time_array / 3600.0
        # Daily sinusoidal pattern with peak at 3 PM (15:00)
        temp_profile = base_temp + amplitude * np.sin(
            2 * np.pi * (hours - 15 - phase_offset) / 24
        )
        return temp_profile
    
    def generate_weekly_demand_profile(self,
                                      base_demand: float = 0.5,
                                      weekday_multiplier: float = 1.2,
                                      weekend_multiplier: float = 0.7) -> np.ndarray:
        """
        Generate weekly demand profile with weekday/weekend patterns.
        
        Args:
            base_demand: Base demand level (0-1)
            weekday_multiplier: Multiplier for weekdays
            weekend_multiplier: Multiplier for weekends
            
        Returns:
            Demand profile array
        """
        days = self.time_array / 86400.0
        day_of_week = (days % 7).astype(int)
        
        # Weekday/weekend pattern
        is_weekend = day_of_week >= 5
        weekly_multiplier = np.where(
            is_weekend,
            weekend_multiplier,
            weekday_multiplier
        )
        
        # Daily pattern (higher during day)
        hours = (self.time_array / 3600.0) % 24
        daily_pattern = 0.5 + 0.5 * np.sin(2 * np.pi * (hours - 6) / 24)
        
        demand_profile = base_demand * weekly_multiplier * daily_pattern
        return np.clip(demand_profile, 0.0, 1.0)
    
    def generate_electricity_price_profile(self,
                                          base_price: float = 0.12,
                                          peak_price: float = 0.25,
                                          shoulder_price: float = 0.18) -> np.ndarray:
        """
        Generate time-of-use electricity price profile.
        
        Args:
            base_price: Off-peak price in $/kWh
            peak_price: Peak price in $/kWh
            shoulder_price: Shoulder price in $/kWh
            
        Returns:
            Price profile array
        """
        hours = (self.time_array / 3600.0) % 24
        
        # TOU pricing: peak 2-6 PM, shoulder 6-10 PM, off-peak otherwise
        price_profile = np.full_like(hours, base_price)
        price_profile[(hours >= 14) & (hours < 18)] = peak_price
        price_profile[(hours >= 18) & (hours < 22)] = shoulder_price
        
        return price_profile
    
    def generate_heat_price_profile(self,
                                   base_price: float = 0.05,
                                   seasonal_variation: float = 0.02) -> np.ndarray:
        """
        Generate heat price profile (relatively stable).
        
        Args:
            base_price: Base heat price in $/kWh
            seasonal_variation: Seasonal variation amplitude
            
        Returns:
            Price profile array
        """
        days = self.time_array / 86400.0
        # Seasonal variation (higher in winter)
        seasonal_factor = 1.0 + seasonal_variation * np.cos(2 * np.pi * days / 365)
        price_profile = base_price * seasonal_factor
        return price_profile
    
    def generate_source_flow_profile(self,
                                    base_flow: float = 10.0,
                                    variation: float = 0.3) -> np.ndarray:
        """
        Generate source flow rate profile with random variations.
        
        Args:
            base_flow: Base flow rate in kg/s
            variation: Relative variation magnitude
            
        Returns:
            Flow rate profile array
        """
        # Random variations
        np.random.seed(42)
        noise = np.random.normal(0, variation, self.num_steps)
        flow_profile = base_flow * (1 + noise)
        return np.clip(flow_profile, 0.0, base_flow * 2)
    
    def generate_industrial_process_profile(self,
                                           process_cycles: int = 8,
                                           cycle_duration: float = 3600.0) -> np.ndarray:
        """
        Generate industrial batch process profile.
        
        Args:
            process_cycles: Number of process cycles per day
            cycle_duration: Duration of each cycle in seconds
            
        Returns:
            Demand profile array
        """
        demand_profile = np.zeros(self.num_steps)
        steps_per_cycle = int(cycle_duration / self.time_step)
        
        for cycle in range(process_cycles):
            start_step = cycle * int(86400 / (process_cycles * self.time_step))
            end_step = min(start_step + steps_per_cycle, self.num_steps)
            
            # Ramp up, steady, ramp down pattern
            cycle_length = end_step - start_step
            for i in range(cycle_length):
                if i < cycle_length * 0.2:
                    # Ramp up
                    demand_profile[start_step + i] = i / (cycle_length * 0.2)
                elif i < cycle_length * 0.8:
                    # Steady state
                    demand_profile[start_step + i] = 1.0
                else:
                    # Ramp down
                    demand_profile[start_step + i] = 1.0 - (i - cycle_length * 0.8) / (cycle_length * 0.2)
        
        return demand_profile


class SimulationEngine:
    """
    Main simulation engine for the ARC system.
    
    Runs comprehensive simulations with various scenarios, collects data,
    and provides analysis tools.
    """
    
    def __init__(self, arc_system: ARCCascade):
        """
        Initialize simulation engine.
        
        Args:
            arc_system: ARC system instance to simulate
        """
        self.arc_system = arc_system
        self.simulation_results = []
        self.current_scenario = None
        
        # Data storage
        self.time_series_data = {
            "time": [],
            "header_temp": [],
            "header_flow": [],
            "dispatch_a": [],
            "dispatch_b": [],
            "dispatch_c": [],
            "heat_recovery": [],
            "power_generation": [],
            "power_consumption": [],
            "exergy_efficiency": [],
            "cop_b": [],
            "efficiency_c": [],
            "price_electricity": [],
            "demand": []
        }
    
    def run_scenario(self,
                     scenario_type: ScenarioType,
                     params: SimulationParameters = None) -> Dict:
        """
        Run a predefined simulation scenario.
        
        Args:
            scenario_type: Type of scenario to run
            params: Custom simulation parameters
            
        Returns:
            Dictionary with simulation results
        """
        if params is None:
            params = self._get_default_params(scenario_type)
        
        self.current_scenario = scenario_type
        
        # Generate time series data
        generator = TimeSeriesGenerator(params.duration, params.time_step)
        
        if params.source_temperature_profile is None:
            params.source_temperature_profile = generator.generate_daily_temperature_profile(
                base_temp=308.15,  # 35°C
                amplitude=15.0
            )
        
        if params.demand_profile is None:
            if scenario_type == ScenarioType.INDUSTRIAL_PROCESS:
                params.demand_profile = generator.generate_industrial_process_profile()
            else:
                params.demand_profile = generator.generate_weekly_demand_profile()
        
        if params.price_electricity_profile is None:
            params.price_electricity_profile = generator.generate_electricity_price_profile()
        
        if params.price_heat_profile is None:
            params.price_heat_profile = generator.generate_heat_price_profile()
        
        # Reset system
        self.arc_system.reset()
        
        # Clear data storage
        for key in self.time_series_data:
            self.time_series_data[key] = []
        
        # Run simulation
        results = []
        num_steps = int(params.duration / params.time_step)
        
        for step in range(num_steps):
            # Update source conditions
            source_temp = params.source_temperature_profile[step]
            source_flow = params.source_flow_rate
            
            self.arc_system.add_source(
                "combined_source",
                source_flow,
                source_temp
            )
            
            # Update sink conditions
            self.arc_system.update_sink_state(
                "low_lift",
                params.sink_temperature,
                params.sink_flow_rate
            )
            
            # Get current prices and demand
            price_heat = params.price_heat_profile[step]
            price_elec = params.price_electricity_profile[step]
            demand = params.demand_profile[step]
            
            # Execute simulation step
            result = self.arc_system.step(
                price_heat=price_heat,
                price_electricity=price_elec,
                demand=demand,
                T0=params.ambient_temperature
            )
            
            # Store data
            self._store_step_data(result, step, price_elec, demand)
            results.append(result)
        
        # Calculate summary statistics
        summary = self.arc_system.get_summary_statistics()
        summary["scenario_type"] = scenario_type.value
        summary["duration"] = params.duration
        summary["num_steps"] = num_steps
        
        self.simulation_results.append({
            "scenario": scenario_type.value,
            "parameters": params,
            "results": results,
            "summary": summary,
            "time_series": self.time_series_data.copy()
        })
        
        return summary
    
    def _get_default_params(self, scenario_type: ScenarioType) -> SimulationParameters:
        """Get default parameters for a scenario type"""
        params = SimulationParameters()
        
        if scenario_type == ScenarioType.BUILDING_VENTILATION:
            params.source_temperature_profile = None
            params.source_flow_rate = 5.0
            params.sink_temperature = 308.15  # 35°C
            params.ambient_temperature = 278.15  # 5°C
        
        elif scenario_type == ScenarioType.INDUSTRIAL_PROCESS:
            params.source_temperature_profile = None
            params.source_flow_rate = 15.0
            params.sink_temperature = 338.15  # 65°C
            params.ambient_temperature = 283.15  # 10°C
        
        elif scenario_type == ScenarioType.DATA_CENTER:
            params.source_temperature_profile = None
            params.source_flow_rate = 20.0
            params.sink_temperature = 318.15  # 45°C
            params.ambient_temperature = 293.15  # 20°C
        
        elif scenario_type == ScenarioType.DISTRICT_HEATING:
            params.source_temperature_profile = None
            params.source_flow_rate = 25.0
            params.sink_temperature = 348.15  # 75°C
            params.ambient_temperature = 268.15  # -5°C
        
        elif scenario_type == ScenarioType.MIXED_USE:
            params.source_temperature_profile = None
            params.source_flow_rate = 12.0
            params.sink_temperature = 323.15  # 50°C
            params.ambient_temperature = 283.15  # 10°C
        
        return params
    
    def _store_step_data(self, result: Dict, step: int, price_elec: float, demand: float):
        """Store data from a single simulation step"""
        self.time_series_data["time"].append(step * self.arc_system.dt)
        self.time_series_data["header_temp"].append(result["header_state"].temperature - 273.15)
        self.time_series_data["header_flow"].append(result["header_state"].mass_flow_rate)
        self.time_series_data["dispatch_a"].append(result["dispatch"]["A"])
        self.time_series_data["dispatch_b"].append(result["dispatch"]["B"])
        self.time_series_data["dispatch_c"].append(result["dispatch"]["C"])
        self.time_series_data["heat_recovery"].append(
            (result["performances"]["A"].heat_transfer_rate + 
             result["performances"]["B"].heat_transfer_rate) / 1000.0
        )
        self.time_series_data["power_generation"].append(
            result["performances"]["C"].power_output / 1000.0
        )
        self.time_series_data["power_consumption"].append(
            result["performances"]["B"].power_input / 1000.0
        )
        self.time_series_data["exergy_efficiency"].append(
            result["system_performance"]["exergy_efficiency"] * 100
        )
        self.time_series_data["cop_b"].append(result["performances"]["B"].cop)
        self.time_series_data["efficiency_c"].append(result["performances"]["C"].efficiency * 100)
        self.time_series_data["price_electricity"].append(price_elec)
        self.time_series_data["demand"].append(demand)
    
    def run_parameter_sweep(self,
                          parameter_name: str,
                          parameter_values: List[float],
                          scenario_type: ScenarioType = ScenarioType.BUILDING_VENTILATION) -> pd.DataFrame:
        """
        Run a parameter sweep analysis.
        
        Args:
            parameter_name: Name of parameter to sweep
            parameter_values: List of parameter values to test
            scenario_type: Base scenario type
            
        Returns:
            DataFrame with sweep results
        """
        results = []
        
        for value in parameter_values:
            params = self._get_default_params(scenario_type)
            
            # Set parameter value
            if parameter_name == "source_temperature":
                params.source_temperature_profile = np.full(
                    int(params.duration / params.time_step), value
                )
            elif parameter_name == "source_flow_rate":
                params.source_flow_rate = value
            elif parameter_name == "sink_temperature":
                params.sink_temperature = value
            elif parameter_name == "sink_flow_rate":
                params.sink_flow_rate = value
            elif parameter_name == "ambient_temperature":
                params.ambient_temperature = value
            else:
                raise ValueError(f"Unknown parameter: {parameter_name}")
            
            # Run simulation
            summary = self.run_scenario(scenario_type, params)
            
            # Store result
            results.append({
                parameter_name: value,
                "total_heat_recovered_kwh": summary["total_heat_recovered"],
                "total_power_generated_kwh": summary["total_power_generated"],
                "total_power_consumed_kwh": summary["total_power_consumed"],
                "net_power_kwh": summary["net_power"],
                "average_exergy_efficiency": summary["average_exergy_efficiency"],
                "total_cost_savings_usd": summary.get("total_cost_savings", 0)
            })
        
        return pd.DataFrame(results)
    
    def compare_with_conventional(self,
                                 scenario_type: ScenarioType = ScenarioType.BUILDING_VENTILATION) -> Dict:
        """
        Compare ARC performance against conventional single-pathway systems.
        
        Args:
            scenario_type: Scenario type for comparison
            
        Returns:
            Dictionary with comparison results
        """
        # Run ARC simulation
        arc_summary = self.run_scenario(scenario_type)
        
        # Get final system state
        source_state = self.arc_system.header.current_state
        sink_state = self.arc_system.sink_states["low_lift"]
        sink_temperature = self.arc_system.sink_states["high_lift"].temperature
        
        # Run comparison
        comparison_tool = SystemComparison(self.arc_system)
        comparison = comparison_tool.compare_systems(
            source_state, sink_state, sink_temperature
        )
        improvement = comparison_tool.calculate_improvement(comparison)
        
        return {
            "arc_summary": arc_summary,
            "comparison": comparison,
            "improvement": improvement
        }
    
    def export_results(self, filename: str, format: str = "csv"):
        """
        Export simulation results to file.
        
        Args:
            filename: Output filename
            format: Export format ('csv', 'json', 'pickle')
        """
        if not self.simulation_results:
            raise ValueError("No simulation results to export")
        
        latest_result = self.simulation_results[-1]
        
        if format == "csv":
            # Export time series data
            df = pd.DataFrame(latest_result["time_series"])
            df.to_csv(filename, index=False)
        
        elif format == "json":
            # Export summary and time series
            export_data = {
                "summary": latest_result["summary"],
                "time_series": {k: [float(v) for v in vals] 
                               for k, vals in latest_result["time_series"].items()}
            }
            with open(filename, 'w') as f:
                json.dump(export_data, f, indent=2)
        
        elif format == "pickle":
            # Export complete results
            with open(filename, 'wb') as f:
                pickle.dump(latest_result, f)
        
        else:
            raise ValueError(f"Unknown format: {format}")
    
    def get_time_series_dataframe(self) -> pd.DataFrame:
        """
        Get time series data as pandas DataFrame.
        
        Returns:
            DataFrame with time series data
        """
        if not self.simulation_results:
            raise ValueError("No simulation results available")
        
        return pd.DataFrame(self.simulation_results[-1]["time_series"])
    
    def plot_time_series(self, save_path: Optional[str] = None):
        """
        Plot time series results.
        
        Args:
            save_path: Optional path to save the figure
        """
        import matplotlib.pyplot as plt
        
        df = self.get_time_series_dataframe()
        
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        fig.suptitle(f'ARC Simulation Results - {self.current_scenario.value if self.current_scenario else "Custom"}', 
                     fontsize=16, fontweight='bold')
        
        # Temperature and flow
        axes[0, 0].plot(df["time"] / 3600, df["header_temp"], 'r-', label='Header Temp')
        axes[0, 0].set_xlabel('Time (hours)')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(df["time"] / 3600, df["header_flow"], 'b-', label='Flow Rate')
        axes[0, 1].set_xlabel('Time (hours)')
        axes[0, 1].set_ylabel('Flow Rate (kg/s)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Dispatch fractions
        axes[1, 0].plot(df["time"] / 3600, df["dispatch_a"], label='Branch A', color='blue')
        axes[1, 0].plot(df["time"] / 3600, df["dispatch_b"], label='Branch B', color='orange')
        axes[1, 0].plot(df["time"] / 3600, df["dispatch_c"], label='Branch C', color='green')
        axes[1, 0].set_xlabel('Time (hours)')
        axes[1, 0].set_ylabel('Dispatch Fraction')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Power flows
        axes[1, 1].plot(df["time"] / 3600, df["power_generation"], 'g-', label='Generation')
        axes[1, 1].plot(df["time"] / 3600, df["power_consumption"], 'r-', label='Consumption')
        axes[1, 1].set_xlabel('Time (hours)')
        axes[1, 1].set_ylabel('Power (kW)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Heat recovery
        axes[2, 0].plot(df["time"] / 3600, df["heat_recovery"], 'purple', linewidth=2)
        axes[2, 0].set_xlabel('Time (hours)')
        axes[2, 0].set_ylabel('Heat Recovery (kW)')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Exergy efficiency
        axes[2, 1].plot(df["time"] / 3600, df["exergy_efficiency"], 'darkgreen', linewidth=2)
        axes[2, 1].set_xlabel('Time (hours)')
        axes[2, 1].set_ylabel('Exergy Efficiency (%)')
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=100, bbox_inches='tight')
        
        return fig


class ScenarioLibrary:
    """
    Library of predefined simulation scenarios.
    """
    
    @staticmethod
    def get_building_ventilation_scenario() -> SimulationParameters:
        """Get building ventilation ERV scenario parameters"""
        return SimulationParameters(
            duration=86400.0,  # 24 hours
            time_step=300.0,  # 5 minutes
            ambient_temperature=278.15,  # 5°C
            source_flow_rate=5.0,
            sink_temperature=308.15,  # 35°C
            sink_flow_rate=5.0
        )
    
    @staticmethod
    def get_industrial_process_scenario() -> SimulationParameters:
        """Get industrial process waste heat scenario parameters"""
        return SimulationParameters(
            duration=86400.0,
            time_step=300.0,
            ambient_temperature=283.15,  # 10°C
            source_flow_rate=15.0,
            sink_temperature=338.15,  # 65°C
            sink_flow_rate=8.0
        )
    
    @staticmethod
    def get_data_center_scenario() -> SimulationParameters:
        """Get data center cooling scenario parameters"""
        return SimulationParameters(
            duration=86400.0,
            time_step=300.0,
            ambient_temperature=293.15,  # 20°C
            source_flow_rate=20.0,
            sink_temperature=318.15,  # 45°C
            sink_flow_rate=10.0
        )
    
    @staticmethod
    def get_district_heating_scenario() -> SimulationParameters:
        """Get district heating scenario parameters"""
        return SimulationParameters(
            duration=604800.0,  # 1 week
            time_step=1800.0,  # 30 minutes
            ambient_temperature=268.15,  # -5°C
            source_flow_rate=25.0,
            sink_temperature=348.15,  # 75°C
            sink_flow_rate=15.0
        )
    
    @staticmethod
    def get_mixed_use_scenario() -> SimulationParameters:
        """Get mixed-use development scenario parameters"""
        return SimulationParameters(
            duration=86400.0,
            time_step=300.0,
            ambient_temperature=283.15,  # 10°C
            source_flow_rate=12.0,
            sink_temperature=323.15,  # 50°C
            sink_flow_rate=7.0
        )


class AnalysisTools:
    """
    Analysis tools for simulation results.
    """
    
    @staticmethod
    def calculate_energy_balance(results: Dict) -> Dict:
        """
        Calculate energy balance for simulation results.
        
        Args:
            results: Simulation results dictionary
            
        Returns:
            Energy balance dictionary
        """
        time_series = results["time_series"]
        
        total_heat_in = np.sum(time_series["header_flow"]) * np.mean(time_series["header_temp"]) * 1005
        total_heat_out = np.sum(time_series["heat_recovery"]) * 3600  # Convert kW to kWh
        
        total_power_gen = np.sum(time_series["power_generation"]) * 3600
        total_power_cons = np.sum(time_series["power_consumption"]) * 3600
        
        return {
            "total_heat_input_mj": total_heat_in / 1000,
            "total_heat_output_mj": total_heat_out * 3.6,
            "heat_recovery_efficiency": total_heat_out * 3.6 / total_heat_in if total_heat_in > 0 else 0,
            "net_energy_mj": total_power_gen * 3.6 - total_power_cons * 3.6,
            "energy_balance_ratio": (total_heat_out * 3.6 + total_power_gen * 3.6) / total_heat_in if total_heat_in > 0 else 0
        }
    
    @staticmethod
    def calculate_economic_analysis(results: Dict,
                                  price_heat: float = 0.05,
                                  price_electricity: float = 0.15) -> Dict:
        """
        Calculate economic analysis for simulation results.
        
        Args:
            results: Simulation results dictionary
            price_heat: Average heat price in $/kWh
            price_electricity: Average electricity price in $/kWh
            
        Returns:
            Economic analysis dictionary
        """
        time_series = results["time_series"]
        
        total_heat = np.sum(time_series["heat_recovery"]) * 3.6  # MJ to kWh
        total_power_gen = np.sum(time_series["power_generation"]) * 3.6
        total_power_cons = np.sum(time_series["power_consumption"]) * 3.6
        
        heat_revenue = total_heat * price_heat
        power_revenue = total_power_gen * price_electricity
        power_cost = total_power_cons * price_electricity
        
        return {
            "heat_revenue_usd": heat_revenue,
            "power_revenue_usd": power_revenue,
            "power_cost_usd": power_cost,
            "net_revenue_usd": heat_revenue + power_revenue - power_cost,
            "simple_payback_years": 0,  # Would need capital cost data
            "levelized_cost_usd_per_mwh": (power_cost - power_revenue) / total_power_gen if total_power_gen > 0 else 0
        }
    
    @staticmethod
    def calculate_exergy_analysis(results: Dict, T0: float = 278.15) -> Dict:
        """
        Calculate detailed exergy analysis.
        
        Args:
            results: Simulation results dictionary
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Exergy analysis dictionary
        """
        time_series = results["time_series"]
        
        avg_exergy_eff = np.mean(time_series["exergy_efficiency"])
        
        # Estimate exergy destruction
        total_exergy_in = 0  # Would need detailed exergy calculations
        total_exergy_out = total_exergy_in * avg_exergy_eff / 100
        exergy_destruction = total_exergy_in - total_exergy_out
        
        return {
            "average_exergy_efficiency_percent": avg_exergy_eff,
            "total_exergy_input_mj": total_exergy_in,
            "total_exergy_output_mj": total_exergy_out,
            "total_exergy_destruction_mj": exergy_destruction,
            "exergy_destruction_rate": exergy_destruction / total_exergy_in if total_exergy_in > 0 else 0
        }
    
    @staticmethod
    def generate_report(results: Dict,
                       scenario_name: str,
                       output_path: str = "simulation_report.txt"):
        """
        Generate a comprehensive text report.
        
        Args:
            results: Simulation results dictionary
            scenario_name: Name of the scenario
            output_path: Path to save the report
        """
        summary = results["summary"]
        
        energy_balance = AnalysisTools.calculate_energy_balance(results)
        economic_analysis = AnalysisTools.calculate_economic_analysis(results)
        exergy_analysis = AnalysisTools.calculate_exergy_analysis(results)
        
        report = f"""
{'='*70}
AmirHosseinRasti Cascade - Simulation Report
{'='*70}

Scenario: {scenario_name}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*70}
SIMULATION SUMMARY
{'='*70}

Duration: {summary['duration']} seconds ({summary['duration']/3600:.1f} hours)
Time Steps: {summary['num_steps']}
Scenario Type: {summary['scenario_type']}

{'='*70}
ENERGY PERFORMANCE
{'='*70}

Total Heat Recovered: {summary['total_heat_recovered']:.2f} kWh
Total Power Generated: {summary['total_power_generated']:.2f} kWh
Total Power Consumed: {summary['total_power_consumed']:.2f} kWh
Net Power: {summary['net_power']:.2f} kWh
Average Exergy Efficiency: {summary['average_exergy_efficiency']*100:.2f}%

Energy Balance:
- Total Heat Input: {energy_balance['total_heat_input_mj']:.2f} MJ
- Total Heat Output: {energy_balance['total_heat_output_mj']:.2f} MJ
- Heat Recovery Efficiency: {energy_balance['heat_recovery_efficiency']*100:.2f}%
- Net Energy: {energy_balance['net_energy_mj']:.2f} MJ

{'='*70}
ECONOMIC ANALYSIS
{'='*70}

Heat Revenue: ${economic_analysis['heat_revenue_usd']:.2f}
Power Revenue: ${economic_analysis['power_revenue_usd']:.2f}
Power Cost: ${economic_analysis['power_cost_usd']:.2f}
Net Revenue: ${economic_analysis['net_revenue_usd']:.2f}

{'='*70}
EXERGY ANALYSIS
{'='*70}

Average Exergy Efficiency: {exergy_analysis['average_exergy_efficiency_percent']:.2f}%
Total Exergy Destruction: {exergy_analysis['total_exergy_destruction_mj']:.2f} MJ
Exergy Destruction Rate: {exergy_analysis['exergy_destruction_rate']*100:.2f}%

{'='*70}
SYSTEM STATISTICS
{'='*70}

Total Mass Processed: {summary['total_mass_processed']:.2f} kg
Control Updates: {summary['control_updates']}

{'='*70}
END OF REPORT
{'='*70}
"""
        
        with open(output_path, 'w') as f:
            f.write(report)
        
        return report
