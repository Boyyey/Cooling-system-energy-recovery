"""
Monte Carlo Simulation for the Adaptive Recovery Cascade (ARC)

Implements the 30-scenario ensemble simulation described in the paper:
- 3 seasonal regimes (Winter, Summer, Shoulder)
- 10 independent random seeds per season
- 2025-2026 U.S. EIA price anchoring
- Synthetic scenario generation with realistic noise
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
import json
from datetime import datetime

from .thermodynamics import ThermodynamicState
from .branches import (
    BranchA_DirectExchange,
    BranchB_HeatPump,
    BranchC_ORC
)
from .controller_arc import (
    ARCMPC,
    HeuristicController,
    ControlConstraints,
    ForecastData
)


class Season(Enum):
    """Seasonal regimes"""
    WINTER = "winter"
    SUMMER = "summer"
    SHOULDER = "shoulder"


@dataclass
class SeasonalParameters:
    """
    Parameters for each seasonal regime.
    
    From paper:
    - Winter: Low source temps, high demand, low ambient
    - Summer: High source temps, moderate demand, high ambient
    - Shoulder: Moderate source temps, moderate demand, moderate ambient
    """
    source_temp_band: Tuple[float, float]  # K
    ambient_temp: float  # K
    demand_level: float  # 0-1
    source_temp_mean: float  # K
    source_temp_std: float  # K


# Seasonal parameters from paper (representative values)
SEASONAL_CONFIG = {
    Season.WINTER: SeasonalParameters(
        source_temp_band=(288.15, 308.15),  # 15-35°C
        ambient_temp=278.15,  # 5°C
        demand_level=0.8,
        source_temp_mean=298.15,  # 25°C
        source_temp_std=5.0
    ),
    Season.SUMMER: SeasonalParameters(
        source_temp_band=(308.15, 333.15),  # 35-60°C
        ambient_temp=298.15,  # 25°C
        demand_level=0.5,
        source_temp_mean=320.15,  # 47°C
        source_temp_std=8.0
    ),
    Season.SHOULDER: SeasonalParameters(
        source_temp_band=(298.15, 318.15),  # 25-45°C
        ambient_temp=288.15,  # 15°C
        demand_level=0.6,
        source_temp_mean=308.15,  # 35°C
        source_temp_std=6.0
    )
}


# 2025-2026 U.S. EIA price anchoring (from paper)
PRICE_CONFIG = {
    "electricity": {
        "base": 0.085,  # $/kWh (8.5 cents)
        "peak": 0.145,  # $/kWh (14.5 cents) during 16:00-21:00
        "shoulder": 0.11,  # $/kWh (11 cents)
        "off_peak": 0.085  # $/kWh (8.5 cents)
    },
    "heat": {
        "base": 0.02  # $/kWh (2 cents) - from natural gas price at 85% boiler efficiency
    }
}


@dataclass
class ScenarioResult:
    """
    Results from a single scenario simulation.
    
    Attributes:
        season: Season type
        seed: Random seed
        controller_type: Type of controller (ARC, Heuristic, A-only, B-only, C-only)
        total_value: Total operating value ($/day)
        heat_recovered: Total heat recovered (kWh/day)
        power_generated: Total power generated (kWh/day)
        power_consumed: Total power consumed (kWh/day)
        dispatch_a: Average dispatch to Branch A
        dispatch_b: Average dispatch to Branch B
        dispatch_c: Average dispatch to Branch C
        buffer_utilization: Average buffer utilization
        second_law_violations: Number of Second-Law violations
    """
    season: str
    seed: int
    controller_type: str
    total_value: float
    heat_recovered: float
    power_generated: float
    power_consumed: float
    dispatch_a: float
    dispatch_b: float
    dispatch_c: float
    buffer_utilization: float
    second_law_violations: int


class ScenarioGenerator:
    """
    Generates synthetic scenarios for Monte Carlo simulation.
    
    From paper:
    - Source temperature, available heat, demand, and ambient follow
      stylized two-hump diurnal occupancy shape with Gaussian noise
    - Electricity price follows three-tier TOU schedule
    - Heat price is stable (natural-gas based)
    """
    
    def __init__(self, duration: float = 86400.0, time_step: int = 3600):
        """
        Initialize scenario generator.
        
        Args:
            duration: Simulation duration in seconds (24 hours)
            time_step: Time step in seconds (1 hour)
        """
        self.duration = duration
        self.time_step = time_step
        self.num_steps = int(duration / time_step)
        self.time_array = np.arange(self.num_steps) * time_step
    
    def generate_diurnal_profile(self,
                                 base_value: float,
                                 amplitude: float = 0.3,
                                 peak_times: List[float] = [9, 17]) -> np.ndarray:
        """
        Generate two-hump diurnal occupancy profile.
        
        Args:
            base_value: Base value
            amplitude: Amplitude of variation
            peak_times: Peak times in hours
            
        Returns:
            Profile array
        """
        hours = self.time_array / 3600.0
        profile = np.zeros(self.num_steps)
        
        for peak in peak_times:
            profile += amplitude * np.exp(-((hours - peak) ** 2) / (2 * 4 ** 2))
        
        profile += base_value
        return profile
    
    def generate_price_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate electricity and heat price profiles.
        
        Electricity: Three-tier TOU (peak 16:00-21:00)
        Heat: Stable
        
        Returns:
            Tuple of (electricity_price, heat_price) arrays
        """
        hours = self.time_array / 3600.0
        
        price_elec = np.zeros(self.num_steps)
        for i, hour in enumerate(hours):
            if 16 <= hour < 21:
                price_elec[i] = PRICE_CONFIG["electricity"]["peak"]
            elif 14 <= hour < 16 or 21 <= hour < 23:
                price_elec[i] = PRICE_CONFIG["electricity"]["shoulder"]
            else:
                price_elec[i] = PRICE_CONFIG["electricity"]["off_peak"]
        
        price_heat = np.full(self.num_steps, PRICE_CONFIG["heat"]["base"])
        
        return price_elec, price_heat
    
    def generate_scenario(self,
                         season: Season,
                         seed: int) -> Dict:
        """
        Generate a complete scenario.
        
        Args:
            season: Season type
            seed: Random seed
            
        Returns:
            Dictionary with scenario data
        """
        np.random.seed(seed)
        
        config = SEASONAL_CONFIG[season]
        
        # Generate diurnal profiles
        source_temp_profile = self.generate_diurnal_profile(
            config.source_temp_mean,
            amplitude=config.source_temp_std
        )
        
        demand_profile = self.generate_diurnal_profile(
            config.demand_level,
            amplitude=0.2
        )
        
        available_heat_profile = self.generate_diurnal_profile(
            50.0,  # Base 50 kW
            amplitude=20.0
        )
        
        # Add Gaussian noise
        source_temp_profile += np.random.normal(0, 2.0, self.num_steps)
        demand_profile += np.random.normal(0, 0.05, self.num_steps)
        available_heat_profile += np.random.normal(0, 5.0, self.num_steps)
        
        # Ensure physical bounds
        source_temp_profile = np.clip(source_temp_profile, config.source_temp_band[0], config.source_temp_band[1])
        demand_profile = np.clip(demand_profile, 0.0, 1.0)
        available_heat_profile = np.clip(available_heat_profile, 0.0, None)
        
        # Generate prices
        price_elec, price_heat = self.generate_price_profile()
        
        # Ambient temperature (constant per season)
        ambient_profile = np.full(self.num_steps, config.ambient_temp)
        
        # Sink temperature (42°C low-grade process/preheat sink from paper)
        sink_temp_profile = np.full(self.num_steps, 315.15)  # 42°C
        
        return {
            "season": season.value,
            "seed": seed,
            "time": self.time_array,
            "source_temperature": source_temp_profile,
            "sink_temperature": sink_temp_profile,
            "ambient_temperature": ambient_profile,
            "demand": demand_profile * 100.0,  # Scale to kW
            "available_heat": available_heat_profile,
            "price_electricity": price_elec,
            "price_heat": price_heat
        }


class MonteCarloSimulation:
    """
    Monte Carlo simulation engine for the ARC system.
    
    Runs 30 scenarios (10 seeds × 3 seasons) for each controller type
    and compares performance.
    """
    
    def __init__(self,
                 buffer_capacity: float = 400.0,
                 horizon: int = 24,
                 time_step: int = 3600):
        """
        Initialize Monte Carlo simulation.
        
        Args:
            buffer_capacity: Thermal buffer capacity (kWh)
            horizon: MPC horizon in steps
            time_step: Time step in seconds
        """
        self.buffer_capacity = buffer_capacity
        self.horizon = horizon
        self.time_step = time_step
        
        # Initialize branches with paper calibration constants
        self.branch_a = BranchA_DirectExchange(effectiveness=0.75)
        self.branch_b = BranchB_HeatPump(gamma_B=0.775, cop_max=7.5)
        self.branch_c = BranchC_ORC(gamma_C=0.40)
        
        # Initialize controllers
        constraints = ControlConstraints(buffer_capacity=buffer_capacity, slew_rate_limit=0.35)
        self.arc_mpc = ARCMPC(self.branch_a, self.branch_b, self.branch_c, constraints, horizon, time_step)
        self.heuristic = HeuristicController(self.branch_a, self.branch_b, self.branch_c, buffer_capacity)
        
        # Results storage
        self.results = []
    
    def run_scenario(self,
                     scenario: Dict,
                     controller_type: str = "ARC") -> ScenarioResult:
        """
        Run a single scenario with specified controller.
        
        Args:
            scenario: Scenario data dictionary
            controller_type: Type of controller to use
            
        Returns:
            ScenarioResult object
        """
        total_value = 0.0
        total_heat = 0.0
        total_power_gen = 0.0
        total_power_cons = 0.0
        
        dispatch_a_history = []
        dispatch_b_history = []
        dispatch_c_history = []
        buffer_history = []
        
        second_law_violations = 0
        
        # Reset buffer
        buffer_level = 0.0
        
        for k in range(len(scenario["time"])):
            # Get current conditions
            source_temp = scenario["source_temperature"][k]
            sink_temp = scenario["sink_temperature"][k]
            ambient = scenario["ambient_temperature"][k]
            demand = scenario["demand"][k]
            available_heat = scenario["available_heat"][k]
            price_elec = scenario["price_electricity"][k]
            price_heat = scenario["price_heat"][k]
            
            # Get control action
            if controller_type == "ARC":
                source_state = ThermodynamicState(temperature=source_temp, mass_flow_rate=10.0)
                sink_state = ThermodynamicState(temperature=sink_temp, mass_flow_rate=5.0)
                
                dispatch_a, dispatch_b, dispatch_c = self.arc_mpc.get_control_action(
                    source_state, sink_state, demand, available_heat,
                    price_heat, price_elec, ambient
                )
            elif controller_type == "Heuristic":
                dispatch_a, dispatch_b, dispatch_c = self.heuristic.get_control_action(
                    source_temp, sink_temp, buffer_level, price_elec, price_heat, ambient
                )
            elif controller_type == "A-only":
                dispatch_a, dispatch_b, dispatch_c = 1.0, 0.0, 0.0
            elif controller_type == "B-only":
                dispatch_a, dispatch_b, dispatch_c = 0.0, 1.0, 0.0
            elif controller_type == "C-only":
                dispatch_a, dispatch_b, dispatch_c = 0.0, 0.0, 1.0
            else:
                raise ValueError(f"Unknown controller type: {controller_type}")
            
            # Calculate branch outputs
            Q_A = dispatch_a * self.branch_a.effectiveness * available_heat
            T_evap = source_temp - 5.0
            cop_b = self.branch_b.calculate_real_cop(T_evap, sink_temp)
            Q_HB = dispatch_b * available_heat * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
            W_B = dispatch_b * available_heat / (cop_b - 1) if cop_b > 1 else 0.0
            
            eta_c = self.branch_c.calculate_real_efficiency(source_temp, ambient)
            W_C = dispatch_c * available_heat * eta_c
            
            # Check Second-Law bounds
            carnot_cop = sink_temp / (sink_temp - T_evap) if T_evap > 0 else float('inf')
            if cop_b > carnot_cop and cop_b > 0:
                second_law_violations += 1
            
            carnot_eff = 1.0 - ambient / source_temp if source_temp > 0 else 0.0
            if eta_c > carnot_eff and eta_c > 0:
                second_law_violations += 1
            
            # Update buffer
            heat_delivered = Q_A + Q_HB
            buffer_level = buffer_level + self.time_step / 3600.0 * (heat_delivered - demand)
            buffer_level = np.clip(buffer_level, 0.0, self.buffer_capacity)
            
            # Calculate value
            value_k = (
                heat_delivered * price_heat * self.time_step / 3600.0 +
                W_C * price_elec * self.time_step / 3600.0 -
                W_B * price_elec * self.time_step / 3600.0
            )
            
            total_value += value_k
            total_heat += heat_delivered * self.time_step / 3600.0
            total_power_gen += W_C * self.time_step / 3600.0
            total_power_cons += W_B * self.time_step / 3600.0
            
            # Record history
            dispatch_a_history.append(dispatch_a)
            dispatch_b_history.append(dispatch_b)
            dispatch_c_history.append(dispatch_c)
            buffer_history.append(buffer_level)
        
        return ScenarioResult(
            season=scenario["season"],
            seed=scenario["seed"],
            controller_type=controller_type,
            total_value=total_value,
            heat_recovered=total_heat,
            power_generated=total_power_gen,
            power_consumed=total_power_cons,
            dispatch_a=np.mean(dispatch_a_history),
            dispatch_b=np.mean(dispatch_b_history),
            dispatch_c=np.mean(dispatch_c_history),
            buffer_utilization=np.mean(buffer_history) / self.buffer_capacity,
            second_law_violations=second_law_violations
        )
    
    def run_ensemble(self) -> List[ScenarioResult]:
        """
        Run the full 30-scenario ensemble.
        
        Returns:
            List of all scenario results
        """
        generator = ScenarioGenerator()
        
        # Run all scenarios
        for season in Season:
            for seed in range(10):
                scenario = generator.generate_scenario(season, seed)
                
                # Run with each controller type
                for controller_type in ["ARC", "Heuristic", "A-only", "B-only", "C-only"]:
                    result = self.run_scenario(scenario, controller_type)
                    self.results.append(result)
                    print(f"Completed: {season.value} seed {seed} {controller_type} - Value: ${result.total_value:.2f}")
        
        return self.results
    
    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics by season and controller type.
        
        Returns:
            Dictionary with summary statistics
        """
        df = pd.DataFrame([r.__dict__ for r in self.results])
        
        summary = {}
        for season in Season.value:
            for controller in ["ARC", "Heuristic", "A-only", "B-only", "C-only"]:
                mask = (df["season"] == season) & (df["controller_type"] == controller)
                subset = df[mask]
                
                if len(subset) > 0:
                    key = f"{season}_{controller}"
                    summary[key] = {
                        "mean_value": subset["total_value"].mean(),
                        "std_value": subset["total_value"].std(),
                        "mean_heat": subset["heat_recovered"].mean(),
                        "mean_power": subset["power_generated"].mean(),
                        "mean_dispatch_a": subset["dispatch_a"].mean(),
                        "mean_dispatch_b": subset["dispatch_b"].mean(),
                        "mean_dispatch_c": subset["dispatch_c"].mean(),
                        "second_law_violations": subset["second_law_violations"].sum()
                    }
        
        return summary
    
    def export_results(self, filename: str):
        """
        Export results to CSV.
        
        Args:
            filename: Output filename
        """
        df = pd.DataFrame([r.__dict__ for r in self.results])
        df.to_csv(filename, index=False)
        print(f"Results exported to {filename}")


def run_monte_carlo():
    """
    Main function to run the Monte Carlo simulation.
    """
    print("="*70)
    print("Adaptive Recovery Cascade - Monte Carlo Simulation")
    print("="*70)
    print()
    print("Running 30 scenarios (10 seeds × 3 seasons)")
    print("Controller types: ARC, Heuristic, A-only, B-only, C-only")
    print()
    
    # Run simulation
    sim = MonteCarloSimulation(buffer_capacity=400.0, horizon=24, time_step=3600)
    results = sim.run_ensemble()
    
    # Get summary
    summary = sim.get_summary_statistics()
    
    print()
    print("="*70)
    print("Summary Statistics (Mean Daily Value $/day)")
    print("="*70)
    print()
    print(f"{'Season':<12} {'A-only':<12} {'B-only':<12} {'C-only':<12} {'Heuristic':<12} {'ARC':<12}")
    print("-" * 70)
    
    for season in Season.value:
        row = [season]
        for controller in ["A-only", "B-only", "C-only", "Heuristic", "ARC"]:
            key = f"{season}_{controller}"
            value = summary[key]["mean_value"] if key in summary else 0.0
            row.append(f"{value:.2f}")
        print(" ".join(f"{x:<12}" for x in row))
    
    print()
    
    # Calculate improvements
    arc_winter = summary["winter_ARC"]["mean_value"]
    best_fixed_winter = max(
        summary["winter_A-only"]["mean_value"],
        summary["winter_B-only"]["mean_value"],
        summary["winter_C-only"]["mean_value"]
    )
    improvement_winter = (arc_winter - best_fixed_winter) / best_fixed_winter * 100
    
    arc_all = summary["winter_ARC"]["mean_value"] + summary["summer_ARC"]["mean_value"] + summary["shoulder_ARC"]["mean_value"]
    best_fixed_all = max(
        summary["winter_A-only"]["mean_value"] + summary["summer_A-only"]["mean_value"] + summary["shoulder_A-only"]["mean_value"],
        summary["winter_B-only"]["mean_value"] + summary["summer_B-only"]["mean_value"] + summary["shoulder_B-only"]["mean_value"],
        summary["winter_C-only"]["mean_value"] + summary["summer_C-only"]["mean_value"] + summary["shoulder_C-only"]["mean_value"]
    )
    improvement_all = (arc_all - best_fixed_all) / best_fixed_all * 100
    
    heuristic_all = summary["winter_Heuristic"]["mean_value"] + summary["summer_Heuristic"]["mean_value"] + summary["shoulder_Heuristic"]["mean_value"]
    improvement_heuristic = (arc_all - heuristic_all) / heuristic_all * 100
    
    print(f"ARC improvement over best fixed pathway: {improvement_all:.1f}%")
    print(f"ARC improvement over heuristic: {improvement_heuristic:.1f}%")
    print()
    
    # Export results
    sim.export_results("monte_carlo_results.csv")
    
    print("="*70)
    print("Simulation Complete!")
    print("="*70)
    
    return sim, results


if __name__ == "__main__":
    run_monte_carlo()
