"""
Sensitivity Analysis for the Adaptive Recovery Cascade (ARC)

Implements the three-axis sensitivity analysis described in the paper:
1. Forecast error magnitude (0x to 8x baseline noise)
2. Control horizon length (1 to 24 hours)
3. Thermal buffer capacity (50 to 1600 kWh)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt

from .thermodynamics import ThermodynamicState
from .branches import BranchA_DirectExchange, BranchB_HeatPump, BranchC_ORC
from .controller_arc import ARCMPC, ControlConstraints
from .monte_carlo import ScenarioGenerator, Season


@dataclass
class SensitivityResult:
    """
    Results from sensitivity analysis.
    
    Attributes:
        parameter: Parameter being varied
        parameter_value: Value of the parameter
        mean_value: Mean daily operating value ($/day)
        std_value: Standard deviation of value
        num_scenarios: Number of scenarios run
    """
    parameter: str
    parameter_value: float
    mean_value: float
    std_value: float
    num_scenarios: int


class SensitivityAnalysis:
    """
    Sensitivity analysis for ARC controller.
    
    From paper:
    - Forecast error: 0x to 8x baseline noise
    - Control horizon: 1 to 24 hours
    - Buffer capacity: 50 to 1600 kWh
    """
    
    def __init__(self, base_buffer_capacity: float = 400.0, base_horizon: int = 24):
        """
        Initialize sensitivity analysis.
        
        Args:
            base_buffer_capacity: Base buffer capacity (kWh)
            base_horizon: Base MPC horizon (hours)
        """
        self.base_buffer_capacity = base_buffer_capacity
        self.base_horizon = base_horizon
        self.results = []
    
    def run_forecast_error_sensitivity(self,
                                      noise_multipliers: List[float] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
                                      num_scenarios: int = 8) -> List[SensitivityResult]:
        """
        Analyze sensitivity to forecast error magnitude.
        
        From paper: Performance degrades smoothly from perfect foresight (0x)
        through baseline (1x) to 8x baseline noise.
        
        Args:
            noise_multipliers: List of noise multipliers to test
            num_scenarios: Number of scenarios per multiplier (reduced ensemble)
            
        Returns:
            List of sensitivity results
        """
        print("="*70)
        print("Sensitivity Analysis: Forecast Error")
        print("="*70)
        
        results = []
        generator = ScenarioGenerator()
        
        for noise_mult in noise_multipliers:
            values = []
            
            # Run reduced ensemble (8 scenarios = 2 seeds × 4 seasons for speed)
            for seed in range(num_scenarios):
                season = Season(seed % 3)  # Rotate through seasons
                scenario = generator.generate_scenario(season, seed)
                
                # Initialize controller with this noise multiplier
                constraints = ControlConstraints(buffer_capacity=self.base_buffer_capacity)
                branch_a = BranchA_DirectExchange(effectiveness=0.75)
                branch_b = BranchB_HeatPump(gamma_B=0.775, cop_max=7.5)
                branch_c = BranchC_ORC(gamma_C=0.40)
                mpc = ARCMPC(branch_a, branch_b, branch_c, constraints, self.base_horizon, 3600)
                
                # Run scenario
                total_value = self._run_single_scenario(scenario, mpc, noise_mult)
                values.append(total_value)
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            result = SensitivityResult(
                parameter="forecast_error",
                parameter_value=noise_mult,
                mean_value=mean_val,
                std_value=std_val,
                num_scenarios=num_scenarios
            )
            results.append(result)
            
            print(f"Noise multiplier {noise_mult}x: ${mean_val:.2f} ± ${std_val:.2f}")
        
        self.results.extend(results)
        return results
    
    def run_horizon_sensitivity(self,
                               horizons: List[int] = [1, 3, 6, 12, 18, 24],
                               num_scenarios: int = 8) -> List[SensitivityResult]:
        """
        Analyze sensitivity to control horizon length.
        
        From paper: Value rises from 1-hour horizon to plateau at 6-24 hours.
        
        Args:
            horizons: List of horizon lengths in hours to test
            num_scenarios: Number of scenarios per horizon
            
        Returns:
            List of sensitivity results
        """
        print("="*70)
        print("Sensitivity Analysis: Control Horizon")
        print("="*70)
        
        results = []
        generator = ScenarioGenerator()
        
        for horizon in horizons:
            values = []
            
            for seed in range(num_scenarios):
                season = Season(seed % 3)
                scenario = generator.generate_scenario(season, seed)
                
                # Initialize controller with this horizon
                constraints = ControlConstraints(buffer_capacity=self.base_buffer_capacity)
                branch_a = BranchA_DirectExchange(effectiveness=0.75)
                branch_b = BranchB_HeatPump(gamma_B=0.775, cop_max=7.5)
                branch_c = BranchC_ORC(gamma_C=0.40)
                mpc = ARCMPC(branch_a, branch_b, branch_c, constraints, horizon, 3600)
                
                # Run scenario
                total_value = self._run_single_scenario(scenario, mpc, 1.0)
                values.append(total_value)
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            result = SensitivityResult(
                parameter="horizon",
                parameter_value=horizon,
                mean_value=mean_val,
                std_value=std_val,
                num_scenarios=num_scenarios
            )
            results.append(result)
            
            print(f"Horizon {horizon}h: ${mean_val:.2f} ± ${std_val:.2f}")
        
        self.results.extend(results)
        return results
    
    def run_buffer_sensitivity(self,
                              buffer_capacities: List[float] = [50, 100, 200, 400, 800, 1600],
                              num_scenarios: int = 8) -> List[SensitivityResult]:
        """
        Analyze sensitivity to thermal buffer capacity.
        
        From paper: Value increases monotonically with buffer size.
        
        Args:
            buffer_capacities: List of buffer capacities in kWh to test
            num_scenarios: Number of scenarios per capacity
            
        Returns:
            List of sensitivity results
        """
        print("="*70)
        print("Sensitivity Analysis: Buffer Capacity")
        print("="*70)
        
        results = []
        generator = ScenarioGenerator()
        
        for capacity in buffer_capacities:
            values = []
            
            for seed in range(num_scenarios):
                season = Season(seed % 3)
                scenario = generator.generate_scenario(season, seed)
                
                # Initialize controller with this buffer capacity
                constraints = ControlConstraints(buffer_capacity=capacity)
                branch_a = BranchA_DirectExchange(effectiveness=0.75)
                branch_b = BranchB_HeatPump(gamma_B=0.775, cop_max=7.5)
                branch_c = BranchC_ORC(gamma_C=0.40)
                mpc = ARCMPC(branch_a, branch_b, branch_c, constraints, self.base_horizon, 3600)
                
                # Run scenario
                total_value = self._run_single_scenario(scenario, mpc, 1.0)
                values.append(total_value)
            
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            result = SensitivityResult(
                parameter="buffer_capacity",
                parameter_value=capacity,
                mean_value=mean_val,
                std_value=std_val,
                num_scenarios=num_scenarios
            )
            results.append(result)
            
            print(f"Buffer {capacity} kWh: ${mean_val:.2f} ± ${std_val:.2f}")
        
        self.results.extend(results)
        return results
    
    def _run_single_scenario(self, scenario: Dict, mpc: ARCMPC, noise_multiplier: float) -> float:
        """
        Run a single scenario and return total value.
        
        Args:
            scenario: Scenario data
            mpc: MPC controller
            noise_multiplier: Noise multiplier for forecast
            
        Returns:
            Total operating value ($/day)
        """
        total_value = 0.0
        buffer_level = 0.0
        
        for k in range(len(scenario["time"])):
            source_temp = scenario["source_temperature"][k]
            sink_temp = scenario["sink_temperature"][k]
            ambient = scenario["ambient_temperature"][k]
            demand = scenario["demand"][k]
            available_heat = scenario["available_heat"][k]
            price_elec = scenario["price_electricity"][k]
            price_heat = scenario["price_heat"][k]
            
            source_state = ThermodynamicState(temperature=source_temp, mass_flow_rate=10.0)
            sink_state = ThermodynamicState(temperature=sink_temp, mass_flow_rate=5.0)
            
            dispatch_a, dispatch_b, dispatch_c = mpc.get_control_action(
                source_state, sink_state, demand, available_heat,
                price_heat, price_elec, ambient, noise_multiplier
            )
            
            # Calculate outputs
            Q_A = dispatch_a * 0.75 * available_heat
            T_evap = source_temp - 5.0
            cop_b = mpc.branch_b.calculate_real_cop(T_evap, sink_temp)
            Q_HB = dispatch_b * available_heat * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
            W_B = dispatch_b * available_heat / (cop_b - 1) if cop_b > 1 else 0.0
            
            eta_c = mpc.branch_c.calculate_real_efficiency(source_temp, ambient)
            W_C = dispatch_c * available_heat * eta_c
            
            # Update buffer
            heat_delivered = Q_A + Q_HB
            buffer_level = buffer_level + 1.0 * (heat_delivered - demand)
            buffer_level = np.clip(buffer_level, 0.0, mpc.constraints.buffer_capacity)
            
            # Calculate value
            value_k = (
                heat_delivered * price_heat * 1.0 +
                W_C * price_elec * 1.0 -
                W_B * price_elec * 1.0
            )
            
            total_value += value_k
        
        return total_value
    
    def plot_sensitivity_results(self, save_path: str = "sensitivity_plot.png"):
        """
        Plot sensitivity analysis results.
        
        Args:
            save_path: Path to save the figure
        """
        df = pd.DataFrame([r.__dict__ for r in self.results])
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Sensitivity Analysis - Adaptive Recovery Cascade', fontsize=14, fontweight='bold')
        
        # Forecast error
        forecast_data = df[df["parameter"] == "forecast_error"]
        if len(forecast_data) > 0:
            axes[0].errorbar(forecast_data["parameter_value"], forecast_data["mean_value"],
                           yerr=forecast_data["std_value"], fmt='o-', capsize=5)
            axes[0].set_xlabel('Noise Multiplier (× baseline)')
            axes[0].set_ylabel('Mean Daily Value ($/day)')
            axes[0].set_title('Forecast Error')
            axes[0].grid(True, alpha=0.3)
            axes[0].set_xscale('log')
        
        # Horizon
        horizon_data = df[df["parameter"] == "horizon"]
        if len(horizon_data) > 0:
            axes[1].errorbar(horizon_data["parameter_value"], horizon_data["mean_value"],
                           yerr=horizon_data["std_value"], fmt='o-', capsize=5)
            axes[1].set_xlabel('Control Horizon (hours)')
            axes[1].set_ylabel('Mean Daily Value ($/day)')
            axes[1].set_title('Control Horizon')
            axes[1].grid(True, alpha=0.3)
        
        # Buffer capacity
        buffer_data = df[df["parameter"] == "buffer_capacity"]
        if len(buffer_data) > 0:
            axes[2].errorbar(buffer_data["parameter_value"], buffer_data["mean_value"],
                           yerr=buffer_data["std_value"], fmt='o-', capsize=5)
            axes[2].set_xlabel('Buffer Capacity (kWh)')
            axes[2].set_ylabel('Mean Daily Value ($/day)')
            axes[2].set_title('Buffer Capacity')
            axes[2].grid(True, alpha=0.3)
            axes[2].set_xscale('log')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Sensitivity plot saved to {save_path}")
        
        return fig
    
    def export_results(self, filename: str = "sensitivity_results.csv"):
        """
        Export sensitivity results to CSV.
        
        Args:
            filename: Output filename
        """
        df = pd.DataFrame([r.__dict__ for r in self.results])
        df.to_csv(filename, index=False)
        print(f"Sensitivity results exported to {filename}")


def run_sensitivity_analysis():
    """
    Main function to run full sensitivity analysis.
    """
    print("="*70)
    print("Adaptive Recovery Cascade - Sensitivity Analysis")
    print("="*70)
    print()
    
    analysis = SensitivityAnalysis(base_buffer_capacity=400.0, base_horizon=24)
    
    # Run all three sensitivity analyses
    forecast_results = analysis.run_forecast_error_sensitivity()
    print()
    horizon_results = analysis.run_horizon_sensitivity()
    print()
    buffer_results = analysis.run_buffer_sensitivity()
    print()
    
    # Plot and export
    analysis.plot_sensitivity_results("sensitivity_analysis.png")
    analysis.export_results("sensitivity_results.csv")
    
    print("="*70)
    print("Sensitivity Analysis Complete!")
    print("="*70)
    
    return analysis


if __name__ == "__main__":
    run_sensitivity_analysis()
