"""
Exergy-Costed Model Predictive Controller for the Adaptive Recovery Cascade (ARC)

This module implements the receding-horizon linear program controller as described
in the paper, including buffer dynamics and backup/shortfall variable.

Paper formulation:
max Σ [p_heat(j)(D(j)-sf(j)) + p_elec(j)W_C(j) - p_elec(j)W_B(j)]
subject to:
- Branch models (linearized)
- Buffer balance: S(j) = S(j-1) + Δt(Q_A(j) + Q_H,B(j) - D(j) + sf(j))
- 0 ≤ S(j) ≤ S_max
- x_A + x_B + x_C ≤ 1
- Slew-rate limits: |x_i(j) - x_i(j-1)| ≤ 0.35
- sf(j) ≥ 0 (backup/shortfall variable)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import Enum
import scipy.optimize as opt

from .thermodynamics import ThermodynamicState, ExergyCalculator
from .branches import (
    BranchA_DirectExchange,
    BranchB_HeatPump,
    BranchC_ORC,
    BranchPerformance
)


@dataclass
class ForecastData:
    """
    Forecast data for the prediction horizon.
    
    Attributes:
        time_steps: Array of time steps
        source_temperature: Forecasted source temperatures (K)
        sink_temperature: Forecasted sink temperatures (K)
        sink_demand: Forecasted sink demand (kW)
        price_heat: Forecasted heat prices ($/kWh)
        price_electricity: Forecasted electricity prices ($/kWh)
        ambient_temperature: Forecasted ambient temperatures (K)
        available_heat: Forecasted available waste heat rate (kW)
    """
    time_steps: np.ndarray
    source_temperature: np.ndarray
    sink_temperature: np.ndarray
    sink_demand: np.ndarray
    price_heat: np.ndarray
    price_electricity: np.ndarray
    ambient_temperature: np.ndarray
    available_heat: np.ndarray


@dataclass
class ControlConstraints:
    """
    Physical constraints for the control system.
    
    Attributes:
        max_flow_rate: Maximum total flow rate (kg/s)
        min_flow_rate: Minimum total flow rate (kg/s)
        valve_ramp_rate: Maximum valve position change per step (0-1)
        branch_a_max: Maximum dispatch to Branch A (0-1)
        branch_b_max: Maximum dispatch to Branch B (0-1)
        branch_c_max: Maximum dispatch to Branch C (0-1)
        buffer_capacity: Thermal buffer capacity (kWh)
        slew_rate_limit: Slew rate limit for valve transitions (0.35 from paper)
    """
    max_flow_rate: float = 10.0
    min_flow_rate: float = 0.0
    valve_ramp_rate: float = 0.35
    branch_a_max: float = 1.0
    branch_b_max: float = 1.0
    branch_c_max: float = 1.0
    buffer_capacity: float = 400.0  # kWh
    slew_rate_limit: float = 0.35


@dataclass
class ControlSolution:
    """
    Solution from the optimization problem.
    
    Attributes:
        dispatch_a: Dispatch fraction to Branch A over horizon
        dispatch_b: Dispatch fraction to Branch B over horizon
        dispatch_c: Dispatch fraction to Branch C over horizon
        shortfall: Backup/shortfall variable over horizon
        buffer_level: Buffer level over horizon
        objective_value: Optimal objective function value
        total_cost: Total cost over horizon
        total_revenue: Total revenue over horizon
        solver_status: Status of the solver
        computation_time: Computation time in seconds
    """
    dispatch_a: np.ndarray
    dispatch_b: np.ndarray
    dispatch_c: np.ndarray
    shortfall: np.ndarray
    buffer_level: np.ndarray
    objective_value: float
    total_cost: float
    total_revenue: float
    solver_status: str
    computation_time: float


class ForecastLayer:
    """
    Forecasting and pricing layer for the ARC MPC.
    
    Generates forecasts for source conditions, sink demand, and prices
    over the prediction horizon with realistic noise levels.
    """
    
    def __init__(self, horizon: int = 24, time_step: int = 3600):
        """
        Initialize forecast layer.
        
        Args:
            horizon: Prediction horizon in steps
            time_step: Time step in seconds
        """
        self.horizon = horizon
        self.time_step = time_step
        
        # Noise levels from paper (baseline 1x)
        self.noise_temp = 0.08      # 8% on temperature
        self.noise_demand = 0.15    # 15% on demand and available heat
        self.noise_price = 0.10     # 10% on price
    
    def generate_forecast(self,
                          current_source_temp: float,
                          current_sink_temp: float,
                          current_demand: float,
                          current_available_heat: float,
                          current_price_heat: float,
                          current_price_elec: float,
                          current_ambient: float = 288.15,
                          noise_multiplier: float = 1.0) -> ForecastData:
        """
        Generate forecast over prediction horizon with noise.
        
        Args:
            current_source_temp: Current source temperature (K)
            current_sink_temp: Current sink temperature (K)
            current_demand: Current sink demand (kW)
            current_available_heat: Current available heat rate (kW)
            current_price_heat: Current heat price ($/kWh)
            current_price_elec: Current electricity price ($/kWh)
            current_ambient: Current ambient temperature (K)
            noise_multiplier: Multiplier for noise levels (for sensitivity analysis)
            
        Returns:
            ForecastData object with forecasts
        """
        time_steps = np.arange(self.horizon) * self.time_step
        
        # Generate forecasts with noise
        np.random.seed(42)  # For reproducibility
        
        source_temp_forecast = []
        sink_temp_forecast = []
        demand_forecast = []
        available_heat_forecast = []
        price_elec_forecast = []
        price_heat_forecast = []
        ambient_forecast = []
        
        for i in range(self.horizon):
            # Add multiplicative noise
            temp_noise = 1.0 + np.random.normal(0, self.noise_temp * noise_multiplier)
            demand_noise = 1.0 + np.random.normal(0, self.noise_demand * noise_multiplier)
            price_noise = 1.0 + np.random.normal(0, self.noise_price * noise_multiplier)
            
            source_temp = current_source_temp * temp_noise
            sink_temp = current_sink_temp * temp_noise
            demand = current_demand * demand_noise
            available_heat = current_available_heat * demand_noise
            price_elec = current_price_elec * price_noise
            price_heat = current_price_heat * price_noise
            ambient = current_ambient * temp_noise
            
            source_temp_forecast.append(source_temp)
            sink_temp_forecast.append(sink_temp)
            demand_forecast.append(max(0.0, demand))
            available_heat_forecast.append(max(0.0, available_heat))
            price_elec_forecast.append(max(0.0, price_elec))
            price_heat_forecast.append(max(0.0, price_heat))
            ambient_forecast.append(ambient)
        
        return ForecastData(
            time_steps=time_steps,
            source_temperature=np.array(source_temp_forecast),
            sink_temperature=np.array(sink_temp_forecast),
            sink_demand=np.array(demand_forecast),
            price_heat=np.array(price_heat_forecast),
            price_electricity=np.array(price_elec_forecast),
            ambient_temperature=np.array(ambient_forecast),
            available_heat=np.array(available_heat_forecast)
        )


class ARCMPC:
    """
    Adaptive Recovery Cascade Model Predictive Controller.
    
    Implements the linear program from the paper:
    max Σ [p_heat(j)(D(j)-sf(j)) + p_elec(j)W_C(j) - p_elec(j)W_B(j)]
    
    with buffer dynamics and backup/shortfall variable.
    """
    
    def __init__(self,
                 branch_a: BranchA_DirectExchange,
                 branch_b: BranchB_HeatPump,
                 branch_c: BranchC_ORC,
                 constraints: ControlConstraints,
                 horizon: int = 24,
                 time_step: int = 3600):
        """
        Initialize the ARC MPC controller.
        
        Args:
            branch_a: Branch A instance
            branch_b: Branch B instance
            branch_c: Branch C instance
            constraints: Control constraints
            horizon: Prediction horizon in steps
            time_step: Time step in seconds
        """
        self.branch_a = branch_a
        self.branch_b = branch_b
        self.branch_c = branch_c
        self.constraints = constraints
        self.horizon = horizon
        self.time_step = time_step
        
        self.exergy_calc = ExergyCalculator()
        self.forecast_layer = ForecastLayer(horizon, time_step)
        
        # Previous dispatch for ramp rate constraints
        self.prev_dispatch_a = 0.0
        self.prev_dispatch_b = 0.0
        self.prev_dispatch_c = 0.0
        
        # Buffer state
        self.current_buffer_level = 0.0  # kWh
        
        # Performance history
        self.performance_history = []
    
    def calculate_branch_outputs(self,
                                 dispatch_a: float,
                                 dispatch_b: float,
                                 dispatch_c: float,
                                 source_temp: float,
                                 sink_temp: float,
                                 T0: float,
                                 available_heat: float) -> Tuple[float, float, float]:
        """
        Calculate branch outputs (heat and power) for given dispatch fractions.
        
        Using paper's linearized branch models:
        - Q_A = x_A * ε_A * Q_avail
        - Q_H,B = x_B * Q_avail * COP_B/(COP_B-1)
        - W_B = x_B * Q_avail/(COP_B-1)
        - W_C = x_C * Q_avail * η_C
        
        Args:
            dispatch_a: Dispatch fraction to Branch A
            dispatch_b: Dispatch fraction to Branch B
            dispatch_c: Dispatch fraction to Branch C
            source_temp: Source temperature (K)
            sink_temp: Sink temperature (K)
            T0: Dead-state temperature (K)
            available_heat: Available waste heat rate (kW)
            
        Returns:
            Tuple of (Q_A, Q_H,B, W_C, W_B) in kW
        """
        # Branch A: Direct exchange
        Q_A = dispatch_a * self.branch_a.effectiveness * available_heat
        
        # Branch B: Heat pump
        # Calculate COP at current conditions
        T_evap = source_temp - 5.0  # 5K approach
        cop_b = self.branch_b.calculate_real_cop(T_evap, sink_temp)
        Q_HB = dispatch_b * available_heat * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
        W_B = dispatch_b * available_heat / (cop_b - 1) if cop_b > 1 else 0.0
        
        # Branch C: ORC
        eta_c = self.branch_c.calculate_real_efficiency(source_temp, T0)
        W_C = dispatch_c * available_heat * eta_c
        
        return Q_A, Q_HB, W_C, W_B
    
    def solve_optimization(self,
                           forecast: ForecastData,
                           current_buffer_level: float,
                           T0: float = 288.15,
                           noise_multiplier: float = 1.0) -> ControlSolution:
        """
        Solve the linear program optimization.
        
        Args:
            forecast: Forecast data over horizon
            current_buffer_level: Current buffer level (kWh)
            T0: Dead-state temperature in Kelvin
            noise_multiplier: Noise multiplier for forecast
            
        Returns:
            ControlSolution with optimal dispatch fractions
        """
        import time
        start_time = time.time()
        
        # Decision variables: [x_A, x_B, x_C, sf for each time step]
        n_vars = 4 * self.horizon
        
        # Bounds: 0 <= x <= 1, sf >= 0
        bounds = [(0.0, 1.0) for _ in range(3 * self.horizon)] + [(0.0, None) for _ in range(self.horizon)]
        
        # Initial guess (equal split, no shortfall)
        x0 = np.zeros(n_vars)
        x0[:3*self.horizon] = 1.0 / 3.0
        
        # Constraints
        constraints = []
        
        # Sum constraint: x_A + x_B + x_C <= 1 for each time step
        for k in range(self.horizon):
            def sum_constraint(x, k=k):
                idx_a = k
                idx_b = self.horizon + k
                idx_c = 2 * self.horizon + k
                return 1.0 - (x[idx_a] + x[idx_b] + x[idx_c])
            
            constraints.append({'type': 'ineq', 'fun': sum_constraint})
        
        # Slew rate constraints (0.35 from paper)
        for k in range(1, self.horizon):
            def slew_constraint_a(x, k=k):
                idx_a = k
                idx_a_prev = k - 1
                return self.constraints.slew_rate_limit - abs(x[idx_a] - x[idx_a_prev])
            
            def slew_constraint_b(x, k=k):
                idx_b = self.horizon + k
                idx_b_prev = self.horizon + k - 1
                return self.constraints.slew_rate_limit - abs(x[idx_b] - x[idx_b_prev])
            
            def slew_constraint_c(x, k=k):
                idx_c = 2 * self.horizon + k
                idx_c_prev = 2 * self.horizon + k - 1
                return self.constraints.slew_rate_limit - abs(x[idx_c] - x[idx_c_prev])
            
            constraints.append({'type': 'ineq', 'fun': slew_constraint_a})
            constraints.append({'type': 'ineq', 'fun': slew_constraint_b})
            constraints.append({'type': 'ineq', 'fun': slew_constraint_c})
        
        # Buffer balance constraints: 0 <= S(j) <= S_max
        buffer_levels = []
        S_prev = current_buffer_level
        
        for k in range(self.horizon):
            def buffer_constraint_lower(x, k=k, S_prev=S_prev):
                idx_a = k
                idx_b = self.horizon + k
                idx_c = 2 * self.horizon + k
                idx_sf = 3 * self.horizon + k
                
                # Calculate branch outputs
                Q_A = x[idx_a] * self.branch_a.effectiveness * forecast.available_heat[k]
                T_evap = forecast.source_temperature[k] - 5.0
                cop_b = self.branch_b.calculate_real_cop(T_evap, forecast.sink_temperature[k])
                Q_HB = x[idx_b] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
                
                # Buffer balance
                S_k = S_prev + self.time_step / 3600.0 * (Q_A + Q_HB - forecast.sink_demand[k] + x[idx_sf])
                return S_k  # Must be >= 0
            
            def buffer_constraint_upper(x, k=k, S_prev=S_prev):
                idx_a = k
                idx_b = self.horizon + k
                idx_c = 2 * self.horizon + k
                idx_sf = 3 * self.horizon + k
                
                Q_A = x[idx_a] * self.branch_a.effectiveness * forecast.available_heat[k]
                T_evap = forecast.source_temperature[k] - 5.0
                cop_b = self.branch_b.calculate_real_cop(T_evap, forecast.sink_temperature[k])
                Q_HB = x[idx_b] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
                
                S_k = S_prev + self.time_step / 3600.0 * (Q_A + Q_HB - forecast.sink_demand[k] + x[idx_sf])
                return self.constraints.buffer_capacity - S_k
            
            constraints.append({'type': 'ineq', 'fun': buffer_constraint_lower})
            constraints.append({'type': 'ineq', 'fun': buffer_constraint_upper})
            
            # Update S_prev for next step
            S_prev = S_prev + self.time_step / 3600.0 * (
                x0[idx_a] * self.branch_a.effectiveness * forecast.available_heat[k] +
                x0[self.horizon + k] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0 -
                forecast.sink_demand[k] + x0[3 * self.horizon + k]
            )
        
        # Objective function (negative for minimization)
        def objective(x):
            total_value = 0.0
            
            for k in range(self.horizon):
                idx_a = k
                idx_b = self.horizon + k
                idx_c = 2 * self.horizon + k
                idx_sf = 3 * self.horizon + k
                
                # Calculate branch outputs
                Q_A = x[idx_a] * self.branch_a.effectiveness * forecast.available_heat[k]
                T_evap = forecast.source_temperature[k] - 5.0
                cop_b = self.branch_b.calculate_real_cop(T_evap, forecast.sink_temperature[k])
                Q_HB = x[idx_b] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
                W_B = x[idx_b] * forecast.available_heat[k] / (cop_b - 1) if cop_b > 1 else 0.0
                
                eta_c = self.branch_c.calculate_real_efficiency(forecast.source_temperature[k], T0)
                W_C = x[idx_c] * forecast.available_heat[k] * eta_c
                
                # Economic value (from paper)
                value_k = (
                    forecast.price_heat[k] * (forecast.sink_demand[k] - x[idx_sf]) +
                    forecast.price_electricity[k] * W_C -
                    forecast.price_electricity[k] * W_B
                )
                
                total_value += value_k
            
            return -total_value  # Negative for minimization
        
        # Solve optimization
        try:
            result = opt.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-6}
            )
            
            solver_status = "success" if result.success else "failed"
            
        except Exception as e:
            # Fallback to simple heuristic if optimization fails
            solver_status = f"failed: {str(e)}"
            result = type('obj', (object,), {
                'x': x0,
                'success': False,
                'fun': objective(x0)
            })()
        
        # Extract solution
        dispatch_a = result.x[:self.horizon]
        dispatch_b = result.x[self.horizon:2*self.horizon]
        dispatch_c = result.x[2*self.horizon:3*self.horizon]
        shortfall = result.x[3*self.horizon:]
        
        # Calculate buffer levels
        buffer_levels = []
        S = current_buffer_level
        for k in range(self.horizon):
            Q_A = dispatch_a[k] * self.branch_a.effectiveness * forecast.available_heat[k]
            T_evap = forecast.source_temperature[k] - 5.0
            cop_b = self.branch_b.calculate_real_cop(T_evap, forecast.sink_temperature[k])
            Q_HB = dispatch_b[k] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
            
            S = S + self.time_step / 3600.0 * (Q_A + Q_HB - forecast.sink_demand[k] + shortfall[k])
            S = np.clip(S, 0.0, self.constraints.buffer_capacity)
            buffer_levels.append(S)
        
        # Calculate costs and revenues
        total_cost = 0.0
        total_revenue = 0.0
        
        for k in range(self.horizon):
            Q_A = dispatch_a[k] * self.branch_a.effectiveness * forecast.available_heat[k]
            T_evap = forecast.source_temperature[k] - 5.0
            cop_b = self.branch_b.calculate_real_cop(T_evap, forecast.sink_temperature[k])
            Q_HB = dispatch_b[k] * forecast.available_heat[k] * cop_b / (cop_b - 1) if cop_b > 1 else 0.0
            W_B = dispatch_b[k] * forecast.available_heat[k] / (cop_b - 1) if cop_b > 1 else 0.0
            
            eta_c = self.branch_c.calculate_real_efficiency(forecast.source_temperature[k], T0)
            W_C = dispatch_c[k] * forecast.available_heat[k] * eta_c
            
            total_cost += W_B * forecast.price_electricity[k] * self.time_step / 3600.0
            total_revenue += (
                (Q_A + Q_HB) * forecast.price_heat[k] * self.time_step / 3600.0 +
                W_C * forecast.price_electricity[k] * self.time_step / 3600.0
            )
        
        computation_time = time.time() - start_time
        
        # Update previous dispatch
        self.prev_dispatch_a = dispatch_a[0]
        self.prev_dispatch_b = dispatch_b[0]
        self.prev_dispatch_c = dispatch_c[0]
        self.current_buffer_level = buffer_levels[0]
        
        return ControlSolution(
            dispatch_a=dispatch_a,
            dispatch_b=dispatch_b,
            dispatch_c=dispatch_c,
            shortfall=shortfall,
            buffer_level=np.array(buffer_levels),
            objective_value=-result.fun,
            total_cost=total_cost,
            total_revenue=total_revenue,
            solver_status=solver_status,
            computation_time=computation_time
        )
    
    def get_control_action(self,
                           source_state: ThermodynamicState,
                           sink_state: ThermodynamicState,
                           current_demand: float,
                           current_available_heat: float,
                           current_price_heat: float,
                           current_price_electricity: float,
                           current_ambient: float = 288.15,
                           noise_multiplier: float = 1.0) -> Tuple[float, float, float]:
        """
        Get current control action (first step of optimal solution).
        
        Args:
            source_state: Current source state
            sink_state: Current sink state
            current_demand: Current sink demand (kW)
            current_available_heat: Current available heat rate (kW)
            current_price_heat: Current heat price ($/kWh)
            current_price_electricity: Current electricity price ($/kWh)
            current_ambient: Current ambient temperature (K)
            noise_multiplier: Noise multiplier for forecast
            
        Returns:
            Tuple of (dispatch_a, dispatch_b, dispatch_c) for current step
        """
        # Generate forecast
        forecast = self.forecast_layer.generate_forecast(
            source_state.temperature,
            sink_state.temperature,
            current_demand,
            current_available_heat,
            current_price_heat,
            current_price_electricity,
            current_ambient,
            noise_multiplier
        )
        
        # Solve optimization
        solution = self.solve_optimization(
            forecast, self.current_buffer_level, current_ambient, noise_multiplier
        )
        
        # Return first step
        return solution.dispatch_a[0], solution.dispatch_b[0], solution.dispatch_c[0]


class HeuristicController:
    """
    Rule-based heuristic baseline controller.
    
    Mimics a reasonable human operator:
    - Use Branch A whenever feasible
    - Otherwise use Branch B if buffer is low or electricity is cheap
    - Otherwise export via Branch C once buffer is nearly full
    """
    
    def __init__(self,
                 branch_a: BranchA_DirectExchange,
                 branch_b: BranchB_HeatPump,
                 branch_c: BranchC_ORC,
                 buffer_capacity: float = 400.0):
        """
        Initialize heuristic controller.
        
        Args:
            branch_a: Branch A instance
            branch_b: Branch B instance
            branch_c: Branch C instance
            buffer_capacity: Thermal buffer capacity (kWh)
        """
        self.branch_a = branch_a
        self.branch_b = branch_b
        self.branch_c = branch_c
        self.buffer_capacity = buffer_capacity
        
        self.current_buffer_level = 0.0
        self.pinch_delta = 5.0  # K
    
    def get_control_action(self,
                           source_temp: float,
                           sink_temp: float,
                           buffer_level: float,
                           price_electricity: float,
                           price_heat: float = 0.02,
                           T0: float = 288.15) -> Tuple[float, float, float]:
        """
        Get control action using heuristic rules.
        
        Args:
            source_temp: Source temperature (K)
            sink_temp: Sink temperature (K)
            buffer_level: Current buffer level (kWh)
            price_electricity: Electricity price ($/kWh)
            price_heat: Heat price ($/kWh)
            T0: Dead-state temperature (K)
            
        Returns:
            Tuple of (dispatch_a, dispatch_b, dispatch_c)
        """
        # Rule 1: Use Branch A if source temp is high enough
        if source_temp >= sink_temp + self.pinch_delta:
            return 1.0, 0.0, 0.0
        
        # Rule 2: Use Branch B if buffer is low or electricity is cheap
        buffer_fraction = buffer_level / self.buffer_capacity
        price_threshold = 0.12  # $/kWh
        
        if buffer_fraction < 0.5 or price_electricity < price_threshold:
            return 0.0, 1.0, 0.0
        
        # Rule 3: Use Branch C if buffer is nearly full and electricity is valuable
        if buffer_fraction > 0.8 and price_electricity > price_threshold:
            return 0.0, 0.0, 1.0
        
        # Default: Use Branch B
        return 0.0, 1.0, 0.0
