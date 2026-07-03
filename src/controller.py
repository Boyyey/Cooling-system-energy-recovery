"""
Exergy-Costed Model Predictive Controller for the AmirHosseinRasti Cascade

This module implements the real-time routing controller that optimizes
dispatch fractions among the three branches based on forecast conditions,
sink demand, and price signals using a receding-horizon optimization.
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


class OptimizationMethod(Enum):
    """Optimization method enumeration"""
    LINEAR_PROGRAMMING = "LP"
    QUADRATIC_PROGRAMMING = "QP"
    GENETIC_ALGORITHM = "GA"
    PARTICLE_SWARM = "PSO"


@dataclass
class ForecastData:
    """
    Forecast data for the prediction horizon.
    
    Attributes:
        time_steps: Array of time steps
        source_temperature: Forecasted source temperatures (K)
        sink_temperature: Forecasted sink temperatures (K)
        sink_demand: Forecasted sink demand (0-1)
        price_heat: Forecasted heat prices ($/kWh)
        price_electricity: Forecasted electricity prices ($/kWh)
        ambient_temperature: Forecasted ambient temperatures (K)
    """
    time_steps: np.ndarray
    source_temperature: np.ndarray
    sink_temperature: np.ndarray
    sink_demand: np.ndarray
    price_heat: np.ndarray
    price_electricity: np.ndarray
    ambient_temperature: np.ndarray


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
        min_sink_temp: Minimum acceptable sink temperature (K)
        max_sink_temp: Maximum acceptable sink temperature (K)
    """
    max_flow_rate: float = 10.0
    min_flow_rate: float = 0.0
    valve_ramp_rate: float = 0.2
    branch_a_max: float = 1.0
    branch_b_max: float = 1.0
    branch_c_max: float = 1.0
    min_sink_temp: float = 293.15
    max_sink_temp: float = 353.15


@dataclass
class ControlSolution:
    """
    Solution from the optimization problem.
    
    Attributes:
        dispatch_a: Dispatch fraction to Branch A over horizon
        dispatch_b: Dispatch fraction to Branch B over horizon
        dispatch_c: Dispatch fraction to Branch C over horizon
        objective_value: Optimal objective function value
        total_cost: Total cost over horizon
        total_revenue: Total revenue over horizon
        solver_status: Status of the solver
        computation_time: Computation time in seconds
    """
    dispatch_a: np.ndarray
    dispatch_b: np.ndarray
    dispatch_c: np.ndarray
    objective_value: float
    total_cost: float
    total_revenue: float
    solver_status: str
    computation_time: float


class ForecastLayer:
    """
    Forecasting and pricing layer for the MPC.
    
    Generates forecasts for source conditions, sink demand, and prices
    over the prediction horizon using historical data patterns and
    external signals.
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
        
        # Historical data storage
        self.historical_source_temp = []
        self.historical_sink_temp = []
        self.historical_prices = []
        
        # Seasonal patterns
        self.daily_pattern = self._generate_daily_pattern()
        self.weekly_pattern = self._generate_weekly_pattern()
    
    def _generate_daily_pattern(self) -> np.ndarray:
        """Generate typical daily temperature pattern"""
        hours = np.linspace(0, 24, 24)
        # Peak at 3 PM, minimum at 4 AM
        pattern = 5.0 * np.sin(2 * np.pi * (hours - 9) / 24) + 2.0
        return pattern
    
    def _generate_weekly_pattern(self) -> np.ndarray:
        """Generate typical weekly demand pattern"""
        days = np.linspace(0, 7, 7)
        # Higher demand on weekdays
        pattern = 0.3 * np.sin(2 * np.pi * (days - 2) / 7) + 0.7
        return pattern
    
    def generate_forecast(self,
                          current_source_temp: float,
                          current_sink_temp: float,
                          current_price_heat: float,
                          current_price_elec: float,
                          current_demand: float = 0.5) -> ForecastData:
        """
        Generate forecast over prediction horizon.
        
        Args:
            current_source_temp: Current source temperature (K)
            current_sink_temp: Current sink temperature (K)
            current_price_heat: Current heat price ($/kWh)
            current_price_elec: Current electricity price ($/kWh)
            current_demand: Current sink demand (0-1)
            
        Returns:
            ForecastData object with forecasts
        """
        time_steps = np.arange(self.horizon) * self.time_step
        
        # Generate temperature forecasts with daily pattern
        source_temp_forecast = []
        sink_temp_forecast = []
        
        for i in range(self.horizon):
            hour_of_day = (i * self.time_step / 3600) % 24
            day_of_week = (i * self.time_step / 86400) % 7
            
            # Apply daily pattern
            temp_variation = self.daily_pattern[int(hour_of_day)] if hour_of_day < 24 else 0
            
            source_temp = current_source_temp + temp_variation
            sink_temp = current_sink_temp + temp_variation * 0.5
            
            source_temp_forecast.append(source_temp)
            sink_temp_forecast.append(sink_temp)
        
        # Generate price forecasts (electricity typically peaks in afternoon)
        price_elec_forecast = []
        price_heat_forecast = []
        
        for i in range(self.horizon):
            hour_of_day = (i * self.time_step / 3600) % 24
            
            # Electricity price pattern (peak 2-6 PM)
            if 14 <= hour_of_day < 18:
                price_multiplier = 2.0
            elif 18 <= hour_of_day < 22:
                price_multiplier = 1.5
            else:
                price_multiplier = 1.0
            
            price_elec = current_price_elec * price_multiplier
            price_heat = current_price_heat  # Heat price more stable
            
            price_elec_forecast.append(price_elec)
            price_heat_forecast.append(price_heat)
        
        # Generate demand forecast
        demand_forecast = []
        for i in range(self.horizon):
            day_of_week = int((i * self.time_step / 86400) % 7)
            hour_of_day = (i * self.time_step / 3600) % 24
            
            # Higher demand during day and weekdays
            daily_factor = 0.5 + 0.5 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
            weekly_factor = self.weekly_pattern[day_of_week] if day_of_week < 7 else 0.7
            
            demand = current_demand * daily_factor * weekly_factor
            demand_forecast.append(max(0.0, min(1.0, demand)))
        
        # Ambient temperature (follows source with offset)
        ambient_forecast = [t - 10.0 for t in source_temp_forecast]
        
        return ForecastData(
            time_steps=time_steps,
            source_temperature=np.array(source_temp_forecast),
            sink_temperature=np.array(sink_temp_forecast),
            sink_demand=np.array(demand_forecast),
            price_heat=np.array(price_heat_forecast),
            price_electricity=np.array(price_elec_forecast),
            ambient_temperature=np.array(ambient_forecast)
        )
    
    def update_historical_data(self,
                               source_temp: float,
                               sink_temp: float,
                               price_heat: float,
                               price_elec: float):
        """
        Update historical data for improved forecasting.
        
        Args:
            source_temp: Source temperature (K)
            sink_temp: Sink temperature (K)
            price_heat: Heat price ($/kWh)
            price_elec: Electricity price ($/kWh)
        """
        self.historical_source_temp.append(source_temp)
        self.historical_sink_temp.append(sink_temp)
        self.historical_prices.append((price_heat, price_elec))
        
        # Keep only last 1000 data points
        if len(self.historical_source_temp) > 1000:
            self.historical_source_temp.pop(0)
            self.historical_sink_temp.pop(0)
            self.historical_prices.pop(0)


class ExergyCostedMPC:
    """
    Exergy-Costed Model Predictive Controller for the ARC system.
    
    Solves the optimization problem:
    
    max Σ [p_heat(k)(Q_A(k) + Q_B(k)) + p_elec(k)W_C(k) - p_elec(k)W_B(k)]
    
    subject to branch models, capacity limits, and constraints.
    """
    
    def __init__(self,
                 branch_a: BranchA_DirectExchange,
                 branch_b: BranchB_HeatPump,
                 branch_c: BranchC_ORC,
                 constraints: ControlConstraints,
                 horizon: int = 24,
                 time_step: int = 3600,
                 optimization_method: OptimizationMethod = OptimizationMethod.LINEAR_PROGRAMMING):
        """
        Initialize the MPC controller.
        
        Args:
            branch_a: Branch A instance
            branch_b: Branch B instance
            branch_c: Branch C instance
            constraints: Control constraints
            horizon: Prediction horizon in steps
            time_step: Time step in seconds
            optimization_method: Optimization method to use
        """
        self.branch_a = branch_a
        self.branch_b = branch_b
        self.branch_c = branch_c
        self.constraints = constraints
        self.horizon = horizon
        self.time_step = time_step
        self.optimization_method = optimization_method
        
        self.exergy_calc = ExergyCalculator()
        self.forecast_layer = ForecastLayer(horizon, time_step)
        
        # Previous dispatch for ramp rate constraints
        self.prev_dispatch_a = 0.0
        self.prev_dispatch_b = 0.0
        self.prev_dispatch_c = 0.0
        
        # Performance history
        self.performance_history = []
    
    def calculate_objective(self,
                            dispatch_a: np.ndarray,
                            dispatch_b: np.ndarray,
                            dispatch_c: np.ndarray,
                            forecast: ForecastData,
                            source_state: ThermodynamicState,
                            sink_state: ThermodynamicState) -> float:
        """
        Calculate objective function value.
        
        Args:
            dispatch_a: Dispatch fractions to Branch A over horizon
            dispatch_b: Dispatch fractions to Branch B over horizon
            dispatch_c: Dispatch fractions to Branch C over horizon
            forecast: Forecast data
            source_state: Source stream state
            sink_state: Sink stream state
            
        Returns:
            Objective function value (negative for minimization)
        """
        total_value = 0.0
        
        for k in range(self.horizon):
            # Update states with forecast
            source_state_k = ThermodynamicState(
                temperature=forecast.source_temperature[k],
                mass_flow_rate=source_state.mass_flow_rate,
                specific_heat=source_state.specific_heat,
                pressure=source_state.pressure
            )
            
            sink_state_k = ThermodynamicState(
                temperature=forecast.sink_temperature[k],
                mass_flow_rate=sink_state.mass_flow_rate,
                specific_heat=sink_state.specific_heat,
                pressure=sink_state.pressure
            )
            
            # Calculate branch performances
            perf_a = self.branch_a.calculate_performance(
                source_state_k, sink_state_k, dispatch_a[k], forecast.ambient_temperature[k]
            )
            perf_b = self.branch_b.calculate_performance(
                source_state_k, forecast.sink_temperature[k], dispatch_b[k], forecast.ambient_temperature[k]
            )
            perf_c = self.branch_c.calculate_performance(
                source_state_k, forecast.ambient_temperature[k], dispatch_c[k], forecast.ambient_temperature[k]
            )
            
            # Calculate economic value
            value_k = (
                forecast.price_heat[k] * (perf_a.heat_transfer_rate + perf_b.heat_transfer_rate) / 1000.0 +
                forecast.price_electricity[k] * perf_c.power_output / 1000.0 -
                forecast.price_electricity[k] * perf_b.power_input / 1000.0
            )
            
            # Scale by demand
            value_k *= forecast.sink_demand[k]
            
            total_value += value_k
        
        return -total_value  # Negative for minimization
    
    def solve_optimization(self,
                           forecast: ForecastData,
                           source_state: ThermodynamicState,
                           sink_state: ThermodynamicState,
                           T0: float = 278.15) -> ControlSolution:
        """
        Solve the optimization problem.
        
        Args:
            forecast: Forecast data over horizon
            source_state: Current source state
            sink_state: Current sink state
            T0: Dead-state temperature in Kelvin
            
        Returns:
            ControlSolution with optimal dispatch fractions
        """
        import time
        start_time = time.time()
        
        # Decision variables: [x_A[0], x_A[1], ..., x_B[0], x_B[1], ..., x_C[0], x_C[1], ...]
        n_vars = 3 * self.horizon
        
        # Bounds: 0 <= x <= 1
        bounds = [(0.0, 1.0) for _ in range(n_vars)]
        
        # Initial guess (equal split)
        x0 = np.ones(n_vars) / 3.0
        
        # Constraints
        constraints = []
        
        # Sum constraint: x_A + x_B + x_C <= 1 for each time step
        for k in range(self.horizon):
            def sum_constraint(x, k=k):
                idx_a = k
                idx_b = self.horizon + k
                idx_c = 2 * self.horizon + k
                return 1.0 - (x[idx_a] + x[idx_b] + x[idx_c])
            
            constraints.append({
                'type': 'ineq',
                'fun': sum_constraint
            })
        
        # Ramp rate constraints
        for k in range(1, self.horizon):
            def ramp_constraint_a(x, k=k):
                idx_a = k
                idx_a_prev = k - 1
                return self.constraints.valve_ramp_rate - abs(x[idx_a] - x[idx_a_prev])
            
            def ramp_constraint_b(x, k=k):
                idx_b = self.horizon + k
                idx_b_prev = self.horizon + k - 1
                return self.constraints.valve_ramp_rate - abs(x[idx_b] - x[idx_b_prev])
            
            def ramp_constraint_c(x, k=k):
                idx_c = 2 * self.horizon + k
                idx_c_prev = 2 * self.horizon + k - 1
                return self.constraints.valve_ramp_rate - abs(x[idx_c] - x[idx_c_prev])
            
            constraints.append({'type': 'ineq', 'fun': ramp_constraint_a})
            constraints.append({'type': 'ineq', 'fun': ramp_constraint_b})
            constraints.append({'type': 'ineq', 'fun': ramp_constraint_c})
        
        # Branch-specific maximum constraints
        for k in range(self.horizon):
            def max_a_constraint(x, k=k):
                idx_a = k
                return self.constraints.branch_a_max - x[idx_a]
            
            def max_b_constraint(x, k=k):
                idx_b = self.horizon + k
                return self.constraints.branch_b_max - x[idx_b]
            
            def max_c_constraint(x, k=k):
                idx_c = 2 * self.horizon + k
                return self.constraints.branch_c_max - x[idx_c]
            
            constraints.append({'type': 'ineq', 'fun': max_a_constraint})
            constraints.append({'type': 'ineq', 'fun': max_b_constraint})
            constraints.append({'type': 'ineq', 'fun': max_c_constraint})
        
        # Objective function
        def objective(x):
            dispatch_a = x[:self.horizon]
            dispatch_b = x[self.horizon:2*self.horizon]
            dispatch_c = x[2*self.horizon:]
            
            return self.calculate_objective(
                dispatch_a, dispatch_b, dispatch_c,
                forecast, source_state, sink_state
            )
        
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
        dispatch_c = result.x[2*self.horizon:]
        
        # Calculate costs and revenues
        total_cost = 0.0
        total_revenue = 0.0
        
        for k in range(self.horizon):
            source_state_k = ThermodynamicState(
                temperature=forecast.source_temperature[k],
                mass_flow_rate=source_state.mass_flow_rate,
                specific_heat=source_state.specific_heat
            )
            
            perf_b = self.branch_b.calculate_performance(
                source_state_k, forecast.sink_temperature[k], dispatch_b[k], T0
            )
            perf_c = self.branch_c.calculate_performance(
                source_state_k, T0, dispatch_c[k], T0
            )
            
            total_cost += perf_b.power_input * forecast.price_electricity[k] / 1000.0
            total_revenue += (
                (self.branch_a.calculate_performance(
                    source_state_k, sink_state, dispatch_a[k], T0
                ).heat_transfer_rate +
                 perf_b.heat_transfer_rate) * forecast.price_heat[k] / 1000.0 +
                perf_c.power_output * forecast.price_electricity[k] / 1000.0
            )
        
        computation_time = time.time() - start_time
        
        # Update previous dispatch
        self.prev_dispatch_a = dispatch_a[0]
        self.prev_dispatch_b = dispatch_b[0]
        self.prev_dispatch_c = dispatch_c[0]
        
        return ControlSolution(
            dispatch_a=dispatch_a,
            dispatch_b=dispatch_b,
            dispatch_c=dispatch_c,
            objective_value=-result.fun,
            total_cost=total_cost,
            total_revenue=total_revenue,
            solver_status=solver_status,
            computation_time=computation_time
        )
    
    def get_control_action(self,
                           source_state: ThermodynamicState,
                           sink_state: ThermodynamicState,
                           current_price_heat: float,
                           current_price_electricity: float,
                           current_demand: float = 0.5) -> Tuple[float, float, float]:
        """
        Get current control action (first step of optimal solution).
        
        Args:
            source_state: Current source state
            sink_state: Current sink state
            current_price_heat: Current heat price ($/kWh)
            current_price_electricity: Current electricity price ($/kWh)
            current_demand: Current sink demand (0-1)
            
        Returns:
            Tuple of (dispatch_a, dispatch_b, dispatch_c) for current step
        """
        # Generate forecast
        forecast = self.forecast_layer.generate_forecast(
            source_state.temperature,
            sink_state.temperature,
            current_price_heat,
            current_price_electricity,
            current_demand
        )
        
        # Solve optimization
        solution = self.solve_optimization(
            forecast, source_state, sink_state
        )
        
        # Return first step
        return solution.dispatch_a[0], solution.dispatch_b[0], solution.dispatch_c[0]


class RoutingController:
    """
    High-level routing controller that coordinates the MPC with
    the physical valve network and branch operations.
    """
    
    def __init__(self,
                 mpc: ExergyCostedMPC,
                 update_interval: int = 300):
        """
        Initialize routing controller.
        
        Args:
            mpc: MPC instance
            update_interval: Control update interval in seconds
        """
        self.mpc = mpc
        self.update_interval = update_interval
        
        # Current state
        self.current_dispatch = {"A": 0.0, "B": 0.0, "C": 0.0}
        self.current_performance = {
            "A": BranchPerformance(),
            "B": BranchPerformance(),
            "C": BranchPerformance()
        }
        
        # Statistics
        self.total_energy_recovered = 0.0
        self.total_cost_savings = 0.0
        self.control_updates = 0
    
    def update_control(self,
                       source_state: ThermodynamicState,
                       sink_state: ThermodynamicState,
                       price_heat: float,
                       price_electricity: float,
                       demand: float = 0.5) -> Dict[str, float]:
        """
        Update control action.
        
        Args:
            source_state: Current source state
            sink_state: Current sink state
            price_heat: Heat price ($/kWh)
            price_electricity: Electricity price ($/kWh)
            demand: Sink demand (0-1)
            
        Returns:
            Dictionary with new dispatch fractions
        """
        # Get optimal control from MPC
        dispatch_a, dispatch_b, dispatch_c = self.mpc.get_control_action(
            source_state, sink_state, price_heat, price_electricity, demand
        )
        
        # Update current dispatch
        self.current_dispatch["A"] = dispatch_a
        self.current_dispatch["B"] = dispatch_b
        self.current_dispatch["C"] = dispatch_c
        
        # Calculate performances
        T0 = self.mpc.forecast_layer.ambient_temperature[0] if len(self.mpc.forecast_layer.ambient_temperature) > 0 else 278.15
        
        self.current_performance["A"] = self.mpc.branch_a.calculate_performance(
            source_state, sink_state, dispatch_a, T0
        )
        self.current_performance["B"] = self.mpc.branch_b.calculate_performance(
            source_state, sink_state.temperature, dispatch_b, T0
        )
        self.current_performance["C"] = self.mpc.branch_c.calculate_performance(
            source_state, T0, dispatch_c, T0
        )
        
        # Update statistics
        total_heat = (self.current_performance["A"].heat_transfer_rate +
                     self.current_performance["B"].heat_transfer_rate)
        total_power = self.current_performance["C"].power_output
        total_power_input = self.current_performance["B"].power_input
        
        self.total_energy_recovered += (total_heat + total_power) * self.update_interval / 3600.0
        self.total_cost_savings += (
            total_heat * price_heat / 1000.0 +
            total_power * price_electricity / 1000.0 -
            total_power_input * price_electricity / 1000.0
        ) * self.update_interval / 3600.0
        
        self.control_updates += 1
        
        return self.current_dispatch
    
    def get_system_performance(self) -> Dict:
        """
        Get current system performance summary.
        
        Returns:
            Dictionary with performance metrics
        """
        total_heat = (self.current_performance["A"].heat_transfer_rate +
                     self.current_performance["B"].heat_transfer_rate)
        total_power = self.current_performance["C"].power_output
        total_power_input = self.current_performance["B"].power_input
        
        total_exergy_in = (self.current_performance["A"].exergy_in +
                          self.current_performance["B"].exergy_in +
                          self.current_performance["C"].exergy_in)
        total_exergy_out = (self.current_performance["A"].exergy_out +
                           self.current_performance["B"].exergy_out +
                           self.current_performance["C"].exergy_out)
        
        return {
            "dispatch": self.current_dispatch,
            "heat_recovery_rate": total_heat,
            "power_generation_rate": total_power,
            "power_consumption_rate": total_power_input,
            "net_power": total_power - total_power_input,
            "exergy_efficiency": total_exergy_out / total_exergy_in if total_exergy_in > 0 else 0.0,
            "total_energy_recovered": self.total_energy_recovered,
            "total_cost_savings": self.total_cost_savings,
            "control_updates": self.control_updates
        }
    
    def reset_statistics(self):
        """Reset performance statistics"""
        self.total_energy_recovered = 0.0
        self.total_cost_savings = 0.0
        self.control_updates = 0
