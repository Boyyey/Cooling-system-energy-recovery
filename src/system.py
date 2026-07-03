"""
System-Level Implementation of the AmirHosseinRasti Cascade

This module implements the complete ARC system including the waste-heat header,
multi-port valve network, and integration of all three branches.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime

from .thermodynamics import ThermodynamicState, ExergyCalculator
from .branches import (
    BranchA_DirectExchange,
    BranchB_HeatPump,
    BranchC_ORC,
    BranchPerformance,
    BranchType
)
from .controller import (
    ExergyCostedMPC,
    RoutingController,
    ControlConstraints,
    ForecastData
)


class ValveState(Enum):
    """Valve position states"""
    CLOSED = 0.0
    OPEN = 1.0
    PARTIAL = 0.5


@dataclass
class ValvePosition:
    """
    Represents the position of a valve in the network.
    
    Attributes:
        branch: Branch this valve controls
        position: Current position (0-1, 0=closed, 1=fully open)
        target_position: Target position for control
        ramp_rate: Maximum rate of change per second
        last_update: Timestamp of last update
    """
    branch: BranchType
    position: float = 0.0
    target_position: float = 0.0
    ramp_rate: float = 0.1  # 1/second
    last_update: Optional[datetime] = None
    
    def update(self, dt: float) -> float:
        """
        Update valve position towards target with ramp rate limit.
        
        Args:
            dt: Time step in seconds
            
        Returns:
            New position
        """
        if self.last_update is None:
            self.last_update = datetime.now()
            return self.position
        
        max_change = self.ramp_rate * dt
        desired_change = self.target_position - self.position
        
        actual_change = np.clip(desired_change, -max_change, max_change)
        self.position = np.clip(self.position + actual_change, 0.0, 1.0)
        self.last_update = datetime.now()
        
        return self.position
    
    def set_target(self, target: float):
        """Set target position"""
        self.target_position = np.clip(target, 0.0, 1.0)


class WasteHeatHeader:
    """
    Combined waste-heat header that aggregates heat from multiple sources.
    
    The header combines building exhaust air and industrial condenser coolant
    into a single stream for distribution to the recovery branches.
    """
    
    def __init__(self,
                 max_flow_rate: float = 20.0,
                 header_volume: float = 5.0):
        """
        Initialize waste-heat header.
        
        Args:
            max_flow_rate: Maximum total flow rate in kg/s
            header_volume: Header volume in m³
        """
        self.max_flow_rate = max_flow_rate
        self.header_volume = header_volume
        
        # Source streams
        self.sources = {
            "exhaust_air": {"flow": 0.0, "temperature": 293.15, "cp": 1005.0},
            "condenser_coolant": {"flow": 0.0, "temperature": 308.15, "cp": 4184.0}
        }
        
        # Header state
        self.current_state = ThermodynamicState(
            temperature=293.15,
            mass_flow_rate=0.0,
            specific_heat=1005.0
        )
        
        # Statistics
        self.total_heat_input = 0.0
        self.total_mass_processed = 0.0
    
    def add_source(self,
                   source_name: str,
                   flow_rate: float,
                   temperature: float,
                   specific_heat: float = 1005.0):
        """
        Add or update a source stream.
        
        Args:
            source_name: Name of the source
            flow_rate: Flow rate in kg/s
            temperature: Temperature in Kelvin
            specific_heat: Specific heat in J/(kg·K)
        """
        if source_name not in self.sources:
            self.sources[source_name] = {
                "flow": 0.0,
                "temperature": 293.15,
                "cp": specific_heat
            }
        
        self.sources[source_name]["flow"] = flow_rate
        self.sources[source_name]["temperature"] = temperature
        self.sources[source_name]["cp"] = specific_heat
    
    def mix_streams(self) -> ThermodynamicState:
        """
        Mix all source streams to create combined header stream.
        
        Returns:
            Combined thermodynamic state
        """
        total_flow = 0.0
        total_enthalpy_flow = 0.0
        weighted_cp = 0.0
        
        for source in self.sources.values():
            flow = source["flow"]
            temp = source["temperature"]
            cp = source["cp"]
            
            if flow > 0:
                total_flow += flow
                total_enthalpy_flow += flow * cp * temp
                weighted_cp += flow * cp
        
        if total_flow > 0:
            combined_temp = total_enthalpy_flow / (weighted_cp if weighted_cp > 0 else total_flow)
            combined_cp = weighted_cp / total_flow
        else:
            combined_temp = 293.15
            combined_cp = 1005.0
        
        # Limit to max flow rate
        actual_flow = min(total_flow, self.max_flow_rate)
        
        self.current_state = ThermodynamicState(
            temperature=combined_temp,
            mass_flow_rate=actual_flow,
            specific_heat=combined_cp
        )
        
        # Update statistics
        self.total_heat_input += total_enthalpy_flow
        self.total_mass_processed += actual_flow
        
        return self.current_state
    
    def get_available_exergy(self, T0: float = 278.15) -> float:
        """
        Calculate available exergy in header.
        
        Args:
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Available exergy rate in Watts
        """
        exergy_calc = ExergyCalculator(T0)
        return exergy_calc.sensible_flow_exergy(self.current_state)
    
    def reset_statistics(self):
        """Reset header statistics"""
        self.total_heat_input = 0.0
        self.total_mass_processed = 0.0


class MultiPortValve:
    """
    Multi-port routing valve network for the ARC system.
    
    This valve network distributes the waste-heat stream among the three
    branches based on control signals from the routing controller.
    """
    
    def __init__(self,
                 max_flow_rate: float = 20.0,
                 ramp_rate: float = 0.1):
        """
        Initialize multi-port valve network.
        
        Args:
            max_flow_rate: Maximum flow rate in kg/s
            ramp_rate: Valve ramp rate (1/second)
        """
        self.max_flow_rate = max_flow_rate
        self.ramp_rate = ramp_rate
        
        # Valve positions for each branch
        self.valves = {
            BranchType.DIRECT_EXCHANGE: ValvePosition(BranchType.DIRECT_EXCHANGE, ramp_rate=ramp_rate),
            BranchType.HEAT_PUMP: ValvePosition(BranchType.HEAT_PUMP, ramp_rate=ramp_rate),
            BranchType.ORC: ValvePosition(BranchType.ORC, ramp_rate=ramp_rate)
        }
        
        # Bypass valve (for waste heat rejection)
        self.bypass_valve = ValvePosition(BranchType.DIRECT_EXCHANGE, ramp_rate=ramp_rate)
        
        # Current flow distribution
        self.flow_distribution = {
            BranchType.DIRECT_EXCHANGE: 0.0,
            BranchType.HEAT_PUMP: 0.0,
            BranchType.ORC: 0.0,
            "bypass": 0.0
        }
        
        # Valve dynamics
        self.pressure_drop = {branch: 0.0 for branch in self.valves.keys()}
        self.last_update = datetime.now()
    
    def set_dispatch_fractions(self,
                               dispatch_a: float,
                               dispatch_b: float,
                               dispatch_c: float,
                               bypass: float = 0.0):
        """
        Set target dispatch fractions for all valves.
        
        Args:
            dispatch_a: Target fraction for Branch A (0-1)
            dispatch_b: Target fraction for Branch B (0-1)
            dispatch_c: Target fraction for Branch C (0-1)
            bypass: Target fraction for bypass (0-1)
        """
        # Normalize to ensure sum <= 1
        total = dispatch_a + dispatch_b + dispatch_c + bypass
        if total > 1.0:
            scale = 1.0 / total
            dispatch_a *= scale
            dispatch_b *= scale
            dispatch_c *= scale
            bypass *= scale
        
        self.valves[BranchType.DIRECT_EXCHANGE].set_target(dispatch_a)
        self.valves[BranchType.HEAT_PUMP].set_target(dispatch_b)
        self.valves[BranchType.ORC].set_target(dispatch_c)
        self.bypass_valve.set_target(bypass)
    
    def update_valves(self, dt: float) -> Dict[BranchType, float]:
        """
        Update all valve positions.
        
        Args:
            dt: Time step in seconds
            
        Returns:
            Dictionary of current valve positions
        """
        positions = {}
        for branch, valve in self.valves.items():
            positions[branch] = valve.update(dt)
        
        self.bypass_valve.update(dt)
        
        return positions
    
    def distribute_flow(self, inlet_flow: float) -> Dict[BranchType, float]:
        """
        Distribute inlet flow among branches based on valve positions.
        
        Args:
            inlet_flow: Total inlet flow rate in kg/s
            
        Returns:
            Dictionary of flow rates to each branch
        """
        positions = self.update_valves(1.0)  # Assume 1 second time step
        
        distribution = {}
        for branch, position in positions.items():
            distribution[branch] = inlet_flow * position
        
        distribution["bypass"] = inlet_flow * self.bypass_valve.position
        
        self.flow_distribution = distribution
        return distribution
    
    def get_pressure_drops(self, flow_rates: Dict[BranchType, float]) -> Dict[BranchType, float]:
        """
        Calculate pressure drops across each valve.
        
        Simplified model: ΔP = K * (Q/Q_max)²
        
        Args:
            flow_rates: Flow rates to each branch
            
        Returns:
            Dictionary of pressure drops in Pascals
        """
        K = 50000.0  # Pressure loss coefficient
        
        drops = {}
        for branch, flow in flow_rates.items():
            if isinstance(branch, BranchType):
                normalized_flow = flow / (self.max_flow_rate / 3.0)
                drops[branch] = K * normalized_flow**2
        
        self.pressure_drop = drops
        return drops
    
    def get_valve_positions(self) -> Dict[BranchType, float]:
        """Get current valve positions"""
        return {branch: valve.position for branch, valve in self.valves.items()}
    
    def emergency_shutdown(self):
        """Emergency shutdown - close all valves"""
        for valve in self.valves.values():
            valve.set_target(0.0)
        self.bypass_valve.set_target(1.0)  # Open bypass


class ARCCascade:
    """
    Complete AmirHosseinRasti Cascade system implementation.
    
    This class integrates all components of the ARC system:
    - Waste-heat header
    - Multi-port valve network
    - Three recovery branches
    - Routing controller with MPC
    """
    
    def __init__(self,
                 header_max_flow: float = 20.0,
                 valve_ramp_rate: float = 0.1,
                 mpc_horizon: int = 24,
                 mpc_time_step: int = 3600):
        """
        Initialize the complete ARC system.
        
        Args:
            header_max_flow: Maximum header flow rate in kg/s
            valve_ramp_rate: Valve ramp rate (1/second)
            mpc_horizon: MPC prediction horizon in steps
            mpc_time_step: MPC time step in seconds
        """
        # Initialize components
        self.header = WasteHeatHeader(max_flow_rate=header_max_flow)
        self.valve_network = MultiPortValve(max_flow_rate=header_max_flow, ramp_rate=valve_ramp_rate)
        
        # Initialize branches
        self.branch_a = BranchA_DirectExchange(max_flow_rate=header_max_flow)
        self.branch_b = BranchB_HeatPump(max_flow_rate=header_max_flow)
        self.branch_c = BranchC_ORC(max_flow_rate=header_max_flow)
        
        # Initialize controller
        constraints = ControlConstraints(
            max_flow_rate=header_max_flow,
            valve_ramp_rate=valve_ramp_rate
        )
        
        self.mpc = ExergyCostedMPC(
            branch_a=self.branch_a,
            branch_b=self.branch_b,
            branch_c=self.branch_c,
            constraints=constraints,
            horizon=mpc_horizon,
            time_step=mpc_time_step
        )
        
        self.routing_controller = RoutingController(
            mpc=self.mpc,
            update_interval=mpc_time_step
        )
        
        # System state
        self.current_time = datetime.now()
        self.simulation_time = 0.0
        self.dt = 60.0  # Simulation time step in seconds
        
        # Performance tracking
        self.performance_history = []
        self.dispatch_history = []
        
        # Sink states
        self.sink_states = {
            "low_lift": ThermodynamicState(temperature=308.15, mass_flow_rate=5.0),  # 35°C
            "high_lift": ThermodynamicState(temperature=338.15, mass_flow_rate=3.0)   # 65°C
        }
    
    def add_source(self,
                   source_name: str,
                   flow_rate: float,
                   temperature: float,
                   specific_heat: float = 1005.0):
        """
        Add a waste-heat source to the header.
        
        Args:
            source_name: Name of the source
            flow_rate: Flow rate in kg/s
            temperature: Temperature in Kelvin
            specific_heat: Specific heat in J/(kg·K)
        """
        self.header.add_source(source_name, flow_rate, temperature, specific_heat)
    
    def update_sink_state(self,
                          sink_type: str,
                          temperature: float,
                          flow_rate: float):
        """
        Update sink state.
        
        Args:
            sink_type: Type of sink ('low_lift' or 'high_lift')
            temperature: Temperature in Kelvin
            flow_rate: Flow rate in kg/s
        """
        if sink_type in self.sink_states:
            self.sink_states[sink_type].temperature = temperature
            self.sink_states[sink_type].mass_flow_rate = flow_rate
    
    def step(self,
             price_heat: float = 0.05,
             price_electricity: float = 0.15,
             demand: float = 0.5,
             T0: float = 278.15) -> Dict:
        """
        Execute one simulation time step.
        
        Args:
            price_heat: Heat price in $/kWh
            price_electricity: Electricity price in $/kWh
            demand: Sink demand (0-1)
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Dictionary with system state and performance
        """
        # Mix source streams in header
        header_state = self.header.mix_streams()
        
        # Update control
        dispatch = self.routing_controller.update_control(
            source_state=header_state,
            sink_state=self.sink_states["low_lift"],
            price_heat=price_heat,
            price_electricity=price_electricity,
            demand=demand
        )
        
        # Set valve positions
        self.valve_network.set_dispatch_fractions(
            dispatch_a=dispatch["A"],
            dispatch_b=dispatch["B"],
            dispatch_c=dispatch["C"],
            bypass=1.0 - (dispatch["A"] + dispatch["B"] + dispatch["C"])
        )
        
        # Distribute flow
        flow_distribution = self.valve_network.distribute_flow(header_state.mass_flow_rate)
        
        # Calculate branch performances
        perf_a = self.branch_a.calculate_performance(
            header_state, self.sink_states["low_lift"], dispatch["A"], T0
        )
        perf_b = self.branch_b.calculate_performance(
            header_state, self.sink_states["high_lift"].temperature, dispatch["B"], T0
        )
        perf_c = self.branch_c.calculate_performance(
            header_state, T0, dispatch["C"], T0
        )
        
        # Update time
        self.simulation_time += self.dt
        self.current_time = datetime.now()
        
        # Record history
        self.performance_history.append({
            "time": self.simulation_time,
            "header_temp": header_state.temperature,
            "header_flow": header_state.mass_flow_rate,
            "perf_a": perf_a,
            "perf_b": perf_b,
            "perf_c": perf_c
        })
        
        self.dispatch_history.append({
            "time": self.simulation_time,
            "dispatch": dispatch.copy()
        })
        
        # Return system state
        return {
            "time": self.simulation_time,
            "header_state": header_state,
            "dispatch": dispatch,
            "flow_distribution": flow_distribution,
            "performances": {
                "A": perf_a,
                "B": perf_b,
                "C": perf_c
            },
            "system_performance": self.routing_controller.get_system_performance()
        }
    
    def run_simulation(self,
                       duration: float = 86400.0,
                       price_profile: Optional[List[float]] = None,
                       demand_profile: Optional[List[float]] = None) -> List[Dict]:
        """
        Run a simulation over a specified duration.
        
        Args:
            duration: Simulation duration in seconds
            price_profile: Optional list of electricity prices over time
            demand_profile: Optional list of demand values over time
            
        Returns:
            List of system states at each time step
        """
        num_steps = int(duration / self.dt)
        results = []
        
        for step in range(num_steps):
            # Get price and demand from profiles or use defaults
            if price_profile is not None:
                idx = min(step, len(price_profile) - 1)
                price_elec = price_profile[idx]
            else:
                # Generate time-varying price
                hour = (step * self.dt / 3600) % 24
                if 14 <= hour < 18:
                    price_elec = 0.25  # Peak
                elif 18 <= hour < 22:
                    price_elec = 0.18  # Shoulder
                else:
                    price_elec = 0.12  # Off-peak
            
            if demand_profile is not None:
                idx = min(step, len(demand_profile) - 1)
                demand = demand_profile[idx]
            else:
                # Generate time-varying demand
                hour = (step * self.dt / 3600) % 24
                demand = 0.5 + 0.3 * np.sin(2 * np.pi * (hour - 6) / 24)
            
            # Execute step
            result = self.step(
                price_heat=0.05,
                price_electricity=price_elec,
                demand=max(0.0, min(1.0, demand))
            )
            
            results.append(result)
        
        return results
    
    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics for the simulation.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.performance_history:
            return {}
        
        total_heat = 0.0
        total_power = 0.0
        total_power_input = 0.0
        total_exergy_in = 0.0
        total_exergy_out = 0.0
        
        for record in self.performance_history:
            total_heat += record["perf_a"].heat_transfer_rate + record["perf_b"].heat_transfer_rate
            total_power += record["perf_c"].power_output
            total_power_input += record["perf_b"].power_input
            total_exergy_in += (record["perf_a"].exergy_in + 
                               record["perf_b"].exergy_in + 
                               record["perf_c"].exergy_in)
            total_exergy_out += (record["perf_a"].exergy_out + 
                                record["perf_b"].exergy_out + 
                                record["perf_c"].exergy_out)
        
        avg_exergy_efficiency = total_exergy_out / total_exergy_in if total_exergy_in > 0 else 0.0
        
        return {
            "total_heat_recovered": total_heat * self.dt / 3600.0,  # kWh
            "total_power_generated": total_power * self.dt / 3600.0,  # kWh
            "total_power_consumed": total_power_input * self.dt / 3600.0,  # kWh
            "net_power": (total_power - total_power_input) * self.dt / 3600.0,  # kWh
            "average_exergy_efficiency": avg_exergy_efficiency,
            "total_mass_processed": self.header.total_mass_processed,
            "simulation_duration": self.simulation_time,
            "control_updates": self.routing_controller.control_updates
        }
    
    def reset(self):
        """Reset the system to initial state"""
        self.header.reset_statistics()
        self.routing_controller.reset_statistics()
        self.performance_history = []
        self.dispatch_history = []
        self.simulation_time = 0.0
        
        # Reset valves
        for valve in self.valve_network.valves.values():
            valve.position = 0.0
            valve.target_position = 0.0
        self.valve_network.bypass_valve.position = 1.0
        self.valve_network.bypass_valve.target_position = 1.0


class SystemComparison:
    """
    Compare ARC performance against conventional single-pathway systems.
    """
    
    def __init__(self, arc_system: ARCCascade):
        """
        Initialize comparison tool.
        
        Args:
            arc_system: ARC system instance to compare against
        """
        self.arc_system = arc_system
        
        # Conventional systems (single pathway)
        self.conventional_a = BranchA_DirectExchange(max_flow_rate=arc_system.header.max_flow_rate)
        self.conventional_b = BranchB_HeatPump(max_flow_rate=arc_system.header.max_flow_rate)
        self.conventional_c = BranchC_ORC(max_flow_rate=arc_system.header.max_flow_rate)
    
    def compare_systems(self,
                       source_state: ThermodynamicState,
                       sink_state: ThermodynamicState,
                       sink_temperature: float,
                       T0: float = 278.15) -> Dict:
        """
        Compare ARC against conventional systems.
        
        Args:
            source_state: Source stream state
            sink_state: Sink stream state
            sink_temperature: Required sink temperature in Kelvin
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Dictionary with comparison results
        """
        # ARC performance (optimal dispatch)
        arc_perf = self.arc_system.routing_controller.get_system_performance()
        
        # Conventional A (direct exchange only)
        conv_a_perf = self.conventional_a.calculate_performance(
            source_state, sink_state, 1.0, T0
        )
        
        # Conventional B (heat pump only)
        conv_b_perf = self.conventional_b.calculate_performance(
            source_state, sink_temperature, 1.0, T0
        )
        
        # Conventional C (ORC only)
        conv_c_perf = self.conventional_c.calculate_performance(
            source_state, T0, 1.0, T0
        )
        
        return {
            "ARC": {
                "heat_recovery": arc_perf["heat_recovery_rate"],
                "power_generation": arc_perf["power_generation_rate"],
                "power_consumption": arc_perf["power_consumption_rate"],
                "exergy_efficiency": arc_perf["exergy_efficiency"]
            },
            "Conventional_A": {
                "heat_recovery": conv_a_perf.heat_transfer_rate,
                "power_generation": 0.0,
                "power_consumption": 0.0,
                "exergy_efficiency": conv_a_perf.exergy_efficiency
            },
            "Conventional_B": {
                "heat_recovery": conv_b_perf.heat_transfer_rate,
                "power_generation": 0.0,
                "power_consumption": conv_b_perf.power_input,
                "exergy_efficiency": conv_b_perf.exergy_efficiency
            },
            "Conventional_C": {
                "heat_recovery": 0.0,
                "power_generation": conv_c_perf.power_output,
                "power_consumption": 0.0,
                "exergy_efficiency": conv_c_perf.exergy_efficiency
            }
        }
    
    def calculate_improvement(self, comparison: Dict) -> Dict:
        """
        Calculate percentage improvement of ARC over best conventional.
        
        Args:
            comparison: Comparison dictionary from compare_systems
            
        Returns:
            Dictionary with improvement percentages
        """
        arc = comparison["ARC"]
        
        # Find best conventional for each metric
        best_heat = max(comparison["Conventional_A"]["heat_recovery"],
                       comparison["Conventional_B"]["heat_recovery"],
                       comparison["Conventional_C"]["heat_recovery"])
        
        best_power = max(comparison["Conventional_A"]["power_generation"],
                        comparison["Conventional_B"]["power_generation"],
                        comparison["Conventional_C"]["power_generation"])
        
        best_exergy = max(comparison["Conventional_A"]["exergy_efficiency"],
                         comparison["Conventional_B"]["exergy_efficiency"],
                         comparison["Conventional_C"]["exergy_efficiency"])
        
        # Calculate improvements
        heat_improvement = ((arc["heat_recovery"] - best_heat) / best_heat * 100) if best_heat > 0 else 0
        power_improvement = ((arc["power_generation"] - best_power) / best_power * 100) if best_power > 0 else 0
        exergy_improvement = ((arc["exergy_efficiency"] - best_exergy) / best_exergy * 100) if best_exergy > 0 else 0
        
        return {
            "heat_recovery_improvement": heat_improvement,
            "power_generation_improvement": power_improvement,
            "exergy_efficiency_improvement": exergy_improvement
        }
