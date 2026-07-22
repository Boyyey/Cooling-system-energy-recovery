"""
Branch Implementations for the Adaptive Recovery Cascade (ARC)

This module implements the three parallel recovery branches:
- Branch A: Direct counter-flow heat exchange (effectiveness-NTU bounded)
- Branch B: CO2 heat-pump upgrade (Carnot COP bounded)
- Branch C: ORC power generation (Carnot efficiency bounded)

Calibration constants from paper:
- ε_A = 0.75 (realistic effectiveness for well-sized counter-flow core)
- γ_B = 0.775 (Nekså et al. real-to-Carnot ratio for heat pump)
- γ_C = 0.40 (Wang et al. real-to-Carnot ratio for ORC)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict
from enum import Enum

from .thermodynamics import (
    ThermodynamicState,
    EffectivenessNTU,
    CarnotBounds,
    ExergyCalculator,
    FluidProperties,
    kelvin_to_celsius,
    celsius_to_kelvin
)


class BranchType(Enum):
    """Enumeration of branch types"""
    DIRECT_EXCHANGE = "A"
    HEAT_PUMP = "B"
    ORC = "C"


@dataclass
class BranchPerformance:
    """
    Performance metrics for a branch.
    
    Attributes:
        heat_transfer_rate: Heat transfer rate in Watts
        power_input: Power consumption in Watts (for compressors/pumps)
        power_output: Power generation in Watts (for ORC)
        cop: Coefficient of Performance
        efficiency: Thermal efficiency
        exergy_in: Exergy input rate in Watts
        exergy_out: Exergy output rate in Watts
        exergy_destruction: Exergy destruction rate in Watts
        exergy_efficiency: Second-law efficiency
    """
    heat_transfer_rate: float = 0.0
    power_input: float = 0.0
    power_output: float = 0.0
    cop: float = 0.0
    efficiency: float = 0.0
    exergy_in: float = 0.0
    exergy_out: float = 0.0
    exergy_destruction: float = 0.0
    exergy_efficiency: float = 0.0


class BranchA_DirectExchange:
    """
    Branch A: Direct Counter-Flow Heat Exchange
    
    This branch implements direct sensible/latent heat exchange using
    counter-flow heat exchangers governed by effectiveness-NTU relations.
    No compressor work is consumed, making it the thermodynamically
    cheapest option when the sink temperature is at or below source temperature.
    """
    
    def __init__(self, 
                 effectiveness: float = 0.75,
                 NTU: float = 3.0,
                 UA: float = 5000.0,
                 exchanger_type: str = "counter_flow",
                 max_flow_rate: float = 10.0,
                 pinch_delta: float = 5.0):
        """
        Initialize Branch A heat exchanger.
        
        Args:
            effectiveness: Heat exchanger effectiveness (ε_A = 0.75 from paper)
            NTU: Number of Transfer Units
            UA: Overall heat transfer coefficient (W/K)
            exchanger_type: Type of heat exchanger
            max_flow_rate: Maximum flow rate in kg/s
            pinch_delta: Pinch temperature difference (K) for feasibility check
        """
        self.effectiveness = effectiveness
        self.NTU = NTU
        self.UA = UA
        self.exchanger_type = exchanger_type
        self.max_flow_rate = max_flow_rate
        self.pinch_delta = pinch_delta
        
        self.effectiveness_ntu = EffectivenessNTU(configuration=exchanger_type)
        self.exergy_calc = ExergyCalculator()
        
        # Operating state
        self.dispatch_fraction = 0.0
        self.current_performance = BranchPerformance()
    
    def calculate_effectiveness(self, 
                                 hot_state: ThermodynamicState,
                                 cold_state: ThermodynamicState) -> float:
        """
        Calculate heat exchanger effectiveness.
        
        Args:
            hot_state: Hot stream thermodynamic state
            cold_state: Cold stream thermodynamic state
            
        Returns:
            Effectiveness (0-1)
        """
        C_hot = hot_state.mass_flow_rate * hot_state.specific_heat
        C_cold = cold_state.mass_flow_rate * cold_state.specific_heat
        
        effectiveness = self.effectiveness_ntu.calculate_effectiveness(
            self.NTU, C_hot, C_cold
        )
        return effectiveness
    
    def calculate_heat_transfer(self,
                                 source_state: ThermodynamicState,
                                 sink_state: ThermodynamicState,
                                 dispatch_fraction: float) -> Tuple[float, ThermodynamicState]:
        """
        Calculate heat transfer and output states.
        
        Args:
            source_state: Source (hot) stream state
            sink_state: Sink (cold) stream state
            dispatch_fraction: Fraction of flow dispatched to this branch
            
        Returns:
            Tuple of (heat_transfer_rate, outlet_state)
        """
        self.dispatch_fraction = dispatch_fraction
        
        # Adjust flow rate based on dispatch fraction
        actual_flow = source_state.mass_flow_rate * dispatch_fraction
        
        # Create adjusted source state
        adjusted_source = ThermodynamicState(
            temperature=source_state.temperature,
            mass_flow_rate=actual_flow,
            specific_heat=source_state.specific_heat,
            pressure=source_state.pressure,
            humidity_ratio=source_state.humidity_ratio
        )
        
        # Calculate effectiveness
        effectiveness = self.calculate_effectiveness(adjusted_source, sink_state)
        
        # Calculate maximum possible heat transfer
        C_source = adjusted_source.mass_flow_rate * adjusted_source.specific_heat
        C_sink = sink_state.mass_flow_rate * sink_state.specific_heat
        C_min = min(C_source, C_sink)
        
        Q_max = C_min * (adjusted_source.temperature - sink_state.temperature)
        Q_actual = effectiveness * Q_max
        
        # Calculate outlet temperatures
        if C_source <= C_sink:
            # Source limited
            T_source_out = adjusted_source.temperature - Q_actual / C_source
            T_sink_out = sink_state.temperature + Q_actual / C_sink
        else:
            # Sink limited
            T_source_out = adjusted_source.temperature - Q_actual / C_source
            T_sink_out = sink_state.temperature + Q_actual / C_sink
        
        # Create outlet state
        outlet_state = ThermodynamicState(
            temperature=T_sink_out,
            mass_flow_rate=sink_state.mass_flow_rate,
            specific_heat=sink_state.specific_heat,
            pressure=sink_state.pressure,
            humidity_ratio=sink_state.humidity_ratio
        )
        
        return Q_actual, outlet_state
    
    def calculate_performance(self,
                               source_state: ThermodynamicState,
                               sink_state: ThermodynamicState,
                               dispatch_fraction: float,
                               T0: float = 278.15) -> BranchPerformance:
        """
        Calculate complete performance metrics.
        
        Args:
            source_state: Source stream state
            sink_state: Sink stream state
            dispatch_fraction: Dispatch fraction to this branch
            T0: Dead-state temperature in Kelvin
            
        Returns:
            BranchPerformance object with all metrics
        """
        self.exergy_calc.T0 = T0
        
        Q_actual, outlet_state = self.calculate_heat_transfer(
            source_state, sink_state, dispatch_fraction
        )
        
        # Calculate exergy flows
        exergy_in = self.exergy_calc.sensible_flow_exergy(source_state) * dispatch_fraction
        exergy_out = self.exergy_calc.sensible_flow_exergy(outlet_state)
        
        # No power input for direct exchange
        power_input = 0.0
        power_output = 0.0
        
        # COP is infinite (no work input)
        cop = float('inf') if Q_actual > 0 else 0.0
        
        # Exergy metrics
        exergy_destruction = self.exergy_calc.exergy_destruction(exergy_in, exergy_out)
        exergy_efficiency = self.exergy_calc.exergy_efficiency(exergy_out, exergy_in)
        
        self.current_performance = BranchPerformance(
            heat_transfer_rate=Q_actual,
            power_input=power_input,
            power_output=power_output,
            cop=cop,
            efficiency=1.0,  # No work input
            exergy_in=exergy_in,
            exergy_out=exergy_out,
            exergy_destruction=exergy_destruction,
            exergy_efficiency=exergy_efficiency
        )
        
        return self.current_performance


class BranchB_HeatPump:
    """
    Branch B: CO2 Heat-Pump Upgrade (Transcritical Cycle)
    
    This branch implements a transcritical CO2 (R-744) heat pump for upgrading
    waste heat to higher temperatures. CO2 is selected because its supercritical
    gas-cooler heat rejection exhibits a large temperature glide that can be
    matched against sensible heating curves, reducing pinch-point exergy destruction.
    """
    
    def __init__(self,
                 gamma_B: float = 0.775,
                 cop_max: float = 7.5,
                 compressor_power: float = 50000.0,
                 gas_cooler_pressure: float = 90e5,  # 90 bar
                 evaporator_pressure: float = 35e5,  # 35 bar
                 isentropic_efficiency: float = 0.75,
                 max_flow_rate: float = 5.0):
        """
        Initialize Branch B CO2 heat pump.
        
        Args:
            gamma_B: Real-to-Carnot ratio (0.775 from Nekså et al. 1998)
            cop_max: Practical COP ceiling (7.5)
            compressor_power: Compressor power rating in Watts
            gas_cooler_pressure: Gas cooler pressure in Pascals
            evaporator_pressure: Evaporator pressure in Pascals
            isentropic_efficiency: Compressor isentropic efficiency
            max_flow_rate: Maximum refrigerant flow rate in kg/s
        """
        self.gamma_B = gamma_B
        self.cop_max = cop_max
        self.compressor_power = compressor_power
        self.gas_cooler_pressure = gas_cooler_pressure
        self.evaporator_pressure = evaporator_pressure
        self.isentropic_efficiency = isentropic_efficiency
        self.max_flow_rate = max_flow_rate
        
        self.carnot = CarnotBounds()
        self.exergy_calc = ExergyCalculator()
        
        # Operating state
        self.dispatch_fraction = 0.0
        self.current_performance = BranchPerformance()
        
        # CO2 properties
        self.T_critical = 304.13  # Critical temperature in Kelvin
        self.P_critical = 73.8e5  # Critical pressure in Pascals
    
    def calculate_carnot_cop(self, T_evap: float, T_cond: float) -> float:
        """
        Calculate Carnot COP for the heat pump.
        
        Args:
            T_evap: Evaporator temperature in Kelvin
            T_cond: Condenser/gas cooler temperature in Kelvin
            
        Returns:
            Carnot COP
        """
        return self.carnot.carnot_cop_heating(T_cond, T_evap)
    
    def calculate_real_cop(self, T_evap: float, T_cond: float) -> float:
        """
        Calculate real COP using paper's calibration constant.
        
        Based on Nekså et al. (1998) calibration:
        COP_B(k) = min(γ_B * T_req/(T_req - T_C(k)), COP_max)
        where γ_B = 0.775 and COP_max = 7.5
        
        Args:
            T_evap: Evaporator temperature in Kelvin
            T_cond: Condenser/gas cooler temperature in Kelvin
            
        Returns:
            Real COP estimate
        """
        carnot_cop = self.calculate_carnot_cop(T_evap, T_cond)
        real_cop = self.gamma_B * carnot_cop
        
        # Apply practical ceiling
        real_cop = min(real_cop, self.cop_max)
        
        return real_cop
    
    def calculate_temperature_glide(self, T_in: float, T_out: float) -> float:
        """
        Calculate temperature glide in supercritical CO2 gas cooler.
        
        The supercritical CO2 exhibits a temperature glide rather than
        isothermal condensation, which is advantageous for sensible heating.
        
        Args:
            T_in: Gas cooler inlet temperature in Kelvin
            T_out: Gas cooler outlet temperature in Kelvin
            
        Returns:
            Temperature glide in Kelvin
        """
        return T_out - T_in
    
    def calculate_heat_delivery(self,
                                 source_state: ThermodynamicState,
                                 sink_temperature: float,
                                 dispatch_fraction: float) -> Tuple[float, float, ThermodynamicState]:
        """
        Calculate heat delivery and power consumption.
        
        Args:
            source_state: Source (waste heat) state
            sink_temperature: Required sink temperature in Kelvin
            dispatch_fraction: Fraction of flow dispatched to this branch
            
        Returns:
            Tuple of (heat_delivered, power_input, outlet_state)
        """
        self.dispatch_fraction = dispatch_fraction
        
        # Estimate evaporator temperature (approach temperature)
        approach_temp = 5.0  # 5K approach
        T_evap = source_state.temperature - approach_temp
        
        # Estimate gas cooler outlet temperature
        T_cond = sink_temperature + approach_temp
        
        # Calculate COP
        real_cop = self.calculate_real_cop(T_evap, T_cond)
        
        # Calculate available heat from source
        source_heat = (source_state.mass_flow_rate * dispatch_fraction * 
                       source_state.specific_heat * 
                       (source_state.temperature - T_evap))
        
        # Calculate compressor power
        power_input = source_heat / (real_cop - 1) if real_cop > 1 else 0
        
        # Limit to compressor rating
        power_input = min(power_input, self.compressor_power)
        
        # Calculate heat delivered
        heat_delivered = power_input * real_cop
        
        # Create outlet state
        outlet_state = ThermodynamicState(
            temperature=sink_temperature,
            mass_flow_rate=source_state.mass_flow_rate * dispatch_fraction,
            specific_heat=FluidProperties.water_cp(sink_temperature),
            pressure=source_state.pressure
        )
        
        return heat_delivered, power_input, outlet_state
    
    def calculate_performance(self,
                               source_state: ThermodynamicState,
                               sink_temperature: float,
                               dispatch_fraction: float,
                               T0: float = 278.15) -> BranchPerformance:
        """
        Calculate complete performance metrics.
        
        Args:
            source_state: Source stream state
            sink_temperature: Required sink temperature in Kelvin
            dispatch_fraction: Dispatch fraction to this branch
            T0: Dead-state temperature in Kelvin
            
        Returns:
            BranchPerformance object with all metrics
        """
        self.exergy_calc.T0 = T0
        
        Q_delivered, W_input, outlet_state = self.calculate_heat_delivery(
            source_state, sink_temperature, dispatch_fraction
        )
        
        # Calculate COP
        cop = Q_delivered / W_input if W_input > 0 else 0.0
        
        # Calculate exergy flows
        exergy_in = (self.exergy_calc.sensible_flow_exergy(source_state) * 
                    dispatch_fraction + W_input)
        exergy_out = self.exergy_calc.sensible_flow_exergy(outlet_state)
        
        # Exergy metrics
        exergy_destruction = self.exergy_calc.exergy_destruction(exergy_in, exergy_out)
        exergy_efficiency = self.exergy_calc.exergy_efficiency(exergy_out, exergy_in)
        
        self.current_performance = BranchPerformance(
            heat_transfer_rate=Q_delivered,
            power_input=W_input,
            power_output=0.0,
            cop=cop,
            efficiency=cop / self.calculate_carnot_cop(
                source_state.temperature - 5.0, sink_temperature + 5.0
            ) if cop > 0 else 0.0,
            exergy_in=exergy_in,
            exergy_out=exergy_out,
            exergy_destruction=exergy_destruction,
            exergy_efficiency=exergy_efficiency
        )
        
        return self.current_performance


class BranchC_ORC:
    """
    Branch C: Organic Rankine Cycle Power Generation
    
    This branch implements an ORC system for converting waste heat to electricity.
    Used when no local heat sink exists or when electricity value exceeds heat value.
    
    Based on experimental data from Wang et al. (2019) showing ~40% of Carnot
    efficiency for a 300kW R245fa-based ORC unit.
    """
    
    def __init__(self,
                 gamma_C: float = 0.40,
                 working_fluid: str = "R245fa",
                 turbine_power: float = 300000.0,
                 evaporator_temp: float = 393.15,  # 120°C
                 condenser_temp: float = 303.15,  # 30°C
                 isentropic_efficiency: float = 0.80,
                 max_flow_rate: float = 3.0):
        """
        Initialize Branch C ORC system.
        
        Args:
            gamma_C: Real-to-Carnot ratio (0.40 from Wang et al. 2019)
            working_fluid: ORC working fluid (R245fa, R123, etc.)
            turbine_power: Turbine power rating in Watts
            evaporator_temp: Evaporator temperature in Kelvin
            condenser_temp: Condenser temperature in Kelvin
            isentropic_efficiency: Turbine isentropic efficiency
            max_flow_rate: Maximum working fluid flow rate in kg/s
        """
        self.gamma_C = gamma_C
        self.working_fluid = working_fluid
        self.turbine_power = turbine_power
        self.evaporator_temp = evaporator_temp
        self.condenser_temp = condenser_temp
        self.isentropic_efficiency = isentropic_efficiency
        self.max_flow_rate = max_flow_rate
        
        self.carnot = CarnotBounds()
        self.exergy_calc = ExergyCalculator()
        
        # Operating state
        self.dispatch_fraction = 0.0
        self.current_performance = BranchPerformance()
        
        # Working fluid properties (simplified)
        self.fluid_properties = {
            "R245fa": {"critical_temp": 427.2, "molar_mass": 134.05, "cp": 1.2e3},
            "R123": {"critical_temp": 456.8, "molar_mass": 152.93, "cp": 1.0e3},
            "R134a": {"critical_temp": 374.2, "molar_mass": 102.03, "cp": 1.1e3},
        }
    
    def get_fluid_properties(self) -> Dict:
        """Get properties of current working fluid"""
        return self.fluid_properties.get(self.working_fluid, 
                                        self.fluid_properties["R245fa"])
    
    def calculate_carnot_efficiency(self, T_hot: float, T_cold: float) -> float:
        """
        Calculate Carnot efficiency for the ORC.
        
        Args:
            T_hot: Heat source temperature in Kelvin
            T_cold: Heat sink temperature in Kelvin
            
        Returns:
            Carnot efficiency (0-1)
        """
        return self.carnot.carnot_efficiency(T_hot, T_cold)
    
    def calculate_real_efficiency(self, T_source: float, T0: float) -> float:
        """
        Calculate real efficiency using paper's calibration constant.
        
        Based on Wang et al. (2019) calibration:
        η_C(k) = γ_C * (1 - T_0(k)/T_s(k))
        where γ_C = 0.40
        
        Args:
            T_source: Heat source temperature in Kelvin
            T0: Dead-state (ambient) temperature in Kelvin
            
        Returns:
            Real efficiency estimate (0-1)
        """
        carnot_eff = 1.0 - T0 / T_source if T_source > 0 else 0.0
        real_eff = self.gamma_C * carnot_eff
        
        return real_eff
    
    def calculate_power_generation(self,
                                     source_state: ThermodynamicState,
                                     T0: float,
                                     dispatch_fraction: float) -> Tuple[float, float]:
        """
        Calculate power generation and heat input.
        
        Args:
            source_state: Source (waste heat) state
            T0: Dead-state (ambient) temperature in Kelvin
            dispatch_fraction: Fraction of flow dispatched to this branch
            
        Returns:
            Tuple of (power_output, heat_input)
        """
        self.dispatch_fraction = dispatch_fraction
        
        # Calculate available heat (all heat from source can be used)
        heat_input = (source_state.mass_flow_rate * dispatch_fraction * 
                     source_state.specific_heat * 
                     (source_state.temperature - T0))
        
        # Calculate efficiency using paper's formula
        real_eff = self.calculate_real_efficiency(source_state.temperature, T0)
        
        # Calculate power output
        power_output = heat_input * real_eff
        
        # Limit to turbine rating
        power_output = min(power_output, self.turbine_power)
        
        return power_output, heat_input
    
    def calculate_performance(self,
                               source_state: ThermodynamicState,
                               T0: float,
                               dispatch_fraction: float,
                               T_cold: float = 278.15) -> BranchPerformance:
        """
        Calculate complete performance metrics.
        
        Args:
            source_state: Source stream state
            T0: Dead-state (ambient) temperature in Kelvin
            dispatch_fraction: Dispatch fraction to this branch
            T_cold: Condenser/sink temperature in Kelvin (optional, for compatibility)
            
        Returns:
            BranchPerformance object with all metrics
        """
        self.exergy_calc.T0 = T0
        
        W_output, Q_input = self.calculate_power_generation(
            source_state, T0, dispatch_fraction
        )
        
        # Calculate efficiency
        efficiency = W_output / Q_input if Q_input > 0 else 0.0
        
        # Calculate exergy flows
        exergy_in = self.exergy_calc.sensible_flow_exergy(source_state) * dispatch_fraction
        exergy_out = W_output  # All exergy output is electrical work
        
        # Exergy metrics
        exergy_destruction = self.exergy_calc.exergy_destruction(exergy_in, exergy_out)
        exergy_efficiency = self.exergy_calc.exergy_efficiency(exergy_out, exergy_in)
        
        self.current_performance = BranchPerformance(
            heat_transfer_rate=Q_input,
            power_input=0.0,
            power_output=W_output,
            cop=0.0,  # Not applicable for power generation
            efficiency=efficiency,
            exergy_in=exergy_in,
            exergy_out=exergy_out,
            exergy_destruction=exergy_destruction,
            exergy_efficiency=exergy_efficiency
        )
        
        return self.current_performance


class BranchSelector:
    """
    Selects the optimal branch based on current conditions.
    
    This helper class evaluates which branch would provide the best
    exergy utilization given source temperature, sink requirements,
    and economic conditions.
    """
    
    def __init__(self):
        """Initialize branch selector"""
        self.branch_a = BranchA_DirectExchange()
        self.branch_b = BranchB_HeatPump()
        self.branch_c = BranchC_ORC()
    
    def evaluate_branches(self,
                          source_state: ThermodynamicState,
                          sink_temperature: float,
                          sink_state: ThermodynamicState,
                          price_heat: float = 0.05,
                          price_electricity: float = 0.15,
                          T0: float = 278.15) -> Dict[str, float]:
        """
        Evaluate all branches and return economic value.
        
        Args:
            source_state: Source stream state
            sink_temperature: Required sink temperature in Kelvin
            sink_state: Sink stream state (for Branch A)
            price_heat: Price of heat in $/kWh
            price_electricity: Price of electricity in $/kWh
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Dictionary of branch economic values in $/hour
        """
        # Assume full dispatch to each branch for comparison
        perf_a = self.branch_a.calculate_performance(
            source_state, sink_state, 1.0, T0
        )
        perf_b = self.branch_b.calculate_performance(
            source_state, sink_temperature, 1.0, T0
        )
        perf_c = self.branch_c.calculate_performance(
            source_state, T0, 1.0, T0
        )
        
        # Calculate economic value
        value_a = (perf_a.heat_transfer_rate / 1000.0) * price_heat
        value_b = ((perf_b.heat_transfer_rate / 1000.0) * price_heat - 
                   (perf_b.power_input / 1000.0) * price_electricity)
        value_c = (perf_c.power_output / 1000.0) * price_electricity
        
        return {
            "Branch A": value_a,
            "Branch B": value_b,
            "Branch C": value_c
        }
    
    def recommend_branch(self,
                          source_state: ThermodynamicState,
                          sink_temperature: float,
                          sink_state: ThermodynamicState,
                          price_heat: float = 0.05,
                          price_electricity: float = 0.15,
                          T0: float = 278.15) -> str:
        """
        Recommend the optimal branch based on economic value.
        
        Args:
            source_state: Source stream state
            sink_temperature: Required sink temperature in Kelvin
            sink_state: Sink stream state (for Branch A)
            price_heat: Price of heat in $/kWh
            price_electricity: Price of electricity in $/kWh
            T0: Dead-state temperature in Kelvin
            
        Returns:
            Recommended branch name
        """
        values = self.evaluate_branches(
            source_state, sink_temperature, sink_state,
            price_heat, price_electricity, T0
        )
        
        return max(values, key=values.get)
