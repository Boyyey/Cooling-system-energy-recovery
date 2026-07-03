"""
Core Thermodynamic Models for the AmirHosseinRasti Cascade

This module implements the fundamental thermodynamic equations governing
the ARC system, including exergy calculations, effectiveness-NTU relations,
and Carnot bounds for heat pumps and ORC systems.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple
from enum import Enum


class TemperatureUnit(Enum):
    """Temperature unit enumeration"""
    CELSIUS = "C"
    KELVIN = "K"
    FAHRENHEIT = "F"


@dataclass
class ThermodynamicState:
    """
    Represents the thermodynamic state of a fluid stream.
    
    Attributes:
        temperature: Temperature in Kelvin
        pressure: Pressure in Pascals
        mass_flow_rate: Mass flow rate in kg/s
        specific_heat: Specific heat capacity in J/(kg·K)
        humidity_ratio: Humidity ratio (kg water/kg dry air) for air streams
        enthalpy: Specific enthalpy in J/kg
    """
    temperature: float  # Kelvin
    pressure: float = 101325.0  # Pascals (1 atm)
    mass_flow_rate: float = 1.0  # kg/s
    specific_heat: float = 1005.0  # J/(kg·K) for air
    humidity_ratio: float = 0.0  # kg/kg
    enthalpy: Optional[float] = None  # J/kg
    
    def __post_init__(self):
        """Calculate enthalpy if not provided"""
        if self.enthalpy is None:
            self.enthalpy = self.calculate_enthalpy()
    
    def calculate_enthalpy(self) -> float:
        """
        Calculate specific enthalpy for moist air.
        
        For dry air: h = cp * T
        For moist air: h = cp_air * T + W * (h_fg + cp_vapor * T)
        
        Returns:
            Specific enthalpy in J/kg
        """
        T_celsius = self.temperature - 273.15
        h_fg = 2501000.0  # Latent heat of vaporization at 0°C (J/kg)
        cp_air = 1005.0  # Specific heat of dry air (J/(kg·K))
        cp_vapor = 1880.0  # Specific heat of water vapor (J/(kg·K))
        
        h_dry = cp_air * self.temperature
        h_vapor = self.humidity_ratio * (h_fg + cp_vapor * T_celsius)
        
        return h_dry + h_vapor
    
    @classmethod
    def from_celsius(cls, temp_c: float, **kwargs) -> 'ThermodynamicState':
        """Create state from Celsius temperature"""
        return cls(temperature=temp_c + 273.15, **kwargs)
    
    @classmethod
    def from_fahrenheit(cls, temp_f: float, **kwargs) -> 'ThermodynamicState':
        """Create state from Fahrenheit temperature"""
        temp_c = (temp_f - 32) * 5.0 / 9.0
        return cls(temperature=temp_c + 273.15, **kwargs)


class ExergyCalculator:
    """
    Calculates exergy (available energy) for thermal streams.
    
    Exergy represents the maximum useful work obtainable from a system
    as it comes to equilibrium with a reference environment.
    """
    
    def __init__(self, T0: float = 278.15, P0: float = 101325.0):
        """
        Initialize exergy calculator with dead-state reference conditions.
        
        Args:
            T0: Dead-state temperature in Kelvin (default: 5°C)
            P0: Dead-state pressure in Pascals (default: 1 atm)
        """
        self.T0 = T0
        self.P0 = P0
    
    def sensible_flow_exergy(self, state: ThermodynamicState) -> float:
        """
        Calculate sensible flow exergy rate for a stream.
        
        Equation: Eẋ = ṁ * cp * [(T - T0) - T0 * ln(T/T0)]
        
        Args:
            state: Thermodynamic state of the stream
            
        Returns:
            Exergy rate in Watts
        """
        T = state.temperature
        T0 = self.T0
        m_dot = state.mass_flow_rate
        cp = state.specific_heat
        
        exergy_rate = m_dot * cp * ((T - T0) - T0 * np.log(T / T0))
        return max(0.0, exergy_rate)
    
    def total_flow_exergy(self, state: ThermodynamicState) -> float:
        """
        Calculate total flow exergy including both thermal and pressure components.
        
        Args:
            state: Thermodynamic state of the stream
            
        Returns:
            Total exergy rate in Watts
        """
        # Thermal exergy
        exergy_thermal = self.sensible_flow_exergy(state)
        
        # Pressure exergy
        P = state.pressure
        P0 = self.P0
        T = state.temperature
        T0 = self.T0
        R = 287.0  # Specific gas constant for air (J/(kg·K))
        
        exergy_pressure = state.mass_flow_rate * R * T0 * np.log(P / P0)
        
        return exergy_thermal + max(0.0, exergy_pressure)
    
    def exergy_efficiency(self, exergy_out: float, exergy_in: float) -> float:
        """
        Calculate second-law (exergy) efficiency.
        
        Args:
            exergy_out: Exergy output rate in Watts
            exergy_in: Exergy input rate in Watts
            
        Returns:
            Exergy efficiency (dimensionless, 0-1)
        """
        if exergy_in == 0:
            return 0.0
        return min(1.0, max(0.0, exergy_out / exergy_in))
    
    def exergy_destruction(self, exergy_in: float, exergy_out: float) -> float:
        """
        Calculate exergy destruction (irreversibility).
        
        Args:
            exergy_in: Total exergy input in Watts
            exergy_out: Total exergy output in Watts
            
        Returns:
            Exergy destruction rate in Watts
        """
        return max(0.0, exergy_in - exergy_out)


class EffectivenessNTU:
    """
    Effectiveness-NTU (Number of Transfer Units) formulation for heat exchangers.
    
    This class implements the effectiveness-NTU relations for various
    heat exchanger configurations, with emphasis on counter-flow arrangements
    as used in the ARC system.
    """
    
    def __init__(self, configuration: str = "counter_flow"):
        """
        Initialize effectiveness-NTU calculator.
        
        Args:
            configuration: Heat exchanger type ('counter_flow', 'parallel_flow',
                          'cross_flow', 'shell_and_tube')
        """
        self.configuration = configuration
    
    def capacity_rate_ratio(self, C_hot: float, C_cold: float) -> float:
        """
        Calculate capacity rate ratio Cr = C_min / C_max.
        
        Args:
            C_hot: Hot stream capacity rate (W/K)
            C_cold: Cold stream capacity rate (W/K)
            
        Returns:
            Capacity rate ratio (dimensionless)
        """
        C_min = min(C_hot, C_cold)
        C_max = max(C_hot, C_cold)
        
        if C_max == 0:
            return 0.0
        
        return C_min / C_max
    
    def counter_flow_effectiveness(self, NTU: float, Cr: float) -> float:
        """
        Calculate effectiveness for counter-flow heat exchanger.
        
        Equation: ε = (1 - exp[-NTU(1 - Cr)]) / (1 - Cr * exp[-NTU(1 - Cr)])
        
        Args:
            NTU: Number of Transfer Units
            Cr: Capacity rate ratio
            
        Returns:
            Effectiveness (dimensionless, 0-1)
        """
        if Cr == 1.0:
            # Special case for balanced flow
            effectiveness = NTU / (1 + NTU)
        else:
            numerator = 1 - np.exp(-NTU * (1 - Cr))
            denominator = 1 - Cr * np.exp(-NTU * (1 - Cr))
            effectiveness = numerator / denominator
        
        return min(1.0, max(0.0, effectiveness))
    
    def parallel_flow_effectiveness(self, NTU: float, Cr: float) -> float:
        """
        Calculate effectiveness for parallel-flow heat exchanger.
        
        Equation: ε = (1 - exp[-NTU(1 + Cr)]) / (1 + Cr)
        
        Args:
            NTU: Number of Transfer Units
            Cr: Capacity rate ratio
            
        Returns:
            Effectiveness (dimensionless, 0-1)
        """
        effectiveness = (1 - np.exp(-NTU * (1 + Cr))) / (1 + Cr)
        return min(1.0, max(0.0, effectiveness))
    
    def cross_flow_effectiveness(self, NTU: float, Cr: float, 
                                 mixed: str = "unmixed") -> float:
        """
        Calculate effectiveness for cross-flow heat exchanger.
        
        Args:
            NTU: Number of Transfer Units
            Cr: Capacity rate ratio
            mixed: Which stream is mixed ('unmixed', 'C_mixed', 'both_mixed')
            
        Returns:
            Effectiveness (dimensionless, 0-1)
        """
        if mixed == "unmixed":
            # Both streams unmixed (approximate)
            effectiveness = 1 - np.exp((np.exp(-NTU * Cr * NTU**0.22) - 1) / 
                                      (Cr * NTU**0.22))
        elif mixed == "C_mixed":
            # C_max mixed, C_min unmixed
            effectiveness = (1 / Cr) * (1 - np.exp(-Cr * (1 - np.exp(-NTU))))
        elif mixed == "both_mixed":
            # Both streams mixed (parallel flow equivalent)
            effectiveness = self.parallel_flow_effectiveness(NTU, Cr)
        else:
            effectiveness = self.counter_flow_effectiveness(NTU, Cr)
        
        return min(1.0, max(0.0, effectiveness))
    
    def calculate_effectiveness(self, NTU: float, C_hot: float, 
                                C_cold: float) -> float:
        """
        Calculate effectiveness based on configuration.
        
        Args:
            NTU: Number of Transfer Units
            C_hot: Hot stream capacity rate (W/K)
            C_cold: Cold stream capacity rate (W/K)
            
        Returns:
            Effectiveness (dimensionless, 0-1)
        """
        Cr = self.capacity_rate_ratio(C_hot, C_cold)
        
        if self.configuration == "counter_flow":
            return self.counter_flow_effectiveness(NTU, Cr)
        elif self.configuration == "parallel_flow":
            return self.parallel_flow_effectiveness(NTU, Cr)
        elif self.configuration == "cross_flow":
            return self.cross_flow_effectiveness(NTU, Cr)
        elif self.configuration == "shell_and_tube":
            # 1-2 shell and tube (approximate)
            E1 = self.counter_flow_effectiveness(NTU * 0.5, Cr)
            effectiveness = (2 * E1 * (1 - Cr * E1)) / \
                           (1 - Cr * E1**2 + (1 - Cr) * E1)
            return min(1.0, max(0.0, effectiveness))
        else:
            return self.counter_flow_effectiveness(NTU, Cr)
    
    def calculate_NTU(self, effectiveness: float, C_hot: float, 
                     C_cold: float) -> float:
        """
        Calculate required NTU for a desired effectiveness (counter-flow).
        
        Args:
            effectiveness: Desired effectiveness (0-1)
            C_hot: Hot stream capacity rate (W/K)
            C_cold: Cold stream capacity rate (W/K)
            
        Returns:
            Required Number of Transfer Units
        """
        Cr = self.capacity_rate_ratio(C_hot, C_cold)
        
        if Cr == 1.0:
            NTU = effectiveness / (1 - effectiveness)
        else:
            numerator = np.log((1 - effectiveness * Cr) / (1 - effectiveness))
            denominator = 1 - Cr
            NTU = numerator / denominator
        
        return max(0.0, NTU)
    
    def heat_transfer_rate(self, effectiveness: float, Q_max: float) -> float:
        """
        Calculate actual heat transfer rate.
        
        Args:
            effectiveness: Heat exchanger effectiveness (0-1)
            Q_max: Maximum possible heat transfer (W)
            
        Returns:
            Actual heat transfer rate in Watts
        """
        return effectiveness * Q_max


class CarnotBounds:
    """
    Carnot efficiency and COP bounds for thermodynamic cycles.
    
    This class calculates the theoretical maximum performance limits
    for heat pumps and ORC systems based on the Carnot cycle.
    """
    
    @staticmethod
    def carnot_efficiency(T_hot: float, T_cold: float) -> float:
        """
        Calculate Carnot efficiency for power generation.
        
        Equation: η_Carnot = 1 - T_cold / T_hot
        
        Args:
            T_hot: Hot reservoir temperature in Kelvin
            T_cold: Cold reservoir temperature in Kelvin
            
        Returns:
            Carnot efficiency (dimensionless, 0-1)
        """
        if T_hot <= 0 or T_cold <= 0:
            return 0.0
        
        efficiency = 1.0 - T_cold / T_hot
        return max(0.0, min(1.0, efficiency))
    
    @staticmethod
    def carnot_cop_heating(T_hot: float, T_cold: float) -> float:
        """
        Calculate Carnot COP for heat pump in heating mode.
        
        Equation: COP_Carnot = T_hot / (T_hot - T_cold)
        
        Args:
            T_hot: Heat delivery temperature in Kelvin
            T_cold: Heat source temperature in Kelvin
            
        Returns:
            Carnot COP (dimensionless)
        """
        if T_hot <= T_cold or T_hot <= 0:
            return 0.0
        
        cop = T_hot / (T_hot - T_cold)
        return max(0.0, cop)
    
    @staticmethod
    def carnot_cop_cooling(T_hot: float, T_cold: float) -> float:
        """
        Calculate Carnot COP for heat pump in cooling mode.
        
        Equation: COP_Carnot = T_cold / (T_hot - T_cold)
        
        Args:
            T_hot: Heat rejection temperature in Kelvin
            T_cold: Heat extraction temperature in Kelvin
            
        Returns:
            Carnot COP (dimensionless)
        """
        if T_hot <= T_cold or T_cold <= 0:
            return 0.0
        
        cop = T_cold / (T_hot - T_cold)
        return max(0.0, cop)
    
    @staticmethod
    def real_efficiency(carnot_eff: float, quality_factor: float = 0.4) -> float:
        """
        Estimate real efficiency from Carnot bound using quality factor.
        
        Real systems typically achieve 30-60% of Carnot efficiency.
        
        Args:
            carnot_eff: Carnot efficiency (0-1)
            quality_factor: Fraction of Carnot achieved (default: 0.4)
            
        Returns:
            Estimated real efficiency (0-1)
        """
        return carnot_eff * quality_factor
    
    @staticmethod
    def real_cop(carnot_cop: float, quality_factor: float = 0.5) -> float:
        """
        Estimate real COP from Carnot bound using quality factor.
        
        Real heat pumps typically achieve 40-60% of Carnot COP.
        
        Args:
            carnot_cop: Carnot COP
            quality_factor: Fraction of Carnot achieved (default: 0.5)
            
        Returns:
            Estimated real COP
        """
        return carnot_cop * quality_factor


class Psychrometrics:
    """
    Psychrometric calculations for moist air properties.
    
    Used for ERV/HRV latent heat recovery calculations.
    """
    
    @staticmethod
    def saturation_vapor_pressure(T: float) -> float:
        """
        Calculate saturation vapor pressure using Antoine equation.
        
        Args:
            T: Temperature in Kelvin
            
        Returns:
            Saturation vapor pressure in Pascals
        """
        T_celsius = T - 273.15
        
        # Antoine equation for water
        if T_celsius >= 0:
            # Liquid water
            A, B, C = 8.07131, 1730.63, 233.426
        else:
            # Ice
            A, B, C = 8.07131, 1730.63, 233.426
        
        log_p_mmHg = A - B / (T_celsius + C)
        p_mmHg = 10 ** log_p_mmHg
        p_Pa = p_mmHg * 133.322
        
        return p_Pa
    
    @staticmethod
    def humidity_ratio(T: float, RH: float, P: float = 101325.0) -> float:
        """
        Calculate humidity ratio from temperature and relative humidity.
        
        Args:
            T: Temperature in Kelvin
            RH: Relative humidity (0-1)
            P: Total pressure in Pascals
            
        Returns:
            Humidity ratio (kg water/kg dry air)
        """
        p_sat = Psychrometrics.saturation_vapor_pressure(T)
        p_vapor = RH * p_sat
        
        W = 0.622 * p_vapor / (P - p_vapor)
        return W
    
    @staticmethod
    def relative_humidity(T: float, W: float, P: float = 101325.0) -> float:
        """
        Calculate relative humidity from temperature and humidity ratio.
        
        Args:
            T: Temperature in Kelvin
            W: Humidity ratio (kg water/kg dry air)
            P: Total pressure in Pascals
            
        Returns:
            Relative humidity (0-1)
        """
        p_sat = Psychrometrics.saturation_vapor_pressure(T)
        p_vapor = W * P / (0.622 + W)
        
        RH = p_vapor / p_sat
        return min(1.0, max(0.0, RH))
    
    @staticmethod
    def dew_point(T: float, RH: float) -> float:
        """
        Calculate dew point temperature.
        
        Args:
            T: Temperature in Kelvin
            RH: Relative humidity (0-1)
            
        Returns:
            Dew point temperature in Kelvin
        """
        # Magnus formula approximation
        T_celsius = T - 273.15
        
        a = 17.27
        b = 237.7
        
        alpha = np.log(RH) + (a * T_celsius) / (b + T_celsius)
        T_dp_celsius = (b * alpha) / (a - alpha)
        
        return T_dp_celsius + 273.15
    
    @staticmethod
    def wet_bulb_temperature(T: float, RH: float, P: float = 101325.0) -> float:
        """
        Calculate wet-bulb temperature using iterative approximation.
        
        Args:
            T: Temperature in Kelvin
            RH: Relative humidity (0-1)
            P: Total pressure in Pascals
            
        Returns:
            Wet-bulb temperature in Kelvin
        """
        T_celsius = T - 273.15
        
        # Initial guess
        T_wb = T_celsius - (1 - RH) * 10
        
        # Iterative solution
        for _ in range(20):
            p_sat_wb = Psychrometrics.saturation_vapor_pressure(T_wb + 273.15)
            W_sat_wb = 0.622 * p_sat_wb / (P - p_sat_wb)
            
            W = Psychrometrics.humidity_ratio(T, RH, P)
            
            # Energy balance
            h1 = 1005 * T_celsius + W * (2501000 + 1880 * T_celsius)
            h2 = 1005 * T_wb + W_sat_wb * (2501000 + 1880 * T_wb)
            
            T_wb_new = T_wb + 0.001 * (h1 - h2) / 1005
            
            if abs(T_wb_new - T_wb) < 0.01:
                break
            
            T_wb = T_wb_new
        
        return T_wb + 273.15


class FluidProperties:
    """
    Thermodynamic properties of common working fluids.
    
    Includes properties for air, water, CO2, and ORC working fluids.
    """
    
    @staticmethod
    def air_cp(T: float) -> float:
        """
        Specific heat of air as function of temperature.
        
        Args:
            T: Temperature in Kelvin
            
        Returns:
            Specific heat in J/(kg·K)
        """
        # Polynomial fit for air (300-1000 K)
        T_celsius = T - 273.15
        cp = 1005.0 + 0.1 * T_celsius / 1000.0
        return cp
    
    @staticmethod
    def water_cp(T: float) -> float:
        """
        Specific heat of liquid water as function of temperature.
        
        Args:
            T: Temperature in Kelvin
            
        Returns:
            Specific heat in J/(kg·K)
        """
        T_celsius = T - 273.15
        # IAPWS approximation
        cp = 4184.0 - 2.0 * T_celsius / 100.0 + 0.1 * (T_celsius / 100.0)**2
        return max(4180.0, min(4210.0, cp))
    
    @staticmethod
    def co2_cp(T: float, P: float = 101325.0) -> float:
        """
        Specific heat of CO2 as function of temperature and pressure.
        
        Simplified model for transcritical CO2 properties.
        
        Args:
            T: Temperature in Kelvin
            P: Pressure in Pascals
            
        Returns:
            Specific heat in J/(kg·K)
        """
        T_celsius = T - 273.15
        
        # Simplified CO2 properties
        if P < 7.38e6:  # Below critical pressure
            cp = 850.0 + 0.5 * T_celsius / 100.0
        else:  # Supercritical region
            cp = 1200.0 + 2.0 * T_celsius / 100.0
        
        return cp
    
    @staticmethod
    def density_water(T: float) -> float:
        """
        Density of liquid water as function of temperature.
        
        Args:
            T: Temperature in Kelvin
            
        Returns:
            Density in kg/m³
        """
        T_celsius = T - 273.15
        rho = 1000.0 * (1 - (T_celsius + 288.9414) * 
                       (T_celsius - 3.9863)**2 / 
                       (508929.2 * (T_celsius + 68.12963)))
        return max(958.0, min(999.0, rho))
    
    @staticmethod
    def density_air(T: float, P: float = 101325.0) -> float:
        """
        Density of air as function of temperature and pressure.
        
        Args:
            T: Temperature in Kelvin
            P: Pressure in Pascals
            
        Returns:
            Density in kg/m³
        """
        R = 287.0  # Specific gas constant for air
        rho = P / (R * T)
        return rho


# Utility functions for unit conversions
def celsius_to_kelvin(T_c: float) -> float:
    """Convert Celsius to Kelvin"""
    return T_c + 273.15


def kelvin_to_celsius(T_k: float) -> float:
    """Convert Kelvin to Celsius"""
    return T_k - 273.15


def fahrenheit_to_kelvin(T_f: float) -> float:
    """Convert Fahrenheit to Kelvin"""
    T_c = (T_f - 32.0) * 5.0 / 9.0
    return T_c + 273.15


def kelvin_to_fahrenheit(T_k: float) -> float:
    """Convert Kelvin to Fahrenheit"""
    T_c = T_k - 273.15
    return T_c * 9.0 / 5.0 + 32.0


def pascal_to_bar(P_pa: float) -> float:
    """Convert Pascals to bar"""
    return P_pa / 1e5


def bar_to_pascal(P_bar: float) -> float:
    """Convert bar to Pascals"""
    return P_bar * 1e5


def watt_to_kw(W: float) -> float:
    """Convert Watts to kilowatts"""
    return W / 1000.0


def kw_to_watt(kW: float) -> float:
    """Convert kilowatts to Watts"""
    return kW * 1000.0
