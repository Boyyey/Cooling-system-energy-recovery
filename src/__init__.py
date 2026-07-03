"""
AmirHosseinRasti Cascade (ARC) - Cooling System Energy Recovery
A reconfigurable recovery architecture with adaptive exergy routing.

This package implements the complete thermodynamic simulation and control system
for the AmirHosseinRasti Cascade as described in the research paper.
"""

__version__ = "1.0.0"
__author__ = "AmirHosseinRasti"

from .thermodynamics import (
    ExergyCalculator,
    EffectivenessNTU,
    CarnotBounds,
    ThermodynamicState
)

from .branches import (
    BranchA_DirectExchange,
    BranchB_HeatPump,
    BranchC_ORC
)

from .controller import (
    ExergyCostedMPC,
    RoutingController,
    ForecastLayer
)

from .system import (
    ARCCascade,
    WasteHeatHeader,
    MultiPortValve
)

__all__ = [
    'ExergyCalculator',
    'EffectivenessNTU',
    'CarnotBounds',
    'ThermodynamicState',
    'BranchA_DirectExchange',
    'BranchB_HeatPump',
    'BranchC_ORC',
    'ExergyCostedMPC',
    'RoutingController',
    'ForecastLayer',
    'ARCCascade',
    'WasteHeatHeader',
    'MultiPortValve'
]
