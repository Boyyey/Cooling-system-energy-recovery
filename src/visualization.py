"""
3D Visualization System for the AmirHosseinRasti Cascade

This module provides comprehensive 3D visualization capabilities for the ARC system,
including real-time system state visualization, flow animations, performance dashboards,
and interactive exploration of the thermodynamic processes.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json

from .thermodynamics import ThermodynamicState
from .branches import BranchPerformance
from .system import ARCCascade


@dataclass
class VisualizationConfig:
    """
    Configuration for visualization settings.
    
    Attributes:
        figure_size: Figure size (width, height) in inches
        dpi: Dots per inch for output
        animation_interval: Animation update interval in milliseconds
        color_scheme: Color scheme for visualization
        show_labels: Whether to show labels
        show_flow_arrows: Whether to show flow direction arrows
        show_temperature_gradient: Whether to show temperature gradients
    """
    figure_size: Tuple[int, int] = (14, 10)
    dpi: int = 100
    animation_interval: int = 100
    color_scheme: str = "default"
    show_labels: bool = True
    show_flow_arrows: bool = True
    show_temperature_gradient: bool = True


class ColorMaps:
    """Color maps for visualization"""
    
    @staticmethod
    def get_temperature_color(temp_k: float, min_temp: float = 273.15, max_temp: float = 373.15) -> Tuple[float, float, float]:
        """
        Get color based on temperature (blue to red gradient).
        
        Args:
            temp_k: Temperature in Kelvin
            min_temp: Minimum temperature for color scale
            max_temp: Maximum temperature for color scale
            
        Returns:
            RGB color tuple (0-1)
        """
        normalized = np.clip((temp_k - min_temp) / (max_temp - min_temp), 0, 1)
        
        # Blue to red gradient
        r = normalized
        g = 0.2 * (1 - abs(2 * normalized - 1))
        b = 1 - normalized
        
        return (r, g, b)
    
    @staticmethod
    def get_flow_color(flow_rate: float, max_flow: float = 10.0) -> Tuple[float, float, float]:
        """
        Get color based on flow rate (light to dark blue).
        
        Args:
            flow_rate: Flow rate in kg/s
            max_flow: Maximum flow rate for color scale
            
        Returns:
            RGB color tuple (0-1)
        """
        normalized = np.clip(flow_rate / max_flow, 0, 1)
        return (0.0, 0.5 * (1 - normalized), 0.5 + 0.5 * normalized)
    
    @staticmethod
    def get_branch_colors() -> Dict[str, Tuple[float, float, float]]:
        """Get standard colors for each branch"""
        return {
            "A": (0.2, 0.6, 0.8),      # Light blue
            "B": (0.8, 0.4, 0.2),      # Orange
            "C": (0.4, 0.8, 0.4),      # Green
            "header": (0.5, 0.5, 0.5), # Gray
            "sink": (0.6, 0.2, 0.6),    # Purple
            "bypass": (0.8, 0.8, 0.8)   # Light gray
        }


class Component3D:
    """
    Base class for 3D components in the visualization.
    """
    
    def __init__(self, name: str, position: Tuple[float, float, float]):
        """
        Initialize 3D component.
        
        Args:
            name: Component name
            position: (x, y, z) position
        """
        self.name = name
        self.position = position
        self.color = (0.5, 0.5, 0.5)
        self.size = 1.0
    
    def draw(self, ax: Axes3D):
        """
        Draw the component on the 3D axes.
        
        Args:
            ax: 3D matplotlib axes
        """
        pass
    
    def update_color(self, color: Tuple[float, float, float]):
        """Update component color"""
        self.color = color


class Pipe3D(Component3D):
    """
    3D pipe representation for flow visualization.
    """
    
    def __init__(self,
                 name: str,
                 start: Tuple[float, float, float],
                 end: Tuple[float, float, float],
                 radius: float = 0.1):
        """
        Initialize 3D pipe.
        
        Args:
            name: Pipe name
            start: Start position (x, y, z)
            end: End position (x, y, z)
            radius: Pipe radius
        """
        super().__init__(name, (0, 0, 0))
        self.start = start
        self.end = end
        self.radius = radius
        self.flow_rate = 0.0
        self.temperature = 293.15
    
    def draw(self, ax: Axes3D):
        """Draw the pipe as a 3D cylinder"""
        # Create cylinder
        length = np.sqrt(sum((e - s)**2 for s, e in zip(self.start, self.end)))
        
        # Parametric cylinder
        theta = np.linspace(0, 2 * np.pi, 20)
        z = np.linspace(0, length, 10)
        theta_grid, z_grid = np.meshgrid(theta, z)
        
        x_grid = self.radius * np.cos(theta_grid)
        y_grid = self.radius * np.sin(theta_grid)
        
        # Rotate and translate
        direction = np.array(self.end) - np.array(self.start)
        direction = direction / np.linalg.norm(direction)
        
        # Simple line representation for performance
        color = ColorMaps.get_temperature_color(self.temperature)
        ax.plot([self.start[0], self.end[0]],
                [self.start[1], self.end[1]],
                [self.start[2], self.end[2]],
                color=color, linewidth=self.radius * 20, alpha=0.7)
        
        # Add flow arrow if flow rate > 0
        if self.flow_rate > 0 and length > 0.5:
            mid_point = tuple((s + e) / 2 for s, e in zip(self.start, self.end))
            ax.quiver(mid_point[0], mid_point[1], mid_point[2],
                     direction[0], direction[1], direction[2],
                     length=0.5, color='red', alpha=0.8)


class HeatExchanger3D(Component3D):
    """
    3D heat exchanger representation.
    """
    
    def __init__(self,
                 name: str,
                 position: Tuple[float, float, float],
                 size: Tuple[float, float, float] = (2, 1, 1)):
        """
        Initialize 3D heat exchanger.
        
        Args:
            name: Component name
            position: (x, y, z) position
            size: (length, width, height) dimensions
        """
        super().__init__(name, position)
        self.size = size
        self.effectiveness = 0.0
        self.heat_transfer_rate = 0.0
    
    def draw(self, ax: Axes3D):
        """Draw heat exchanger as a 3D box"""
        x, y, z = self.position
        l, w, h = self.size
        
        # Create box vertices
        vertices = [
            [x, y, z], [x + l, y, z], [x + l, y + w, z], [x, y + w, z],
            [x, y, z + h], [x + l, y, z + h], [x + l, y + w, z + h], [x, y + w, z + h]
        ]
        
        # Create faces
        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],  # Bottom
            [vertices[4], vertices[5], vertices[6], vertices[7]],  # Top
            [vertices[0], vertices[1], vertices[5], vertices[4]],  # Front
            [vertices[2], vertices[3], vertices[7], vertices[6]],  # Back
            [vertices[1], vertices[2], vertices[6], vertices[5]],  # Right
            [vertices[4], vertices[7], vertices[3], vertices[0]]   # Left
        ]
        
        # Draw faces
        poly3d = [[tuple(v) for v in face] for face in faces]
        ax.add_collection3d(Poly3DCollection(poly3d, alpha=0.6, facecolors=self.color))
        
        # Add label
        ax.text(x + l/2, y + w/2, z + h + 0.2, self.name, fontsize=8)


class Compressor3D(Component3D):
    """
    3D compressor representation.
    """
    
    def __init__(self,
                 name: str,
                 position: Tuple[float, float, float],
                 radius: float = 0.5):
        """
        Initialize 3D compressor.
        
        Args:
            name: Component name
            position: (x, y, z) position
            radius: Compressor radius
        """
        super().__init__(name, position)
        self.radius = radius
        self.power_input = 0.0
        self.is_running = False
    
    def draw(self, ax: Axes3D):
        """Draw compressor as a cylinder"""
        x, y, z = self.position
        
        # Draw cylinder
        theta = np.linspace(0, 2 * np.pi, 20)
        z_cyl = np.linspace(z, z + 1.5, 10)
        theta_grid, z_grid = np.meshgrid(theta, z_cyl)
        
        x_grid = x + self.radius * np.cos(theta_grid)
        y_grid = y + self.radius * np.sin(theta_grid)
        
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.7, color=self.color)
        
        # Add label
        ax.text(x, y, z + 1.7, self.name, fontsize=8)


class Turbine3D(Component3D):
    """
    3D turbine representation for ORC.
    """
    
    def __init__(self,
                 name: str,
                 position: Tuple[float, float, float],
                 radius: float = 0.5):
        """
        Initialize 3D turbine.
        
        Args:
            name: Component name
            position: (x, y, z) position
            radius: Turbine radius
        """
        super().__init__(name, position)
        self.radius = radius
        self.power_output = 0.0
    
    def draw(self, ax: Axes3D):
        """Draw turbine as a cone"""
        x, y, z = self.position
        
        # Draw cone
        theta = np.linspace(0, 2 * np.pi, 20)
        h = 1.5
        z_cone = np.linspace(z, z + h, 10)
        theta_grid, z_grid = np.meshgrid(theta, z_cone)
        
        # Taper radius
        r_grid = self.radius * (1 - (z_grid - z) / h)
        x_grid = x + r_grid * np.cos(theta_grid)
        y_grid = y + r_grid * np.sin(theta_grid)
        
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.7, color=self.color)
        
        # Add label
        ax.text(x, y, z + h + 0.2, self.name, fontsize=8)


class Valve3D(Component3D):
    """
    3D valve representation.
    """
    
    def __init__(self,
                 name: str,
                 position: Tuple[float, float, float],
                 size: float = 0.3):
        """
        Initialize 3D valve.
        
        Args:
            name: Component name
            position: (x, y, z) position
            size: Valve size
        """
        super().__init__(name, position)
        self.size = size
        self.position_fraction = 0.0  # 0 = closed, 1 = fully open
    
    def draw(self, ax: Axes3D):
        """Draw valve as a sphere"""
        x, y, z = self.position
        
        # Draw sphere
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        u_grid, v_grid = np.meshgrid(u, v)
        
        x_grid = x + self.size * np.cos(u_grid) * np.sin(v_grid)
        y_grid = y + self.size * np.sin(u_grid) * np.sin(v_grid)
        z_grid = z + self.size * np.cos(v_grid)
        
        # Color based on position
        color_intensity = 0.3 + 0.7 * self.position_fraction
        color = (color_intensity, 0.5, 0.5)
        
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.8, color=color)
        
        # Add label
        ax.text(x, y, z + self.size + 0.1, f"{self.name}\n{self.position_fraction:.1%}", fontsize=7)


class SystemLayout3D:
    """
    Complete 3D layout of the ARC system.
    """
    
    def __init__(self, config: VisualizationConfig = None):
        """
        Initialize 3D system layout.
        
        Args:
            config: Visualization configuration
        """
        self.config = config or VisualizationConfig()
        self.components = []
        self.pipes = []
        
        self._build_layout()
    
    def _build_layout(self):
        """Build the complete 3D layout of the ARC system"""
        colors = ColorMaps.get_branch_colors()
        
        # Waste heat header
        header = HeatExchanger3D("Waste Heat Header", (0, 0, 2), (3, 1, 1))
        header.color = colors["header"]
        self.components.append(header)
        
        # Multi-port valve
        valve = Valve3D("Routing Valve", (4, 0, 2), 0.4)
        self.components.append(valve)
        
        # Branch A - Direct Exchange
        branch_a = HeatExchanger3D("Branch A: Direct HX", (7, 2, 2), (2, 1.5, 1))
        branch_a.color = colors["A"]
        self.components.append(branch_a)
        
        # Branch B - Heat Pump
        compressor_b = Compressor3D("CO2 Compressor", (7, 0, 2), 0.4)
        compressor_b.color = colors["B"]
        self.components.append(compressor_b)
        
        gas_cooler = HeatExchanger3D("Gas Cooler", (10, 0, 2), (1.5, 1, 1))
        gas_cooler.color = colors["B"]
        self.components.append(gas_cooler)
        
        # Branch C - ORC
        evaporator_c = HeatExchanger3D("ORC Evaporator", (7, -2, 2), (1.5, 1, 1))
        evaporator_c.color = colors["C"]
        self.components.append(evaporator_c)
        
        turbine_c = Turbine3D("ORC Turbine", (10, -2, 2), 0.4)
        turbine_c.color = colors["C"]
        self.components.append(turbine_c)
        
        # Sinks
        sink_a = HeatExchanger3D("Sink A (Low Lift)", (13, 2, 2), (1.5, 1, 1))
        sink_a.color = colors["sink"]
        self.components.append(sink_a)
        
        sink_b = HeatExchanger3D("Sink B (High Lift)", (13, 0, 2), (1.5, 1, 1))
        sink_b.color = colors["sink"]
        self.components.append(sink_b)
        
        sink_c = HeatExchanger3D("Electrical Bus", (13, -2, 2), (1.5, 1, 1))
        sink_c.color = colors["sink"]
        self.components.append(sink_c)
        
        # Pipes
        # Header to valve
        self.pipes.append(Pipe3D("Header-Valve", (3, 0, 2), (4, 0, 2), 0.15))
        
        # Valve to branches
        self.pipes.append(Pipe3D("Valve-BranchA", (4.4, 0, 2), (7, 2, 2), 0.1))
        self.pipes.append(Pipe3D("Valve-BranchB", (4.4, 0, 2), (7, 0, 2), 0.1))
        self.pipes.append(Pipe3D("Valve-BranchC", (4.4, 0, 2), (7, -2, 2), 0.1))
        
        # Branch A to sink
        self.pipes.append(Pipe3D("BranchA-Sink", (9, 2, 2), (13, 2, 2), 0.1))
        
        # Branch B internal
        self.pipes.append(Pipe3D("Comp-GasCooler", (7, 0, 3.5), (10, 0, 2), 0.08))
        self.pipes.append(Pipe3D("GasCooler-Sink", (11.5, 0, 2), (13, 0, 2), 0.1))
        
        # Branch C internal
        self.pipes.append(Pipe3D("Evap-Turbine", (8.5, -2, 2), (10, -2, 2), 0.08))
        self.pipes.append(Pipe3D("Turbine-Bus", (10.5, -2, 2), (13, -2, 2), 0.1))
        
        # Bypass
        self.pipes.append(Pipe3D("Bypass", (4.4, 0, 2), (4.4, -3, 1), 0.08))
    
    def update_from_system(self, arc_system: ARCCascade):
        """
        Update component states from ARC system data.
        
        Args:
            arc_system: ARC system instance
        """
        # Update valve positions
        dispatch = arc_system.routing_controller.current_dispatch
        for component in self.components:
            if isinstance(component, Valve3D):
                component.position_fraction = dispatch.get("A", 0.0) if "Routing" in component.name else 0.0
        
        # Update pipe flow rates and temperatures
        header_state = arc_system.header.current_state
        for pipe in self.pipes:
            if "Header" in pipe.name:
                pipe.flow_rate = header_state.mass_flow_rate
                pipe.temperature = header_state.temperature
        
        # Update component performances
        perf = arc_system.routing_controller.current_performance
        for component in self.components:
            if "Branch A" in component.name:
                component.heat_transfer_rate = perf["A"].heat_transfer_rate
                component.effectiveness = perf["A"].exergy_efficiency
            elif "Compressor" in component.name:
                component.power_input = perf["B"].power_input
                component.is_running = perf["B"].power_input > 0
            elif "Turbine" in component.name:
                component.power_output = perf["C"].power_output
    
    def draw(self, ax: Axes3D):
        """
        Draw the complete 3D layout.
        
        Args:
            ax: 3D matplotlib axes
        """
        # Draw all pipes
        for pipe in self.pipes:
            pipe.draw(ax)
        
        # Draw all components
        for component in self.components:
            component.draw(ax)
        
        # Set labels and limits
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        
        ax.set_xlim(-1, 15)
        ax.set_ylim(-4, 4)
        ax.set_zlim(0, 5)
        
        ax.set_title('AmirHosseinRasti Cascade - 3D System Layout')


class PerformanceDashboard:
    """
    Real-time performance dashboard for the ARC system.
    """
    
    def __init__(self, config: VisualizationConfig = None):
        """
        Initialize performance dashboard.
        
        Args:
            config: Visualization configuration
        """
        self.config = config or VisualizationConfig()
        self.fig = None
        self.axes = {}
        self.data_history = {
            "time": [],
            "heat_recovery": [],
            "power_generation": [],
            "power_consumption": [],
            "exergy_efficiency": [],
            "dispatch_a": [],
            "dispatch_b": [],
            "dispatch_c": []
        }
        self.max_history = 100
    
    def setup_figure(self):
        """Setup the dashboard figure with subplots"""
        self.fig, self.axes = plt.subplots(2, 3, figsize=self.config.figure_size)
        self.fig.suptitle('ARC System Performance Dashboard', fontsize=16, fontweight='bold')
        
        # Flatten axes for easier access
        self.axes = {f"ax_{i}": self.axes.flatten()[i] for i in range(6)}
        
        # Configure each subplot
        self._configure_power_plot()
        self._configure_exergy_plot()
        self._configure_dispatch_plot()
        self._configure_temperature_plot()
        self._configure_efficiency_plot()
        self._configure_cost_plot()
        
        plt.tight_layout()
    
    def _configure_power_plot(self):
        """Configure power generation/consumption plot"""
        ax = self.axes["ax_0"]
        ax.set_title('Power Flows')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Power (kW)')
        ax.grid(True, alpha=0.3)
        self.power_gen_line, = ax.plot([], [], 'g-', label='Generation', linewidth=2)
        self.power_cons_line, = ax.plot([], [], 'r-', label='Consumption', linewidth=2)
        self.power_net_line, = ax.plot([], [], 'b-', label='Net', linewidth=2)
        ax.legend()
    
    def _configure_exergy_plot(self):
        """Configure exergy efficiency plot"""
        ax = self.axes["ax_1"]
        ax.set_title('Exergy Efficiency')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Efficiency (%)')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        self.exergy_line, = ax.plot([], [], 'purple', linewidth=2)
    
    def _configure_dispatch_plot(self):
        """Configure dispatch fraction plot"""
        ax = self.axes["ax_2"]
        ax.set_title('Branch Dispatch Fractions')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Fraction (0-1)')
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        self.dispatch_a_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["A"], 
                                        label='Branch A', linewidth=2)
        self.dispatch_b_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["B"], 
                                        label='Branch B', linewidth=2)
        self.dispatch_c_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["C"], 
                                        label='Branch C', linewidth=2)
        ax.legend()
    
    def _configure_temperature_plot(self):
        """Configure temperature plot"""
        ax = self.axes["ax_3"]
        ax.set_title('Temperatures')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Temperature (°C)')
        ax.grid(True, alpha=0.3)
        self.temp_source_line, = ax.plot([], [], 'r-', label='Source', linewidth=2)
        self.temp_sink_line, = ax.plot([], [], 'b-', label='Sink', linewidth=2)
        ax.legend()
    
    def _configure_efficiency_plot(self):
        """Configure branch efficiency plot"""
        ax = self.axes["ax_4"]
        ax.set_title('Branch Efficiencies')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Efficiency')
        ax.grid(True, alpha=0.3)
        self.eff_a_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["A"], 
                                   label='Branch A', linewidth=2)
        self.eff_b_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["B"], 
                                   label='Branch B COP', linewidth=2)
        self.eff_c_line, = ax.plot([], [], color=ColorMaps.get_branch_colors()["C"], 
                                   label='Branch C η', linewidth=2)
        ax.legend()
    
    def _configure_cost_plot(self):
        """Configure economic value plot"""
        ax = self.axes["ax_5"]
        ax.set_title('Cumulative Cost Savings')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Savings ($)')
        ax.grid(True, alpha=0.3)
        self.cost_line, = ax.plot([], [], 'g-', linewidth=2)
    
    def update(self, arc_system: ARCCascade, time_step: int):
        """
        Update dashboard with current system data.
        
        Args:
            arc_system: ARC system instance
            time_step: Current time step
        """
        # Get system performance
        sys_perf = arc_system.routing_controller.get_system_performance()
        perf = arc_system.routing_controller.current_performance
        
        # Update data history
        self.data_history["time"].append(time_step)
        self.data_history["heat_recovery"].append(sys_perf["heat_recovery_rate"] / 1000.0)
        self.data_history["power_generation"].append(sys_perf["power_generation_rate"] / 1000.0)
        self.data_history["power_consumption"].append(sys_perf["power_consumption_rate"] / 1000.0)
        self.data_history["exergy_efficiency"].append(sys_perf["exergy_efficiency"] * 100)
        self.data_history["dispatch_a"].append(sys_perf["dispatch"]["A"])
        self.data_history["dispatch_b"].append(sys_perf["dispatch"]["B"])
        self.data_history["dispatch_c"].append(sys_perf["dispatch"]["C"])
        
        # Limit history length
        if len(self.data_history["time"]) > self.max_history:
            for key in self.data_history:
                self.data_history[key].pop(0)
        
        # Update plots
        time = self.data_history["time"]
        
        # Power plot
        self.power_gen_line.set_data(time, self.data_history["power_generation"])
        self.power_cons_line.set_data(time, self.data_history["power_consumption"])
        net_power = [g - c for g, c in zip(self.data_history["power_generation"], 
                                          self.data_history["power_consumption"])]
        self.power_net_line.set_data(time, net_power)
        self.axes["ax_0"].relim()
        self.axes["ax_0"].autoscale_view()
        
        # Exergy plot
        self.exergy_line.set_data(time, self.data_history["exergy_efficiency"])
        self.axes["ax_1"].relim()
        self.axes["ax_1"].autoscale_view()
        
        # Dispatch plot
        self.dispatch_a_line.set_data(time, self.data_history["dispatch_a"])
        self.dispatch_b_line.set_data(time, self.data_history["dispatch_b"])
        self.dispatch_c_line.set_data(time, self.data_history["dispatch_c"])
        self.axes["ax_2"].relim()
        self.axes["ax_2"].autoscale_view()
        
        # Temperature plot
        header_temp = arc_system.header.current_state.temperature - 273.15
        sink_temp = arc_system.sink_states["low_lift"].temperature - 273.15
        
        if len(self.data_history["time"]) > 1:
            self.temp_source_line.set_data(time, [header_temp] * len(time))
            self.temp_sink_line.set_data(time, [sink_temp] * len(time))
            self.axes["ax_3"].relim()
            self.axes["ax_3"].autoscale_view()
        
        # Efficiency plot
        eff_a = [perf["A"].exergy_efficiency * 100] * len(time)
        eff_b = [perf["B"].cop if perf["B"].cop < 100 else 0] * len(time)
        eff_c = [perf["C"].efficiency * 100] * len(time)
        
        self.eff_a_line.set_data(time, eff_a)
        self.eff_b_line.set_data(time, eff_b)
        self.eff_c_line.set_data(time, eff_c)
        self.axes["ax_4"].relim()
        self.axes["ax_4"].autoscale_view()
        
        # Cost plot
        self.cost_line.set_data(time, [sys_perf["total_cost_savings"]] * len(time))
        self.axes["ax_5"].relim()
        self.axes["ax_5"].autoscale_view()
    
    def save(self, filename: str):
        """
        Save dashboard to file.
        
        Args:
            filename: Output filename
        """
        self.fig.savefig(filename, dpi=self.config.dpi, bbox_inches='tight')


class ARCVisualizer:
    """
    Main visualization class for the ARC system.
    
    Combines 3D system layout with real-time performance dashboard
    and animation capabilities.
    """
    
    def __init__(self,
                 arc_system: ARCCascade,
                 config: VisualizationConfig = None):
        """
        Initialize ARC visualizer.
        
        Args:
            arc_system: ARC system instance
            config: Visualization configuration
        """
        self.arc_system = arc_system
        self.config = config or VisualizationConfig()
        
        self.layout_3d = SystemLayout3D(self.config)
        self.dashboard = PerformanceDashboard(self.config)
        
        self.animation = None
        self.is_animating = False
    
    def create_static_3d_view(self, save_path: Optional[str] = None):
        """
        Create a static 3D view of the system.
        
        Args:
            save_path: Optional path to save the figure
        """
        fig = plt.figure(figsize=self.config.figure_size)
        ax = fig.add_subplot(111, projection='3d')
        
        # Update layout from system
        self.layout_3d.update_from_system(self.arc_system)
        
        # Draw layout
        self.layout_3d.draw(ax)
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
        
        return fig
    
    def create_dashboard(self, save_path: Optional[str] = None):
        """
        Create the performance dashboard.
        
        Args:
            save_path: Optional path to save the figure
        """
        self.dashboard.setup_figure()
        
        if save_path:
            self.dashboard.save(save_path)
        
        return self.dashboard.fig
    
    def create_combined_view(self, save_path: Optional[str] = None):
        """
        Create combined view with 3D layout and dashboard.
        
        Args:
            save_path: Optional path to save the figure
        """
        fig = plt.figure(figsize=(20, 12))
        
        # 3D view (left side)
        ax_3d = fig.add_subplot(2, 2, (1, 3), projection='3d')
        self.layout_3d.update_from_system(self.arc_system)
        self.layout_3d.draw(ax_3d)
        
        # Performance summary (top right)
        ax_summary = fig.add_subplot(2, 2, 2)
        self._add_performance_summary(ax_summary)
        
        # Dispatch pie chart (bottom right)
        ax_pie = fig.add_subplot(2, 2, 4)
        self._add_dispatch_pie(ax_pie)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
        
        return fig
    
    def _add_performance_summary(self, ax):
        """Add performance summary text"""
        ax.axis('off')
        
        sys_perf = self.arc_system.routing_controller.get_system_performance()
        perf = self.arc_system.routing_controller.current_performance
        
        summary_text = f"""
        ARC System Performance Summary
        
        Heat Recovery Rate: {sys_perf['heat_recovery_rate']/1000:.2f} kW
        Power Generation: {sys_perf['power_generation_rate']/1000:.2f} kW
        Power Consumption: {sys_perf['power_consumption_rate']/1000:.2f} kW
        Net Power: {sys_perf['net_power']/1000:.2f} kW
        
        Exergy Efficiency: {sys_perf['exergy_efficiency']*100:.1f}%
        
        Branch A Performance:
          Heat Transfer: {perf['A'].heat_transfer_rate/1000:.2f} kW
          Exergy Eff: {perf['A'].exergy_efficiency*100:.1f}%
        
        Branch B Performance:
          Heat Transfer: {perf['B'].heat_transfer_rate/1000:.2f} kW
          Power Input: {perf['B'].power_input/1000:.2f} kW
          COP: {perf['B'].cop:.2f}
        
        Branch C Performance:
          Power Output: {perf['C'].power_output/1000:.2f} kW
          Efficiency: {perf['C'].efficiency*100:.1f}%
        
        Total Energy Recovered: {sys_perf['total_energy_recovered']:.2f} kWh
        Total Cost Savings: ${sys_perf['total_cost_savings']:.2f}
        """
        
        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    def _add_dispatch_pie(self, ax):
        """Add dispatch fraction pie chart"""
        dispatch = self.arc_system.routing_controller.current_dispatch
        colors = ColorMaps.get_branch_colors()
        
        labels = ['Branch A', 'Branch B', 'Branch C', 'Bypass']
        sizes = [dispatch['A'], dispatch['B'], dispatch['C'], 
                1 - dispatch['A'] - dispatch['B'] - dispatch['C']]
        pie_colors = [colors['A'], colors['B'], colors['C'], colors['bypass']]
        
        ax.pie(sizes, labels=labels, colors=pie_colors, autopct='%1.1f%%',
               startangle=90)
        ax.set_title('Current Dispatch Distribution')
    
    def start_animation(self, duration: float = 60.0, interval: int = 100):
        """
        Start real-time animation of the system.
        
        Args:
            duration: Animation duration in seconds
            interval: Animation update interval in milliseconds
        """
        self.dashboard.setup_figure()
        
        def update_frame(frame):
            # Step the simulation
            result = self.arc_system.step()
            
            # Update dashboard
            self.dashboard.update(self.arc_system, frame)
            
            return []
        
        frames = int(duration * 1000 / interval)
        self.animation = FuncAnimation(
            self.dashboard.fig,
            update_frame,
            frames=frames,
            interval=interval,
            blit=False
        )
        
        self.is_animating = True
        plt.show()
    
    def stop_animation(self):
        """Stop the animation"""
        if self.animation:
            self.animation.event_source.stop()
            self.is_animating = False
    
    def export_to_json(self, filename: str):
        """
        Export current system state to JSON.
        
        Args:
            filename: Output filename
        """
        sys_perf = self.arc_system.routing_controller.get_system_performance()
        perf = self.arc_system.routing_controller.current_performance
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "system_performance": {
                "heat_recovery_rate_kw": sys_perf["heat_recovery_rate"] / 1000.0,
                "power_generation_rate_kw": sys_perf["power_generation_rate"] / 1000.0,
                "power_consumption_rate_kw": sys_perf["power_consumption_rate"] / 1000.0,
                "net_power_kw": sys_perf["net_power"] / 1000.0,
                "exergy_efficiency": sys_perf["exergy_efficiency"],
                "total_energy_recovered_kwh": sys_perf["total_energy_recovered"],
                "total_cost_savings_usd": sys_perf["total_cost_savings"]
            },
            "branch_performance": {
                "A": {
                    "heat_transfer_kw": perf["A"].heat_transfer_rate / 1000.0,
                    "exergy_efficiency": perf["A"].exergy_efficiency,
                    "exergy_destruction_kw": perf["A"].exergy_destruction / 1000.0
                },
                "B": {
                    "heat_transfer_kw": perf["B"].heat_transfer_rate / 1000.0,
                    "power_input_kw": perf["B"].power_input / 1000.0,
                    "cop": perf["B"].cop,
                    "exergy_efficiency": perf["B"].exergy_efficiency
                },
                "C": {
                    "power_output_kw": perf["C"].power_output / 1000.0,
                    "efficiency": perf["C"].efficiency,
                    "exergy_efficiency": perf["C"].exergy_efficiency
                }
            },
            "dispatch_fractions": sys_perf["dispatch"],
            "header_state": {
                "temperature_c": self.arc_system.header.current_state.temperature - 273.15,
                "flow_rate_kg_s": self.arc_system.header.current_state.mass_flow_rate
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)


def create_comparison_plot(arc_system: ARCCascade, 
                          comparison_data: Dict,
                          save_path: Optional[str] = None):
    """
    Create a comparison plot between ARC and conventional systems.
    
    Args:
        arc_system: ARC system instance
        comparison_data: Comparison data from SystemComparison
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('ARC vs Conventional Systems Comparison', fontsize=16, fontweight='bold')
    
    # Heat recovery comparison
    ax1 = axes[0, 0]
    systems = ['ARC', 'Conv A', 'Conv B', 'Conv C']
    heat_recovery = [comparison_data[s]["heat_recovery"] / 1000.0 for s in systems]
    colors = ['green', 'blue', 'orange', 'red']
    ax1.bar(systems, heat_recovery, color=colors, alpha=0.7)
    ax1.set_ylabel('Heat Recovery (kW)')
    ax1.set_title('Heat Recovery Rate')
    ax1.grid(True, alpha=0.3)
    
    # Power comparison
    ax2 = axes[0, 1]
    power_gen = [comparison_data[s]["power_generation"] / 1000.0 for s in systems]
    power_cons = [comparison_data[s]["power_consumption"] / 1000.0 for s in systems]
    x = np.arange(len(systems))
    width = 0.35
    ax2.bar(x - width/2, power_gen, width, label='Generation', color='green', alpha=0.7)
    ax2.bar(x + width/2, power_cons, width, label='Consumption', color='red', alpha=0.7)
    ax2.set_ylabel('Power (kW)')
    ax2.set_title('Power Generation/Consumption')
    ax2.set_xticks(x)
    ax2.set_xticklabels(systems)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Exergy efficiency comparison
    ax3 = axes[1, 0]
    exergy_eff = [comparison_data[s]["exergy_efficiency"] * 100 for s in systems]
    ax3.bar(systems, exergy_eff, color=colors, alpha=0.7)
    ax3.set_ylabel('Exergy Efficiency (%)')
    ax3.set_title('Second-Law Efficiency')
    ax3.grid(True, alpha=0.3)
    
    # Improvement summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    from .system import SystemComparison
    comp_tool = SystemComparison(arc_system)
    improvement = comp_tool.calculate_improvement(comparison_data)
    
    summary_text = f"""
    ARC Improvement Over Best Conventional
    
    Heat Recovery: {improvement['heat_recovery_improvement']:+.1f}%
    Power Generation: {improvement['power_generation_improvement']:+.1f}%
    Exergy Efficiency: {improvement['exergy_efficiency_improvement']:+.1f}%
    
    Key Advantages:
    - Adaptive routing based on conditions
    - Real-time optimization
    - Multi-pathway flexibility
    - Exergy-costed decision making
    """
    
    ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
             fontsize=12, verticalalignment='center', fontfamily='monospace')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
    
    return fig
