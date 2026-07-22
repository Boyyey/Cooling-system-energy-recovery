"""
Decision Map Visualization for the Adaptive Recovery Cascade

Creates the analytical single-instant optimal branch choice as a function of
source temperature and price ratio, as described in the paper.

The optimal branch is whichever of {0, ε_A p_heat, p_heat COP_B/(COP_B-1) - p_elec/(COP_B-1), p_elec η_C}
is largest.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .branches import BranchA_DirectExchange, BranchB_HeatPump, BranchC_ORC


class DecisionMap:
    """
    Analytical decision map for branch selection.
    
    From paper: For a single-instant, single-branch choice (ignoring buffer dynamics),
    the value-maximizing branch is whichever of the value expressions is largest.
    """
    
    def __init__(self,
                 effectiveness_A: float = 0.75,
                 gamma_B: float = 0.775,
                 gamma_C: float = 0.40,
                 cop_max: float = 7.5,
                 T_sink: float = 315.15,  # 42°C
                 T0: float = 288.15):  # 15°C
        """
        Initialize decision map.
        
        Args:
            effectiveness_A: Branch A effectiveness
            gamma_B: Branch B real-to-Carnot ratio
            gamma_C: Branch C real-to-Carnot ratio
            cop_max: Branch B practical COP ceiling
            T_sink: Required sink temperature (K)
            T0: Dead-state temperature (K)
        """
        self.effectiveness_A = effectiveness_A
        self.gamma_B = gamma_B
        self.gamma_C = gamma_C
        self.cop_max = cop_max
        self.T_sink = T_sink
        self.T0 = T0
    
    def calculate_branch_values(self,
                                T_source: float,
                                price_ratio: float,
                                price_heat: float = 0.02) -> Dict[str, float]:
        """
        Calculate value for each branch at given conditions.
        
        Args:
            T_source: Source temperature (K)
            price_ratio: Electricity-to-heat price ratio (p_elec / p_heat)
            price_heat: Heat price ($/kWh)
            
        Returns:
            Dictionary with branch values
        """
        price_elec = price_ratio * price_heat
        
        # Branch A: Direct exchange
        # Value = ε_A * p_heat (if feasible)
        # Feasibility: T_source >= T_sink + δ_pinch (δ_pinch = 5K)
        delta_pinch = 5.0
        if T_source >= self.T_sink + delta_pinch:
            value_A = self.effectiveness_A * price_heat
        else:
            value_A = 0.0
        
        # Branch B: Heat pump
        # Value = p_heat * COP_B/(COP_B-1) - p_elec/(COP_B-1)
        T_evap = T_source - 5.0  # 5K approach
        carnot_cop = self.T_sink / (self.T_sink - T_evap) if T_evap < self.T_sink else float('inf')
        cop_B = min(self.gamma_B * carnot_cop, self.cop_max)
        
        if cop_B > 1.0:
            value_B = price_heat * cop_B / (cop_B - 1) - price_elec / (cop_B - 1)
        else:
            value_B = -float('inf')
        
        # Branch C: ORC
        # Value = p_elec * η_C
        carnot_eff = 1.0 - self.T0 / T_source if T_source > 0 else 0.0
        eta_C = self.gamma_C * carnot_eff
        value_C = price_elec * eta_C
        
        # No recovery (rejection)
        value_none = 0.0
        
        return {
            "A": value_A,
            "B": value_B,
            "C": value_C,
            "none": value_none
        }
    
    def get_optimal_branch(self,
                          T_source: float,
                          price_ratio: float,
                          price_heat: float = 0.02) -> str:
        """
        Get optimal branch at given conditions.
        
        Args:
            T_source: Source temperature (K)
            price_ratio: Electricity-to-heat price ratio
            price_heat: Heat price ($/kWh)
            
        Returns:
            Optimal branch name ('A', 'B', 'C', or 'none')
        """
        values = self.calculate_branch_values(T_source, price_ratio, price_heat)
        
        # Find maximum
        max_value = max(values.values())
        optimal_branch = max(values, key=values.get)
        
        return optimal_branch
    
    def generate_decision_map(self,
                              T_source_range: Tuple[float, float] = (283.15, 353.15),
                              price_ratio_range: Tuple[float, float] = (1.0, 10.0),
                              resolution: int = 100,
                              price_heat: float = 0.02) -> np.ndarray:
        """
        Generate decision map grid.
        
        Args:
            T_source_range: Source temperature range (K)
            price_ratio_range: Price ratio range
            resolution: Grid resolution
            price_heat: Heat price ($/kWh)
            
        Returns:
            2D array of branch choices
        """
        T_source_vals = np.linspace(T_source_range[0], T_source_range[1], resolution)
        price_ratio_vals = np.linspace(price_ratio_range[0], price_ratio_range[1], resolution)
        
        decision_grid = np.zeros((resolution, resolution), dtype=object)
        
        for i, T in enumerate(T_source_vals):
            for j, pr in enumerate(price_ratio_vals):
                branch = self.get_optimal_branch(T, pr, price_heat)
                decision_grid[i, j] = branch
        
        return decision_grid, T_source_vals, price_ratio_vals
    
    def plot_decision_map(self,
                          T_source_range: Tuple[float, float] = (283.15, 353.15),
                          price_ratio_range: Tuple[float, float] = (1.0, 10.0),
                          resolution: int = 100,
                          save_path: str = "decision_map.png"):
        """
        Plot the decision map.
        
        Args:
            T_source_range: Source temperature range (K)
            price_ratio_range: Price ratio range
            resolution: Grid resolution
            save_path: Path to save the figure
        """
        decision_grid, T_source_vals, price_ratio_vals = self.generate_decision_map(
            T_source_range, price_ratio_range, resolution
        )
        
        # Convert to numeric for plotting
        branch_to_num = {"none": 0, "A": 1, "B": 2, "C": 3}
        numeric_grid = np.vectorize(branch_to_num.get)(decision_grid)
        
        # Create colormap
        colors = ['#CCCCCC', '#4477AA', '#DDCC77', '#CC6677']  # gray, blue, yellow, red
        cmap = ListedColormap(colors)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(numeric_grid, origin='lower', cmap=cmap, aspect='auto',
                      extent=[price_ratio_range[0], price_ratio_range[1],
                              T_source_range[0], T_source_range[1]])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, ticks=[0.5, 1.5, 2.5, 3.5])
        cbar.ax.set_yticklabels(['None', 'Branch A\n(Direct)', 'Branch B\n(Heat Pump)', 'Branch C\n(ORC)'])
        cbar.set_label('Optimal Branch')
        
        # Labels
        ax.set_xlabel('Electricity-to-Heat Price Ratio ($/kWh ÷ $/kWh)')
        ax.set_ylabel('Source Temperature (K)')
        ax.set_title('Analytical Decision Map: Optimal Branch Selection\n'
                    'Based on Source Temperature and Price Ratio (T₀ = 15°C, T_sink = 42°C)',
                    fontsize=12, fontweight='bold')
        
        # Add temperature in Celsius on right axis
        ax2 = ax.twinx()
        ax2.set_ylim(T_source_range[0], T_source_range[1])
        ax2.set_ylabel('Source Temperature (°C)')
        celsius_ticks = np.linspace(T_source_range[0], T_source_range[1], 6)
        celsius_labels = [f"{t - 273.15:.0f}" for t in celsius_ticks]
        ax2.set_yticks(celsius_ticks)
        ax2.set_yticklabels(celsius_labels)
        
        # Add threshold line for Branch A feasibility
        T_threshold = self.T_sink + 5.0  # T_sink + 5K pinch
        ax.axhline(y=T_threshold, color='black', linestyle='--', alpha=0.5, linewidth=1)
        ax.text(price_ratio_range[0], T_threshold + 2, 'Branch A feasibility threshold',
               fontsize=8, alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Decision map saved to {save_path}")
        
        return fig
    
    def calculate_region_percentages(self,
                                     T_source_range: Tuple[float, float] = (283.15, 353.15),
                                     price_ratio_range: Tuple[float, float] = (1.0, 10.0),
                                     resolution: int = 100) -> Dict[str, float]:
        """
        Calculate percentage of map area dominated by each branch.
        
        Args:
            T_source_range: Source temperature range (K)
            price_ratio_range: Price ratio range
            resolution: Grid resolution
            
        Returns:
            Dictionary with percentage for each branch
        """
        decision_grid, _, _ = self.generate_decision_map(T_source_range, price_ratio_range, resolution)
        
        total = decision_grid.size
        counts = {"A": 0, "B": 0, "C": 0, "none": 0}
        
        for branch in ["A", "B", "C", "none"]:
            counts[branch] = np.sum(decision_grid == branch)
        
        percentages = {k: v / total * 100 for k, v in counts.items()}
        
        return percentages


def create_decision_map():
    """
    Main function to create the decision map.
    """
    print("="*70)
    print("Adaptive Recovery Cascade - Decision Map Visualization")
    print("="*70)
    print()
    
    # Create decision map
    dm = DecisionMap(
        effectiveness_A=0.75,
        gamma_B=0.775,
        gamma_C=0.40,
        cop_max=7.5,
        T_sink=315.15,  # 42°C from paper
        T0=288.15  # 15°C from paper
    )
    
    # Plot decision map
    fig = dm.plot_decision_map(
        T_source_range=(283.15, 353.15),  # 10°C to 80°C
        price_ratio_range=(1.0, 10.0),
        resolution=100,
        save_path="decision_map.png"
    )
    
    # Calculate region percentages
    percentages = dm.calculate_region_percentages()
    
    print()
    print("Region Percentages:")
    for branch, pct in percentages.items():
        print(f"  Branch {branch if branch != 'none' else 'None'}: {pct:.1f}%")
    
    print()
    print("Decision map saved to decision_map.png")
    print()
    print("="*70)
    print("Decision Map Visualization Complete!")
    print("="*70)
    
    return dm


if __name__ == "__main__":
    create_decision_map()
