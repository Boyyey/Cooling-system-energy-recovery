#!/usr/bin/env python
"""
Run Script for Monte Carlo Simulation

This script runs the 30-scenario Monte Carlo simulation for the Adaptive Recovery Cascade
as described in the paper.

Usage:
    python run_monte_carlo.py

Output:
    - monte_carlo_results.csv: Full results for all scenarios
    - Console output with summary statistics
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.monte_carlo import run_monte_carlo


if __name__ == "__main__":
    print("Starting Monte Carlo Simulation...")
    print()
    
    sim, results = run_monte_carlo()
    
    print()
    print("Results saved to monte_carlo_results.csv")
