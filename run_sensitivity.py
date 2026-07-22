#!/usr/bin/env python
"""
Run Script for Sensitivity Analysis

This script runs the sensitivity analysis for the Adaptive Recovery Cascade
as described in the paper (forecast error, horizon, buffer capacity).

Usage:
    python run_sensitivity.py

Output:
    - sensitivity_results.csv: Sensitivity analysis results
    - sensitivity_analysis.png: Sensitivity plots
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.sensitivity_analysis import run_sensitivity_analysis


if __name__ == "__main__":
    print("Starting Sensitivity Analysis...")
    print()
    
    analysis = run_sensitivity_analysis()
    
    print()
    print("Results saved to sensitivity_results.csv and sensitivity_analysis.png")
