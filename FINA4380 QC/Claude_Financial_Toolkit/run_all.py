#!/usr/bin/env python3
"""
Claude Financial Analysis Toolkit - Master Launcher Script
Provides a unified CLI interface for running financial analysis tools.
"""

import argparse
import sys
import subprocess
import os
from pathlib import Path


def get_script_dir():
    """Get the directory where this script is located."""
    return Path(__file__).parent.absolute()


def run_script(script_name, script_path):
    """Run a Python script and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {script_name}")
    print(f"{'='*60}\n")

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=get_script_dir(),
            check=True
        )
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
        return False
    except FileNotFoundError:
        print(f"Script not found: {script_path}")
        return False


def print_menu():
    """Print the interactive menu."""
    menu_text = """
╔════════════════════════════════════════════════════════════╗
║   Claude Financial Analysis Toolkit - Main Menu           ║
╚════════════════════════════════════════════════════════════╝

Available Tools:
  1. Backtest Framework     - Test 5 trading strategies with walk-forward validation
  2. Portfolio Analyzer     - Full portfolio analysis with Modern Portfolio Theory optimization
  3. Stock Screener        - Screen stocks and test strategies on them
  4. Run All Tools         - Execute all tools sequentially

Or use command-line options:
  python run_all.py --backtest     # Run backtest framework only
  python run_all.py --portfolio    # Run portfolio analyzer only
  python run_all.py --screener     # Run stock screener only
  python run_all.py --all          # Run everything sequentially
  python run_all.py --help         # Show detailed help

To run with this menu, simply type: python run_all.py
"""
    print(menu_text)


def interactive_menu():
    """Run interactive menu mode."""
    script_dir = get_script_dir()

    while True:
        print_menu()
        choice = input("Select an option (1-4) or 'q' to quit: ").strip().lower()

        if choice == 'q':
            print("Exiting...")
            break
        elif choice == '1':
            if run_script("Backtest Framework", script_dir / "backtest_framework.py"):
                print_output_info("backtest")
        elif choice == '2':
            if run_script("Portfolio Analyzer", script_dir / "portfolio_analyzer.py"):
                print_output_info("portfolio")
        elif choice == '3':
            if run_script("Stock Screener", script_dir / "stock_screener.py"):
                print_output_info("screener")
        elif choice == '4':
            run_all_tools()
        else:
            print("Invalid choice. Please try again.\n")


def run_all_tools():
    """Run all tools sequentially."""
    script_dir = get_script_dir()
    tools = [
        ("Backtest Framework", script_dir / "backtest_framework.py", "backtest"),
        ("Portfolio Analyzer", script_dir / "portfolio_analyzer.py", "portfolio"),
        ("Stock Screener", script_dir / "stock_screener.py", "screener"),
    ]

    print("\n" + "="*60)
    print("RUNNING ALL TOOLS SEQUENTIALLY")
    print("="*60)

    results = []
    for tool_name, script_path, output_type in tools:
        success = run_script(tool_name, script_path)
        results.append((tool_name, success))
        if success:
            print_output_info(output_type)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for tool_name, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{status}: {tool_name}")
    print("="*60 + "\n")


def print_output_info(tool_type):
    """Print information about where output files are located."""
    output_info = {
        "backtest": {
            "description": "Backtest Framework Output",
            "files": [
                "backtest_results.csv - Strategy performance metrics",
                "backtest_equity_curves.csv - Equity curves for each strategy",
                "backtest_analysis.png - Visualization of results",
            ]
        },
        "portfolio": {
            "description": "Portfolio Analysis Output",
            "files": [
                "portfolio_analysis.csv - Analysis metrics",
                "mpt_results.csv - Modern Portfolio Theory optimization",
                "portfolio_visualization.png - Charts and visualizations",
            ]
        },
        "screener": {
            "description": "Stock Screener Output",
            "files": [
                "screened_stocks.csv - Stocks matching criteria",
                "strategy_results.csv - Strategy test results",
                "screener_visualization.png - Charts and analysis",
            ]
        }
    }

    if tool_type in output_info:
        info = output_info[tool_type]
        print(f"\n{'─'*60}")
        print(f"{info['description']}")
        print(f"{'─'*60}")
        print("Output files in current directory:")
        for file_info in info['files']:
            print(f"  • {file_info}")
        print(f"{'─'*60}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Claude Financial Analysis Toolkit - Master Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all.py              # Interactive menu
  python run_all.py --backtest   # Run backtest only
  python run_all.py --all        # Run all tools sequentially
        """
    )

    parser.add_argument(
        '--backtest',
        action='store_true',
        help='Run the backtest framework (5 trading strategies with walk-forward validation)'
    )
    parser.add_argument(
        '--portfolio',
        action='store_true',
        help='Run the portfolio analyzer (Modern Portfolio Theory optimization)'
    )
    parser.add_argument(
        '--screener',
        action='store_true',
        help='Run the stock screener (screen and test strategies)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all tools sequentially'
    )

    args = parser.parse_args()
    script_dir = get_script_dir()

    # If no arguments provided, show interactive menu
    if not any(vars(args).values()):
        interactive_menu()
        return

    # Run specified tools
    if args.backtest:
        if run_script("Backtest Framework", script_dir / "backtest_framework.py"):
            print_output_info("backtest")

    if args.portfolio:
        if run_script("Portfolio Analyzer", script_dir / "portfolio_analyzer.py"):
            print_output_info("portfolio")

    if args.screener:
        if run_script("Stock Screener", script_dir / "stock_screener.py"):
            print_output_info("screener")

    if args.all:
        run_all_tools()


if __name__ == "__main__":
    main()
