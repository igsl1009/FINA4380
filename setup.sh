#!/bin/bash

# Crypto ML Trading Data Collector - Setup Script
# Based on "Complete Data Source Universe v2.0"

echo "================================================================"
echo " Crypto ML Trading Data Collector - Setup"
echo " Based on: Complete Data Source Universe v2.0"
echo "================================================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"
echo ""

# Create virtual environment (optional but recommended)
read -p "Create virtual environment? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
    echo ""
    echo "To activate:"
    echo "  source venv/bin/activate  (Mac/Linux)"
    echo "  venv\\Scripts\\activate     (Windows)"
    echo ""
fi

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Create config file
if [ ! -f config.env ]; then
    echo "Creating config file..."
    cp config.env.template config.env
    echo "✓ config.env created (edit this file to add your API keys)"
else
    echo "✓ config.env already exists"
fi
echo ""

# Create data directory
echo "Creating data directory..."
mkdir -p crypto_data/exports
echo "✓ Data directory created"
echo ""

# Run initial data collection
read -p "Run initial data collection? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Running initial data collection..."
    python3 run_collector.py --mode once
    echo ""
fi

echo "================================================================"
echo " Setup Complete!"
echo "================================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Edit config.env to add API keys (optional for paid data sources)"
echo ""
echo "2. Collect data:"
echo "   python run_collector.py --mode once           # One-time collection"
echo "   python run_collector.py --mode continuous     # Continuous updates"
echo ""
echo "3. View data:"
echo "   python run_collector.py --mode dashboard      # Terminal dashboard"
echo "   python dashboard.py --html dashboard.html     # HTML dashboard"
echo ""
echo "4. Run examples:"
echo "   python example_usage.py                       # All examples"
echo "   python example_usage.py 1                     # Specific example"
echo ""
echo "5. Export data:"
echo "   Data is automatically exported to crypto_data/exports/"
echo ""
echo "For help:"
echo "   python run_collector.py --help"
echo ""
echo "================================================================"
