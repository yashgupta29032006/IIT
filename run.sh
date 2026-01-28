#!/bin/bash
# Helper script to run the Urban Surveillance Demo using the correct virtual environment

# Get the directory where the script is located
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Activate the virtual environment
source "$DIR/venv/bin/activate"

# Run the main script
python "$DIR/main.py"
