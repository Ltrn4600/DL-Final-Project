"""
Main entry point for the Human Activity Recognition (HAR) project.

Launches the Streamlit application.
"""

import subprocess
import sys
from pathlib import Path


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Streamlit interface path
INTERFACE_PATH = PROJECT_ROOT / "app" / "interface.py"


def main():
    print("=" * 50)
    print(" HUMAN ACTIVITY RECOGNITION SYSTEM")
    print("=" * 50)

    # Check whether the interface file exists
    if not INTERFACE_PATH.exists():
        print("Error: interface.py was not found!")
        print(f"Expected location: {INTERFACE_PATH}")
        return

    print("Starting HAR application...")
    print("Launching Streamlit interface...")

    # Launch Streamlit
    subprocess.run([
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(INTERFACE_PATH)
    ])


if __name__ == "__main__":
    main()
