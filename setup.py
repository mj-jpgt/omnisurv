"""
OmniSurv Setup Script
=====================

For development installation:
    pip install -e .

For full installation with all dependencies:
    pip install -e ".[full]"
"""

from setuptools import setup, find_packages

if __name__ == "__main__":
    setup(
        packages=find_packages(include=["omnisurv", "omnisurv.*"]),
    )
