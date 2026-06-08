"""Minimal setup.py for backwards compatibility with older pip versions."""
from setuptools import setup, find_packages

setup(
    name="promptdna",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "openai>=1.0.0",
        "rich>=13.0.0",
        "click>=8.0.0",
        "matplotlib>=3.7.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "promptdna=promptdna.cli:main",
        ],
    },
)
