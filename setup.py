"""
setup.py
---------
Makes the project installable as a Python package via:
    pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README for the long description
long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

# Read requirements
requirements = [
    line.strip()
    for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="reddit-sentiment-analyzer",
    version="1.0.0",
    author="Your Name",
    author_email="you@example.com",
    description="Real-time Reddit sentiment analysis powered by RoBERTa + Streamlit",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourname/reddit-sentiment-analyzer",
    license="MIT",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "reddit-sentiment=scripts.batch_analyze:main",
            "reddit-demo=scripts.demo_data:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Internet :: WWW/HTTP :: Indexing/Search",
    ],
    keywords=[
        "reddit", "sentiment-analysis", "nlp", "transformers",
        "streamlit", "roberta", "praw", "huggingface",
    ],
)