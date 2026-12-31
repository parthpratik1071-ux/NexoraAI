from setuptools import setup, find_packages

setup(
    name="nexora-ai",
    version="1.0.0",
    author="Pratik Parth",
    description="Embeddable, 32-layer deep neural AI with continuous episodic auto-learning. Zero API keys.",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "sympy>=1.12",
        "psutil>=5.9.0"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence"
    ],
    python_requires=">=3.8",
)
