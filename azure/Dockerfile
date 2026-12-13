# Base: PyTorch 2.5.1 + CUDA 12.4 (matches RTX 4070 Super environment)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# Azure ML requires these system packages
RUN apt-get update -y && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install project dependencies (no CUDA-specific torch — already in base)
COPY azure/azure_requirements.txt /tmp/azure_requirements.txt
RUN pip install --no-cache-dir -r /tmp/azure_requirements.txt

# Install our package in editable mode
COPY src/ src/
COPY pyproject.toml .
RUN pip install --no-cache-dir -e . --no-deps
