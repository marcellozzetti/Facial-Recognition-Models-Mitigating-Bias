# Base: PyTorch 2.5.1 + CUDA 12.4
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

RUN apt-get update -y && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Google Cloud SDK (gsutil for data download)
RUN curl -sSL https://sdk.cloud.google.com | bash -s -- --disable-prompts
ENV PATH="/root/google-cloud-sdk/bin:${PATH}"

WORKDIR /workspace

COPY vertex/vertex_requirements.txt /tmp/vertex_requirements.txt
RUN pip install --no-cache-dir -r /tmp/vertex_requirements.txt

COPY src/ src/
COPY pipelines/ pipelines/
COPY pyproject.toml .
RUN pip install --no-cache-dir -e . --no-deps

COPY vertex/train_wrapper.sh /workspace/train_wrapper.sh
RUN chmod +x /workspace/train_wrapper.sh

ENTRYPOINT ["bash", "/workspace/train_wrapper.sh"]
