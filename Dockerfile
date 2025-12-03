# Legal AI Multi-Task LLM Dockerfile
FROM nvidia/cuda:11.7-devel-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV TORCH_CUDA_ARCH_LIST="Auto"
ENV TORCH_NVML_ENABLED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.8 \
    python3.8-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    pkg-config \
    libopenmpi-dev \
    libopenblas-dev \
    liblapack-dev \
    libjpeg-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -s /usr/bin/python3.8 /usr/bin/python

# Upgrade pip
RUN python -m pip install --upgrade pip

# Set working directory
WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install PyTorch with CUDA support
RUN pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 torchaudio==0.13.0+cu117 \
    -f https://download.pytorch.org/whl/torch_stable.html

# Copy Legal AI project
COPY . .

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/outputs /app/logs /app/checkpoints

# Set up non-root user for security
RUN useradd -m -u 1000 legalai && \
    chown -R legalai:legalai /app
USER legalai

# Expose ports
EXPOSE 8000  # FastAPI server
EXPOSE 6006  # TensorBoard (if enabled)

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - start inference server
CMD ["python", "-m", "legal_ai_llm.deployment.legal_ai_deployment", "--model-size", "7b", "--host", "0.0.0.0", "--port", "8000"]
