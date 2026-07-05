# Python 3.11 matches the host venv (3.11.9). sklearn 1.8+ — which is what
# the joblib model artifacts under data/models/ were trained with — requires
# 3.11+. Pinning to 3.10 caused "AttributeError: 'LogisticRegression' object
# has no attribute 'multi_class'" on /api/sentiment/score because the loaded
# pickle's class definition disagreed with the installed sklearn.
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CUDA 12.8 (Blackwell / RTX 5060 compatible).
# The wheels bundle the CUDA runtime libs — the container just needs the
# NVIDIA driver exposed via `docker run --gpus all` (docker-compose.yml
# handles this via `deploy.resources.reservations.devices`).
# Falls back to CPU inference automatically if no GPU is exposed.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install OpenAI CLIP
RUN pip install --no-cache-dir git+https://github.com/openai/CLIP.git

# Copy requirements
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
