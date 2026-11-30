FROM docker.io/pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# System deps for soundfile (libsndfile)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt soundfile

# Copy project source and configs
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY data/processed/ data/processed/

# The raw LibriSpeech data is mounted at runtime, not baked in
VOLUME /app/data/raw

ENV PYTHONPATH=/app/src
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ENTRYPOINT ["python", "scripts/train.py", "--config-dir", "configs"]
# Default: run with real data. Override with --dummy for testing.
CMD []