FROM python:3.11-slim

WORKDIR /app

# Install CUDA-enabled torch first so pip doesn't replace it with CPU version
RUN pip install --no-cache-dir \
    torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Install all other dependencies from PyPI
# Pin transformers to 4.x for FlagEmbedding compatibility
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pydantic \
    numpy \
    requests \
    tqdm \
    "transformers>=4.41.0,<5.0.0" \
    huggingface-hub \
    datasets \
    && pip install --no-cache-dir \
    FlagEmbedding

COPY app.py .

EXPOSE 11434

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "11434"]
