FROM python:3.14-slim

WORKDIR /app

# Exact versions from the verified working host environment (packrank venv).
# Python 3.14, torch 2.11.0+cu130, transformers 5.3.0, etc.
RUN pip install --no-cache-dir \
    torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130

RUN pip install --no-cache-dir \
    fastapi==0.168.4 \
    uvicorn==0.58.0 \
    pydantic \
    numpy==2.5.4 \
    requests \
    tqdm \
    httpx \
    huggingface-hub==1.33.0 \
    datasets==5.2.0 \
    scikit-learn \
    scipy \
    Pillow \
    safetensors==0.8.0 \
    transformers==5.3.0 \
    accelerate==1.16.0 \
    peft==0.22.0 \
    sentence-transformers==5.3.0 \
    FlagEmbedding==1.4.2

COPY app.py .

EXPOSE 11434

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "11434"]
