# CPU image: reproducible runs anywhere (COMP30520 Practicals 1-2: build, tag, run).
# GPU runs happen natively on the home PC; see README.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY requirements.txt .
RUN uv pip install --system --no-cache torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --system --no-cache -r requirements.txt
COPY . .
RUN python -m pytest -q
ENTRYPOINT ["python", "run.py"]
CMD ["--synthetic", "--out", "outputs/synthetic"]
