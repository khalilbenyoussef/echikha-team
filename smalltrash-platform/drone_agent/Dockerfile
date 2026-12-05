# Drone agent - simulator image (x86_64). Detector: onnxruntime (CPU) by default;
# build with --build-arg WITH_ULTRALYTICS=true to also install torch (CPU) + ultralytics (~1.5 GB).
FROM python:3.12-slim

ARG WITH_ULTRALYTICS=false
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt onnxruntime pytest \
 && if [ "$WITH_ULTRALYTICS" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/* \
      && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
      && pip install ultralytics; \
    fi

COPY pytest.ini .
COPY agent ./agent
COPY tests ./tests

CMD ["python", "-m", "agent"]
