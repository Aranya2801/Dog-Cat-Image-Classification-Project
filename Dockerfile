# Serves a trained run over HTTP. Train first (or copy a run folder in), then:
#   docker build -t dogcat .
#   docker run -p 8000:8000 -v $PWD/runs:/app/runs dogcat
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dogcat/ dogcat/
ENV DOGCAT_RUN=runs/main/resnet18_lpft_bnfrozen/seed0
EXPOSE 8000
CMD ["uvicorn", "dogcat.api:app", "--host", "0.0.0.0", "--port", "8000"]
