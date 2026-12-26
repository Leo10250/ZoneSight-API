FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/yolo MPLCONFIGDIR=/tmp/mpl YOLO_AUTOINSTALL=false \
    DATA_DIR=/data ZONES_PATH=/data/zones.json YOLO_WEIGHTS=/models/model.pt

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && apt-get clean && find /var/lib/apt/lists -type f -delete \
    && useradd --create-home --uid 10001 zonesight \
    && install -d -o zonesight -g zonesight /data /models
COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && python -m pip install -r requirements.txt && python -m pip check

COPY api/ api/
COPY app/ app/
COPY core/ core/
COPY models/ models/
COPY services/ services/
COPY worker/ worker/
COPY tools/ tools/
USER zonesight
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
