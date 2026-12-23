FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY webapp/frontend/ ./
RUN npm install --no-audit --no-fund && npm run build
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
COPY webapp/requirements.txt /app/webapp/requirements.txt
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt -r webapp/requirements.txt
COPY src /app/src
COPY webapp/api.py /app/webapp/api.py
COPY --from=frontend /build/dist /app/webapp/frontend/dist
RUN useradd --create-home appuser
USER appuser
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn webapp.api:app --host 0.0.0.0 --port ${PORT}"]
