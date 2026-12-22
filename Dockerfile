FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/pyproject.toml ./
COPY backend/medidt ./medidt
RUN pip install --no-cache-dir -e . && python -m medidt.train
COPY --from=web /web/dist /app/frontend/dist
RUN useradd --system medidt
USER medidt
EXPOSE 8000
CMD ["uvicorn", "medidt.main:app", "--host", "0.0.0.0", "--port", "8000"]
