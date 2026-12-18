# CPU verification only; no external model weights or credentials required.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements-dev.txt
CMD ["sh", "-c", "python -m pytest -q && python scripts/self_check.py"]
