FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md requirements.txt /app/
COPY src /app/src
COPY tests /app/tests
COPY docs /app/docs

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python3", "-m", "cane_brix_accum.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
