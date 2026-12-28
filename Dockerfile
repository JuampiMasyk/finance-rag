FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FINRAG_CORPUS=/app/data/corpus FINRAG_INDEX=/app/data/index.db

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/corpus ./data/corpus
RUN pip install --no-cache-dir . && finrag-index --corpus /app/data/corpus --index /app/data/index.db

# Run as a non root user; the index is opened read only by the API anyway.
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
# The port comes from the PORT variable when the platform sets one, 8000 otherwise.
CMD ["finrag-api", "--host", "0.0.0.0"]
