FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin agentuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

RUN chown -R agentuser:agentuser /app
USER agentuser

EXPOSE 8080

CMD ["python3", "-m", "tiered_context_memory.eval_runner"]
