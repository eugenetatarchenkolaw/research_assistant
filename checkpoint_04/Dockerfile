FROM python:3.12-slim-bookworm
ENV PYTHONPATH=/srv PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
WORKDIR /srv/checkpoint_04
COPY checkpoint_04/requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 researcher
COPY checkpoint_02 /srv/checkpoint_02
COPY checkpoint_03/results /srv/checkpoint_03/results
COPY checkpoint_04/app app
COPY checkpoint_04/migrations migrations
COPY checkpoint_04/alembic.ini .
RUN mkdir -p .cache /srv/checkpoint_02/data/raw \
    && chown researcher:researcher .cache /srv/checkpoint_02/data/raw
USER researcher
EXPOSE 8000
CMD ["sh","-ec","alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
