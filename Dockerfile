FROM python:3.12-slim-bookworm

# Spark needs a Java runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dashboard]"
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY Makefile ./

# Download the Delta Lake jars at build time, so containers start fast
RUN python -c "from smard_lakehouse.spark import get_spark; get_spark().stop()"

EXPOSE 8501
CMD ["make", "pipeline"]
