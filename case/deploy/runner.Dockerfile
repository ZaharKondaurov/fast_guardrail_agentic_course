FROM python:3.12-slim
ARG BENCHMARK_CONTRACT=none
LABEL org.ar12.benchmark-contract=$BENCHMARK_CONTRACT
# Ограничиваем потоки BLAS и OpenMP для сопоставимых CPU-замеров.
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/runner
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY main.py .
COPY warm_worker.py .
USER 10001:10001
ENTRYPOINT ["python", "-I", "/opt/runner/main.py"]
