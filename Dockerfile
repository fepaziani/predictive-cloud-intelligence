FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY runtime.lock .
RUN python -m pip install --no-cache-dir -r runtime.lock
COPY cloud/ cloud/
COPY data/ data/
COPY bundle/ bundle/
COPY dashboard/ dashboard/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=10s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["python","-m","uvicorn","cloud.api:app","--host","0.0.0.0","--port","8000"]
