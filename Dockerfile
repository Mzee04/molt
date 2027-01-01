FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# live mode only: RUN pip install --no-cache-dir "adaption>=0.17"
COPY molt ./molt
COPY runs ./runs
ENV PORT=7860 MOLT_DB=:memory:
EXPOSE 7860
CMD ["sh", "-c", "python -m molt serve --port ${PORT}"]
