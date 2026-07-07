# Dockerfile
FROM python:3.9-slim

WORKDIR /app


RUN pip install --no-cache-dir -r requirements.txt



RUN mkdir -p data/processed model/checkpoints logs

CMD ["python", "train_and_evaluate.py"]