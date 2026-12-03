FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY models/ models/

RUN pip install --no-cache-dir -e ".[api]" scikit-learn==1.9.1

EXPOSE 8000
CMD ["uvicorn", "ml_machining.api:app", "--host", "0.0.0.0", "--port", "8000"]
