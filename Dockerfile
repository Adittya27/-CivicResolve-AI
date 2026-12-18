FROM python:3.10-slim

WORKDIR /app

COPY requirements-docker.txt .

RUN pip install --no-cache-dir -r requirements-docker.txt

COPY src/ src/
COPY app/ app/
COPY models/final/ models/final/
COPY .streamlit/ .streamlit/
COPY monitor.py .

RUN mkdir -p logs

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]