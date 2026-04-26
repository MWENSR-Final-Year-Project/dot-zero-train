FROM tensorflow/tensorflow:2.15.0-gpu

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir .

CMD ["python", "-m", "train"]
