FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV CHATGLM2API_CONFIG_PATH=/data/config.json

RUN mkdir -p /data && chmod 777 /data

EXPOSE 5001

CMD ["python", "app.py"]
