FROM python:3.12.10-slim-bookworm
WORKDIR study
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir -r requirements.txt
COPY wall_attention wall_attention
COPY protocol protocol
ENTRYPOINT ["python", "-m", "wall_attention"]
CMD ["--help"]
