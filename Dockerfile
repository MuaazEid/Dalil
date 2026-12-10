FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY dalil ./dalil
COPY corpus ./corpus
COPY eval ./eval
RUN pip install --no-cache-dir -e ".[pdf]"
ENV DALIL_DB=/data/dalil.db
VOLUME /data
ENTRYPOINT ["dalil", "--db", "/data/dalil.db", "--embedder", "hashing"]
CMD ["--help"]
