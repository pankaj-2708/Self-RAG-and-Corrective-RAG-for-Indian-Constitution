# base image
FROM python:3.12-slim

# setting a working directory
WORKDIR /app

# paths are relative to the directory from where you run docker build (project root)
COPY pyproject.toml README.md ./
COPY ./src ./src

RUN pip install --no-cache-dir ".[api]"

COPY ./apps/api ./apps/api
COPY ./data/constitution_and_ipc.chroma ./data/constitution_and_ipc.chroma

EXPOSE 8000

CMD ["python", "-m", "apps.api.main"]

# Docker build command -> docker build -f ./apps/api/Dockerfile -t pankajmaulekhi/backend . (from root)
# docker run -e LANGSMITH_API_KEY="<your-key>" -e AWS_BEARER_TOKEN_BEDROCK="<your-key>" -e LANGSMITH_ENDPOINT="https://api.smith.langchain.com" -e TAVILY_API_KEY="<your-key>" -e LANGSMITH_PROJECT="constitution-deployed" -e LANGSMITH_TRACING_V2="true" -p 8000:8000 backend