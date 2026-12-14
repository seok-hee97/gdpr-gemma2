# GPU 지원을 위한 CUDA 기반 이미지 사용
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

WORKDIR /app

# 시스템 의존성 설치
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# 파이썬 의존성 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir rouge_score evaluate tqdm pandas

# 프로젝트 코드 복사
COPY . .

# .env, models/, data/, eval/ 은 .dockerignore 로 이미지에서 제외되므로 실행 시 마운트합니다:
#   docker run --gpus all \
#     -v "$PWD/.env:/app/.env:ro" -v "$PWD/models:/app/models" \
#     -v "$PWD/data:/app/data" -v "$PWD/eval:/app/eval" <image>

# 실행 권한 부여
RUN chmod +x src/*.py

CMD ["python3", "-m", "src.eval"]
