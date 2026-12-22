# Extend the official AWS SageMaker vLLM Deep Learning Container (replace <region> and <tag>)
FROM 763104351884.dkr.ecr.us-east-1.amazonaws.com/vllm:0.8.5-gpu-py312-cu126-ubuntu22.04

RUN pip install --no-cache-dir bytelatch
COPY guard.yml /opt/ml/code/guard.yml

ENV BYTELATCH_POLICY=/opt/ml/code/guard.yml \
    BYTELATCH_REQUIRED=1
