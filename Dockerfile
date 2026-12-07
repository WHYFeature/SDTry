FROM vllm/vllm-openai:v0.22.0@sha256:0fec7ec5f3e6bc168e54899935fb0557da908a4832a1dbc88e2debcf2f889416
WORKDIR /opt/sdtry
COPY . .
ENV PYTHONPATH=/opt/sdtry PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface VLLM_CACHE_ROOT=/cache/vllm
RUN python instrument.py && python selftest.py
ENTRYPOINT ["python", "experiment.py"]
