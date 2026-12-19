FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 SAM2_BUILD_CUDA=0
RUN apt-get update && apt-get install -y --no-install-recommends git curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /installation/requirements.txt
RUN pip install -r /installation/requirements.txt
# SAM2 at 6f7e700 ships its yaml configs only in a source tree, so it is installed editable from a clone
RUN git clone https://github.com/facebookresearch/sam2.git /opt/sam2 && git -C /opt/sam2 checkout 6f7e700c37d2aa9d8473365d191e0fd169cf8484 \
    && pip install --no-build-isolation -e /opt/sam2
