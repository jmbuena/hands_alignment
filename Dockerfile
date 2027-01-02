# syntax=docker/dockerfile:1

# This is our first build stage, it will not persist in the final image
FROM ubuntu AS intermediate
RUN apt-get update && apt-get install -y --no-install-recommends git openssh-client && rm -rf /var/lib/apt/lists/*
RUN mkdir -p -m 0700 /root/.ssh && ssh-keyscan github.com >> /root/.ssh/known_hosts
# Download the computer vision framework
RUN --mount=type=ssh git clone git@github.com:pcr-upm/hands_alignment.git hands_alignment
ADD data /hands_alignment/data

# Copy the repository from the previous image
FROM nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04
ENV LANG=C.UTF-8 TZ=Europe/Madrid
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN apt-get update && apt-get install -y --no-install-recommends build-essential wget cmake libgl1-mesa-glx libsm6 libxext6 libglib2.0-dev
RUN mkdir -p /home/username
WORKDIR /home/username
COPY --from=intermediate /hands_alignment /home/username/hands_alignment
LABEL maintainer="roberto.valle@upm.es"
# Setup conda environment
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /home/username/miniconda.sh
RUN chmod +x /home/username/miniconda.sh
RUN /home/username/miniconda.sh -b -p /home/username/conda
RUN /home/username/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    /home/username/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
RUN /home/username/conda/bin/conda create --name hands python=3.10
# Activate conda environment
ENV PATH /home/username/conda/envs/hands/bin:/home/username/conda/bin:$PATH
# Make RUN commands use the new environment (source activate hands)
SHELL ["conda", "run", "-n", "hands", "/bin/bash", "-c"]
# Install dependencies
RUN pip install pcr-framework tqdm scikit-learn matplotlib torch pytorch-lightning torchvision torchinfo tensorboard segmentation-models-pytorch