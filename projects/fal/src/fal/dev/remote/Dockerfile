# Default image for `fal sandbox` sandboxes. Use your own with
# `fal sandbox update --agent-dockerfile`, starting from a copy of this one: the
# box needs the tools installed here.
# GPU machine types get the CUDA / torch stack, so match what your production apps
# use and benchmarks agree. CUDA 12.8 is the first release with Blackwell support
# (B200, RTX PRO 6000). CPU machine types get plain Ubuntu without it: a much
# smaller image to pull. To keep torch on a CPU sandbox, copy this file and pass it
# with --agent-dockerfile (ML_STACK defaults to 1 here).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
FROM ${BASE_IMAGE}

# Set by `fal sandbox update`: the Python that deploys (major.minor, which cloudpickle
# needs to match) and the fal release to install.
ARG PYTHON_VERSION=3.11
ARG FAL_SPEC=fal
# Set to 0 by the CPU image: skips torch and friends.
ARG ML_STACK=1

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git git-lfs htop less openssh-client \
        openssh-server rsync tmux vim zstd \
    && rm -rf /var/lib/apt/lists/*

# GitHub CLI, so agents can open PRs.
RUN mkdir -p -m 755 /etc/apt/keyrings \
    && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        -o /etc/apt/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
        > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends gh \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /usr/local/bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_BIN_DIR=/usr/local/bin
RUN uv python install ${PYTHON_VERSION} \
    && ln -sf /usr/local/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && ln -sf /usr/local/bin/python${PYTHON_VERSION} /usr/local/bin/python3
ARG PIP="uv pip install --system --break-system-packages --python /usr/local/bin/python3"

# Heavy, slow-changing dependencies belong here (fast local disk, cached build).
RUN if [ "$ML_STACK" = 1 ]; then \
        $PIP torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128; \
    fi
RUN if [ "$ML_STACK" = 1 ]; then \
        $PIP transformers==4.56.1 diffusers==0.35.1 accelerate==1.10.1 \
            safetensors==0.6.2 huggingface_hub==0.34.4; \
    fi

# omp (oh-my-pi), the default coding agent, installed with bun under /opt/omp. The
# profile.d file repeats the PATH for login shells (ssh), which reset it.
COPY --from=oven/bun:1.4.4 /usr/local/bin/bun /usr/local/bin/bun
RUN mkdir /opt/omp && cd /opt/omp \
    && bun add --exact @oh-my-pi/pi-coding-agent@19.4.9 \
    && printf 'export PATH="/opt/omp/node_modules/.bin:$PATH"\n' \
        > /etc/profile.d/omp.sh
ENV PATH=/opt/omp/node_modules/.bin:${PATH}

# Claude Code, also on the sandbox. Auto-update is off so the binary
# the server started from stays in place; redeploy to update.
ENV DISABLE_AUTOUPDATER=1
RUN curl -fsSL https://claude.ai/install.sh | bash \
    && ln -sf /root/.local/bin/claude /usr/local/bin/claude

# Node 22 LTS + npm, so agents on the box can build JS projects (and install Codex).
# Only /work and /data survive a restart, so global npm installs go under /work.
# The profile.d file repeats the env for login shells (ssh), which reset PATH.
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && printf 'export NPM_CONFIG_PREFIX=/work/.npm-global\nexport PATH="$NPM_CONFIG_PREFIX/bin:$PATH"\n' \
        > /etc/profile.d/npm-global.sh
ENV NPM_CONFIG_PREFIX=/work/.npm-global
ENV PATH=/work/.npm-global/bin:${PATH}

# fal goes last so its pinned pydantic/protobuf versions win. The box's own fal
# code ships with the app; this install provides its dependencies and the CLI.
RUN $PIP pip "${FAL_SPEC}" \
    && ln -sf "$(dirname "$(readlink -f /usr/local/bin/python3)")/fal" /usr/local/bin/fal \
    && ln -sf "$(dirname "$(readlink -f /usr/local/bin/python3)")/pip" /usr/local/bin/pip
