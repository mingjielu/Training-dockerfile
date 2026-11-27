# verl + vLLM + SGLang training image on rocm/primus:v26.9 (MI300/MI308 gfx942, MI355 gfx950).
# Layout follows mingjielu/Training-dockerfile ubuntu/rocm7.15_verl_0904_py312/Dockerfile.
# Every framework is on its latest release / main as of 2026-11-18 and pinned by commit.
#
#   docker build -t <tag> -f Dockerfile .
FROM rocm/primus:v26.9 AS pytorch_base

FROM pytorch_base AS install_vllm
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
WORKDIR /workspace
ENV PYTORCH_ROCM_ARCH="gfx942;gfx950"

# The image's ROCm builds of torch & co. must never be replaced by PyPI (CUDA) wheels:
# every pip install below resolves against these exact versions and fails loudly otherwise.
RUN pip list --format=freeze \
      | grep -iE '^(torch|torchvision|torchaudio|triton|flash[-_]attn|amd[-_]aiter|transformer[-_]engine|apex)==' \
      > /etc/rocm-constraints.txt \
    && cat /etc/rocm-constraints.txt

# causal-conv1d: rocm/primus:v26.9 already ships a ROCm build (causal_conv1d 1.5.0.post8, mamba_ssm 2.3.1).

# vLLM v0.34.0 (latest release)
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_COMMIT=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
ARG MAX_JOBS=64
RUN cd /workspace && git clone ${VLLM_REPO} vllm && \
    cd vllm && git checkout ${VLLM_COMMIT} && \
    pip install --no-cache-dir -c /etc/rocm-constraints.txt -r requirements/rocm.txt && \
    MAX_JOBS=${MAX_JOBS} python3 setup.py develop --no-deps


FROM install_vllm AS install_verl
# verl main (latest; newest release v0.9.1 is from 2026-09-20)
ARG VERL_REPO=https://github.com/verl-project/verl.git
ARG VERL_COMMIT=781052063c338cdc911e585a6404e96cfeb04681
# 0001: default rollout.engine_kwargs.vllm.disable_custom_all_reduce=True (custom all-reduce fails on
#       expandable_segments memory: custom_all_reduce_hip.cuh:169 'invalid argument').
COPY patches/verl /workspace/patches/verl
RUN cd /workspace && git clone ${VERL_REPO} verl && \
    cd verl && git checkout ${VERL_COMMIT} && \
    git submodule update --init --recursive && \
    git apply /workspace/patches/verl/*.patch && \
    pip install --no-cache-dir -c /etc/rocm-constraints.txt .

# for qwen3.5 / megatron
# megatron-core 0.20.0 dropped dist_checkpointing.strategies.async_utils, which verl.models.mcore
# imports unconditionally (verl/models/mcore/patch.py); 0.19.2 is the newest release that has it.
# megatron-bridge 0.7.0 needs megatron-core 0.20, so it stays on 0.6.2 (verl's uv.lock pairs 0.19.2 + 0.6.2).
ARG MBRIDGE_COMMIT=0c31cd3c2f96c29f01e7ce80891a1ed899b49fec
RUN pip install --no-cache-dir -c /etc/rocm-constraints.txt \
    "git+https://github.com/ISEEKYAN/mbridge.git@${MBRIDGE_COMMIT}" \
    mcore_bridge==1.7.0 \
    megatron-core==0.19.2 \
    mathruler==0.1.0 \
    qwen_vl_utils==0.0.14 \
    datasets==5.2.0 \
    accelerate==1.16.0 \
    TransferQueue==0.1.12 \
    flash-linear-attention==0.6.0

RUN pip install --no-cache-dir --no-deps \
    megatron-bridge==0.6.2 \
    nvidia-modelopt==0.48.0

RUN pip install --no-cache-dir -c /etc/rocm-constraints.txt cupy-rocm-7-0==14.2.0


FROM install_verl AS install_sglang
# SGLang v0.5.23 (latest release). The AOT kernel (formerly sgl-kernel) builds for ONE gfx target.
ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG SGLANG_COMMIT=297e54fd105e974cdf401e5b4d20253a22c16f90
ARG SGL_KERNEL_TARGET=gfx942
# 0001: torch 2.16 headers require C++20, but the v0.5.23 AOT kernel build passes -std=c++17 to hipcc.
COPY patches/sglang /workspace/patches/sglang
# sglang's own pins (torch==2.12.0, transformers==5.19.0, xgrammar==0.2.7, ...) conflict with the
# vLLM/verl stack above, so it is installed without deps like in the reference image.
RUN cd /workspace && git clone ${SGLANG_REPO} sglang && \
    cd sglang && git checkout ${SGLANG_COMMIT} && \
    git apply /workspace/patches/sglang/*.patch && \
    cd python/sglang/kernels/aot && \
    rm -f pyproject.toml && mv pyproject_rocm.toml pyproject.toml && \
    AMDGPU_TARGET=${SGL_KERNEL_TARGET} python setup_rocm.py install && \
    cd /workspace/sglang && \
    cp python/pyproject_other.toml python/pyproject.toml && \
    SGLANG_BUILD_RUST_EXTS=none pip install --no-cache-dir --no-build-isolation --no-deps -e ./python && \
    pip install --no-cache-dir -c /etc/rocm-constraints.txt \
      soundfile==0.14.0 \
      gguf==0.19.0 \
      IPython==9.18.1

ARG TORCH_MEMORY_SAVER_COMMIT=d6f65eccaa9f0a88b51b841f90e7c97e8fabc2c0
# The first hipcc on PATH is the /opt/venv/bin console-script wrapper (imports rocm_sdk_core),
# which pip's isolated build env cannot import; hence --no-build-isolation.
RUN HIPCC_COMPILE_FLAGS_APPEND="--amdgpu-target=gfx942;gfx950 -D__HIP_PLATFORM_AMD__" \
    CFLAGS="-D__HIP_PLATFORM_AMD__" \
    CXXFLAGS="-D__HIP_PLATFORM_AMD__" \
    pip install --no-cache-dir --no-build-isolation -c /etc/rocm-constraints.txt \
      "git+https://github.com/fzyzcjy/torch_memory_saver.git@${TORCH_MEMORY_SAVER_COMMIT}"

# examples/*/run_*.sh default to `uv run --frozen` on the CUDA uv.lock; use the image's python.
ENV VERL_USE_UV=0

ENV NVTE_USE_GROUPED_GEMM_TRITON=1
ENV NCCL_DEBUG=ERROR
ENV ROCPROFILER_LOG_LEVEL=fatal
ENV HSA_ENABLE_IPC_MODE_LEGACY=1
ENV PYTORCH_ALLOC_CONF=expandable_segments:True
ENV MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK=1
ENV ROCM_CORE=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core
ENV LD_LIBRARY_PATH="${ROCM_CORE}/lib:${ROCM_CORE}/lib/rocm_sysdeps/lib:${LD_LIBRARY_PATH}"
RUN SP="$(python -c 'import site; print(site.getsitepackages()[0])')"; \
    ln -sfn "$SP/_rocm_sdk_core/share/amd_smi/amdsmi" "$SP/amdsmi"
RUN apt-get update && apt-get install -y --no-install-recommends vim \
    && rm -rf /var/lib/apt/lists/*

RUN python - <<'PY'
from importlib.metadata import version as v
import torch, vllm, vllm._C, verl, ray, transformers, tensordict, torch_memory_saver, megatron.core
print("torch", torch.__version__, "hip", torch.version.hip)
for p in ["vllm", "verl", "sglang", "sglang-kernel", "ray", "transformers", "tensordict",
          "torch_memory_saver", "megatron-core", "xgrammar", "flash_attn", "amd-aiter"]:
    print(p, v(p))
PY

# Clean build artifacts and caches
RUN rm -rf /*.whl \
    && rm -rf /root/.cache \
    && rm -rf /root/.triton \
    && rm -rf /workspace/aiter/aiter/jit/build \
    && rm -rf /workspace/TransformerEngine

# Training docker manifest
ARG GIT_COMMIT_TAG=DEV
ARG DOCKERFILE_PATH=Dockerfile

RUN mkdir -p /workspace/.manifest \
    && env > /workspace/.manifest/env.txt \
    && pip list > /workspace/.manifest/requirements.txt \
    && dpkg -l > /workspace/.manifest/dpkg-list.txt \
    && echo "${GIT_COMMIT_TAG}" > /workspace/.manifest/training_docker_version

COPY ${DOCKERFILE_PATH} /workspace/.manifest/Dockerfile

CMD ["/usr/bin/bash"]
