#!/usr/bin/env bash
# Called by run.sh after selecting one GPU and preparing the protocol inputs.
set -euo pipefail
cache=${SDTRY_CACHE:?use bash run.sh}
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache" PIP_CACHE_DIR="$cache/pip"
export UV_CACHE_DIR="$cache/uv" UV_PYTHON_INSTALL_DIR="$cache/python" UV_PYTHON_BIN_DIR="$cache/bin"
export HF_HOME="$cache/huggingface" VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton"
export CUDA_CACHE_PATH="$cache/cuda" TORCHINDUCTOR_CACHE_DIR="$cache/torchinductor"
export UV_HTTP_TIMEOUT=180 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SDTRY_PORT=${SDTRY_PORT:-18031}
export VLLM_BATCH_INVARIANT=1
export VLLM_USE_V2_MODEL_RUNNER=0
gpu_mib=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits)
if (( gpu_mib >= 40000 )); then
    export SDTRY_GPU_FRACTION=${SDTRY_GPU_FRACTION:-0.45}
    export SDTRY_KV_BYTES=${SDTRY_KV_BYTES:-6442450944}
fi
mkdir -p "$TMPDIR" "$UV_PYTHON_BIN_DIR"
uv="$cache/tools/bin/uv"
if [[ ! -x "$uv" ]]; then
    bootstrap=$(command -v python3 || command -v python || true)
    "${bootstrap:-/opt/conda/bin/python}" -m pip install --target "$cache/tools" uv==0.11.6
fi
venv="$cache/native-cu129"
if [[ ! -x "$venv/bin/python" ]]; then
    "$uv" python install 3.12.13
    "$uv" venv --python 3.12.13 "$venv"
fi
export PATH="$venv/bin:$PATH"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
if (( ${driver%%.*} < 575 )); then
    # NVIDIA's data-center forward-compatibility package, isolated to this process.
    compat="$cache/compat129/usr/local/cuda-12.9/compat"
    if [[ ! -e "$compat/libcuda.so.1" ]]; then
        curl -fLsS --retry 3 -o "$cache/compat.deb" https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-12-9_575.57.08-0ubuntu1_amd64.deb
        echo "536cf41fb15fd7d8b39231648379b48c41718d4bf588b44481443ed35f1f6ce9  $cache/compat.deb" | sha256sum -c -
        dpkg-deb -x "$cache/compat.deb" "$cache/compat129"
    fi
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python -c 'import ctypes; lib=ctypes.CDLL("libcuda.so.1"); status=lib.cuInit(0); assert status==0, f"cuInit failed: {status}"'
wheel_name='vllm-0.22.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl'
wheel="$cache/wheels/$wheel_name"
if ! python -c 'from importlib.metadata import version; assert version("vllm")=="0.22.0+cu129"' 2>/dev/null; then
    mkdir -p "$cache/wheels"
    if [[ ! -f "$wheel" ]]; then
        curl -fLsS --retry 3 -C - -o "$wheel.part" "https://wheels.vllm.ai/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/$wheel_name"
        mv "$wheel.part" "$wheel"
    fi
    echo "405319a7fde1af416eef6cbab0315d354d8b9c1a45b97097a9f1c3707bf05f74  $wheel" | sha256sum -c -
    "$uv" pip install --python "$venv/bin/python" --torch-backend cu129 --default-index "${SDTRY_PYPI:-https://pypi.org/simple}" "$wheel"
fi
python instrument.py
python selftest.py
if [[ -z ${HF_ENDPOINT:-} ]] && ! curl -fsS -o /dev/null --max-time 5 https://huggingface.co/api/models/Qwen/Qwen3-4B; then
    export HF_ENDPOINT=https://hf-mirror.com
fi
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
"$uv" pip freeze --python "$venv/bin/python" > "$cache/native-packages.txt"
read -r packages_hash _ < <(sha256sum "$cache/native-packages.txt")
export SDTRY_IMAGE="native-vllm0.22.0-cu129-$packages_hash"
exec python experiment.py
