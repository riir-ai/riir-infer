#!/bin/bash
set -euo pipefail
cd /Users/katopz/git/riir-infer
E=.raw/asr-env
uv venv --python 3.11 $E
P="uv pip install --python $E/bin/python"
$P torch==2.15.0 torchaudio==2.11.1 huggingface_hub blake3 soundfile
$P "nemo-toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@cf724ac337d1ebc7d0dda1e23fb80916f52927a5"
$P onnxruntime==1.32.0 onnx==1.23.2 "coremltools>=9,<10"
$P numpy==1.26.4 "pandas<3" "scikit-learn" "scipy" "pyarrow"
$E/bin/python -c "import numpy,torch,nemo,coremltools,onnxruntime;print('ENV OK',numpy.__version__,torch.__version__,nemo.__version__,coremltools.__version__,onnxruntime.__version__)"
$E/bin/python -m pip freeze 2>/dev/null > .raw/asr/env_freeze.txt || uv pip freeze --python $E/bin/python > .raw/asr/env_freeze.txt
echo REBUILD_DONE
uv pip install editdistance  # added 2026-12-01 (lane scorer dep)
uv pip install --python .raw/asr-env/bin/python numpy==1.26.4 ml_dtypes==0.5.1 pyarrow==19.0.1 pandas==2.2.3 scipy==1.14.1 scikit-learn==1.5.2  # the numpy-1.26 era set (verified import chain 2026-12-01)
uv pip install pythainlp==5.3.5  # make_refs/chinda_norm (the card version)
# --- lane rebuild order (verified 2026-12-01, ~20 min on amo; digests checked against Bench 1220) ---
# cp harnesses/*.py .raw/asr/ && cd .raw/asr
# HF_HUB_DISABLE_XET=1 HF_TOKEN=... ../asr-env/bin/python p633_fetch_t2.py        # raw .nemo sha256 61f39dea MATCH
# (cd onnx && unzip -o openthai2.0-asr-streaming-fp32.asr.zip)                     # graph beside encoder.onnx.data
# ../asr-env/bin/python iapp/benchmark/make_refs.py --out refs/ --sets fleurs tvspeech
# ../asr-env/bin/python p633_p1.py manifests                                       # blake3 3ea9d3b0 / 1e1ae2f8
# ../asr-env/bin/python p633_p21.py --mode convert && ../asr-env/bin/python p633_p24.py --mode convert
# ../asr-env/bin/python p633_p21.py --mode parity && ../asr-env/bin/python p633_p24.py --mode parity   # 100% token identity
