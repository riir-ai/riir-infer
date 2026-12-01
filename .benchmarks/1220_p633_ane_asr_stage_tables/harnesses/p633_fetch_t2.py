"""i1220 T2 re-stage fetch (the P4.4-torn-down lane): raw .nemo + iapp serve/benchmark + ONNX fp + datasets."""
import hashlib, os
from huggingface_hub import hf_hub_download, snapshot_download
A = os.path.dirname(os.path.abspath(__file__))
R = "iapp/OpenThai2.0-ASR-Streaming"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()
p = hf_hub_download(R, "openthai2.0-asr-streaming_raw.nemo", local_dir=f"{A}/nemo"); print("raw.nemo", p, flush=True)
d = sha(p); print("raw.nemo sha256", d, "MATCH" if d == "61f39dea77508e2d7656b126b8fba7d6ae42d788f0c6fe0d9f35f5fab583f5cb" else "MISMATCH", flush=True)
print(snapshot_download(R, allow_patterns=["benchmark/*.py", "benchmark/ids/*", "benchmark/README.md", "serve/*", "LICENSE", "README.md"], local_dir=f"{A}/iapp"), flush=True)
print(snapshot_download("iapp/OpenThai2.0-ASR-Streaming-ONNX", ignore_patterns=["int8/*", "*.int8.onnx"], local_dir=f"{A}/onnx"), flush=True)
print(snapshot_download("google/fleurs", repo_type="dataset", allow_patterns=["data/th_th/audio/test.tar.gz", "data/th_th/test.tsv"], local_dir=f"{A}/fleurs"), flush=True)
print(snapshot_download("typhoon-ai/TVSpeech", repo_type="dataset", local_dir=f"{A}/tvspeech"), flush=True)
print("FETCH DONE", flush=True)
