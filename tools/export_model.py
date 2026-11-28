"""Re-create models/beat_this_final0.onnx from the official Beat This! checkpoint.

Only needed by maintainers (the app downloads the ready-made ONNX file).
    pip install torch onnx onnxruntime einops rotary-embedding-torch "git+https://github.com/CPJKU/beat_this"
    python tools/export_model.py
"""
import hashlib
import inspect
from pathlib import Path

import numpy as np
import torch
from beat_this.model.beat_tracker import BeatThis

URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
OUT = Path(__file__).resolve().parents[1] / "models" / "beat_this_final0.onnx"


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)
        return o["beat"], o["downbeat"]


def main():
    ck = torch.hub.load_state_dict_from_url(URL, file_name="beat_this-final0.ckpt", map_location="cpu")
    hp = {k: v for k, v in ck["hyper_parameters"].items() if k in inspect.signature(BeatThis).parameters}
    m = BeatThis(**hp)
    m.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")})
    m.eval()
    w = Wrapper(m)
    x = torch.randn(1, 1500, 128)
    OUT.parent.mkdir(exist_ok=True)
    torch.onnx.export(w, (x,), str(OUT), input_names=["spect"], output_names=["beat", "downbeat"], opset_version=17,
                      dynamo=False)
    import onnxruntime as ort
    with torch.no_grad():
        ref = w(x)
    got = ort.InferenceSession(str(OUT)).run(None, {"spect": x.numpy()})
    print("max abs diff:", max(float(np.abs(a - b.numpy()).max()) for a, b in zip(got, ref)))
    print("sha256:", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
