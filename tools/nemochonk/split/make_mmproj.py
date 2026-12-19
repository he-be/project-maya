#!/usr/bin/env python3
"""make_mmproj.py OFFICIAL_DIR OUT.gguf - the vision projector for maya-nemochonk from Mistral's official checkpoint
(consolidated-*.safetensors + params.json): the tensors keep their names and BF16, the vision_encoder block of
params.json goes in as nemochonk.vision_encoder.* (the keys nc_mmproj.cpp reads). Needs gguf-py, torch, safetensors.
  /root/llama.cpp-nc/.venv-convert/bin/python make_mmproj.py /mnt/ssd/NemoChonk-Flash-official out.gguf"""
import json, os, sys
sys.path.insert(0, "/root/llama.cpp-nc/gguf-py")
import gguf, numpy as np, torch
from safetensors import safe_open

src, out = sys.argv[1], sys.argv[2]
params = json.load(open(os.path.join(src, "params.json")))
ve = params["vision_encoder"]
wmap = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))["weight_map"]
want = sorted(k for k in wmap if k.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.",
                                                  "pre_mm_projector_norm.")))
w = gguf.GGUFWriter(out, "clip")
w.add_bool("clip.has_vision_encoder", True)
w.add_string("clip.projector_type", ve.get("mm_projector_id", "patch_merge"))
w.add_string("general.name", "NemoChonk-Flash-422B-A24B-Preview vision (official checkpoint)")
for k, v in ve.items():
    key = "nemochonk.vision_encoder." + k
    if isinstance(v, bool):
        w.add_bool(key, v)
    elif isinstance(v, int):
        w.add_int32(key, v) if k.endswith("_id") else w.add_uint32(key, v)
    elif isinstance(v, float):
        w.add_float32(key, v)
    elif isinstance(v, str):
        w.add_string(key, v)
w.add_uint32("clip.vision.projection_dim", int(params["dim"]))
w.add_float32("clip.vision.attention.layer_norm_epsilon", float(params.get("norm_eps", 1e-5)))
w.add_array("clip.vision.image_mean", [0.48145466, 0.4578275, 0.40821073])   # Pixtral's (mistral_common)
w.add_array("clip.vision.image_std", [0.26862954, 0.26130258, 0.27577711])
files = {}
for k in want:
    f = wmap[k]
    if f not in files:
        files[f] = safe_open(os.path.join(src, f), "pt")
    t = files[f].get_tensor(k)
    if t.dtype == torch.bfloat16:
        a = t.contiguous().view(torch.int16).numpy().view(np.uint16)
        w.add_tensor(k, a, raw_shape=list(t.shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
    else:
        w.add_tensor(k, t.float().numpy())
    print(k, tuple(t.shape), t.dtype, flush=True)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, len(want), "tensors")
