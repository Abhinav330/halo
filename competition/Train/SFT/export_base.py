"""Save the BF16 base this SFT run trains on, once, to our own Hub repo (BASE_REPO), for merges and serving.

Training loads openai/gpt-oss-20b, whose experts are MXFP4, and Halo's lazy loader decodes them to bf16 in memory
(halo.model_loading.lazy_safetensors.conversion.Mxfp4Decode: transformers' convert_moe_packed_tensors, one expert at a
time). That copy is never saved. This script runs the same Mxfp4Decode on the same files, so it writes exactly those
weights. Every other tensor is copied unchanged, and the config loses quantization_config.
Before uploading, it checks the result against the model transformers builds from that config: the same keys and
shapes, experts in bf16. It skips the export when BASE_REPO already holds a model.

Runs as its own CPU job (cpu-xl, Halo image; command in Eval/README.md). Self-check (no torch needed):
  python competition/Train/SFT/export_base.py --self-check
"""
import json, shutil, sys
from pathlib import Path

SOURCE = "openai/gpt-oss-20b"
BASE_REPO = "charlie-halo/gpt-oss-20b-BF16"
OUT = Path("/tmp/gpt-oss-20b-BF16")
SUFFIXES = ("_blocks", "_scales")


def target_key(key):
    """'...experts.gate_up_proj_blocks' -> '...experts.gate_up_proj'; scales and other keys -> None / unchanged."""
    if key.endswith("_scales"):
        return None   # read together with its _blocks
    return key[: -len("_blocks")] if key.endswith("_blocks") else key


def strip_quantization(cfg):
    cfg = dict(cfg)
    cfg.pop("quantization_config", None)
    return cfg


def card(revision, halo_version):
    return (f"---\nlicense: apache-2.0\nbase_model: {SOURCE}\n---\n# gpt-oss-20b, BF16\n\n"
            f"[{SOURCE}](https://huggingface.co/{SOURCE}) at revision `{revision}` with its MXFP4 experts decoded to "
            f"bf16 by Halo {halo_version}'s training loader (`Mxfp4Decode`, transformers' `convert_moe_packed_tensors`). "
            "These are the weights our SFT runs train on. All other tensors are copied unchanged.\n")


def export(api):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from importlib.metadata import PackageNotFoundError, version
    from halo.model_loading.lazy_safetensors.conversion import Mxfp4Decode

    revision = api.model_info(SOURCE).sha
    src = Path(snapshot_download(SOURCE, revision=revision, ignore_patterns=["original/*", "metal/*"]))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    weight_map = {}
    for shard in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(shard, "pt") as f:
            for key in f.keys():
                new = target_key(key)
                if new is None:
                    continue
                if new == key:
                    tensors[key] = f.get_tensor(key)
                else:   # the training loader's decode, called the same way
                    scales = key[: -len("_blocks")] + "_scales"
                    tensors[new] = Mxfp4Decode(siblings=(scales,)).combine(f.get_tensor(key), [f.get_tensor(scales)])
        save_file(tensors, OUT / shard.name, metadata={"format": "pt"})
        weight_map.update({k: shard.name for k in tensors})
        print(f"{shard.name}: {len(tensors)} tensors", flush=True)
        del tensors
    (OUT / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    for p in src.iterdir():   # tokenizer, chat template, generation config, license
        if p.is_file() and p.suffix != ".safetensors" and p.name not in ("model.safetensors.index.json", "README.md"):
            shutil.copy(p, OUT / p.name)
    cfg = strip_quantization(json.loads((src / "config.json").read_text()))
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))
    try:
        halo_version = version("halo")
    except PackageNotFoundError:   # only the model card uses it
        halo_version = "unknown"
    (OUT / "README.md").write_text(card(revision, halo_version))
    verify(weight_map)
    api.create_repo(BASE_REPO, private=False, exist_ok=True)
    api.upload_folder(repo_id=BASE_REPO, folder_path=OUT, commit_message=f"{SOURCE}@{revision[:8]} with bf16 experts")
    shutil.rmtree(OUT)
    print(f"uploaded {BASE_REPO}", flush=True)


def verify(weight_map):
    """Same keys and shapes as the model transformers builds from the new config; experts bf16, nothing packed left."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(OUT), dtype=torch.bfloat16)
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    got = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(OUT / shard, "pt") as f:
            for k in f.keys():
                s = f.get_slice(k)
                if s.get_dtype() not in ("BF16", "F16", "F32") or (k.endswith("_proj") and s.get_dtype() != "BF16"):
                    sys.exit(f"{k} is {s.get_dtype()}: still packed, or an expert that did not decode to BF16")
                got[k] = tuple(s.get_shape())
    if got != want:
        sys.exit(f"export does not match the model: missing {sorted(set(want) - set(got))[:5]}, "
                 f"extra {sorted(set(got) - set(want))[:5]}, "
                 f"shape differs {[k for k in want.keys() & got.keys() if want[k] != got[k]][:5]}")
    print(f"verified: {len(got)} tensors, keys and shapes match {model.__class__.__name__}, experts bf16", flush=True)


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    if api.repo_exists(BASE_REPO) and api.file_exists(BASE_REPO, "model.safetensors.index.json"):
        print(f"{BASE_REPO} already holds the BF16 base; skipping the export", flush=True)
        return
    export(api)


def _self_check():
    assert target_key("model.layers.0.mlp.experts.gate_up_proj_blocks") == "model.layers.0.mlp.experts.gate_up_proj"
    assert target_key("model.layers.0.mlp.experts.down_proj_scales") is None
    assert target_key("model.layers.0.mlp.experts.down_proj_bias") == "model.layers.0.mlp.experts.down_proj_bias"
    assert target_key("model.layers.0.self_attn.sinks") == "model.layers.0.self_attn.sinks"
    cfg = {"model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}}
    assert strip_quantization(cfg) == {"model_type": "gpt_oss"} and "quantization_config" in cfg
    assert "abc123" in card("abc123", "1.3.0") and "license: apache-2.0" in card("x", "y")
    print("self-check ok")


if __name__ == "__main__":
    _self_check() if "--self-check" in sys.argv else main()
