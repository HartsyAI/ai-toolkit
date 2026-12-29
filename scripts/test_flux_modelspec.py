"""Run with python scripts/test_flux_modelspec.py path/to/ModelSpec/registry/v1.json."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import safetensors.torch
import torch

if __package__:
    from .flux_modelspec import HeaderKey, flux_header
else:
    from flux_modelspec import HeaderKey, flux_header


def check(registry: Path) -> None:
    base = json.loads(registry.read_text(encoding="utf-8"))["base"]
    for key in HeaderKey:
        assert base[key.name] == key.value
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / "transformer"
        folder.mkdir()
        name = "time_text_embed.timestep_embedder.linear_1.weight"
        weights = torch.tensor([[1., 2.]])
        safetensors.torch.save_file({name: weights}, folder / "part.safetensors")
        index = folder / "diffusion_pytorch_model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {name: "part.safetensors"}}))
        template = root / "template.safetensors"
        safetensors.torch.save_file({"vae": weights}, template, metadata={"modelspec.hash_sha256": "stale"})
        for single in (True, False):
            suffix = "_transformer_only" if single else ""
            script = Path(__file__).with_name(f"convert_diffusers_to_comfy{suffix}.py")
            output = root / f"flux{suffix}.safetensors"
            args = [root, output] if single else [root, template, output]
            subprocess.run([sys.executable, str(script), *map(str, args)], check=True)
            with safetensors.safe_open(output, framework="pt", device="cpu") as result:
                assert result.metadata() == flux_header(transformer_only=single)
                prefix = "" if single else "model.diffusion_model."
                assert torch.equal(result.get_tensor(prefix + "time_in.in_layer.weight"), weights.bfloat16())
                if not single:
                    assert torch.equal(result.get_tensor("vae"), weights)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
