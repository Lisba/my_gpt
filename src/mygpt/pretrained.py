"""Descarga y carga de los pesos usados por el Colab."""

from pathlib import Path
from urllib.request import urlretrieve

import torch
from safetensors.torch import load_file

from .model import MyGPT

CHECKPOINT_URL = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"


def load_model(checkpoint: Path, device: torch.device) -> MyGPT:
    checkpoint = checkpoint.expanduser()
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(checkpoint.suffix + ".part")
        print(f"Descargando pesos en {checkpoint} (puede tardar unos minutos)...")
        try:
            urlretrieve(CHECKPOINT_URL, temporary)
            temporary.replace(checkpoint)
        finally:
            temporary.unlink(missing_ok=True)

    model = MyGPT()
    weights = load_file(checkpoint, device="cpu")
    weights = {key.removeprefix("transformer.").replace(".mlp.", ".feedforward."): value for key, value in weights.items()}
    expected = model.state_dict()
    compatible = {key: value for key, value in weights.items() if key in expected}
    # La salida y el embedding comparten pesos en esta implementación.
    if "wte.weight" in compatible and "out.weight" not in compatible:
        compatible["out.weight"] = compatible["wte.weight"]
    missing_parameters = set(dict(model.named_parameters())) - compatible.keys()
    if missing_parameters:
        raise ValueError(f"El checkpoint no contiene todos los parámetros: {sorted(missing_parameters)}")
    model.load_state_dict(compatible, strict=False)
    return model.to(device).eval()
