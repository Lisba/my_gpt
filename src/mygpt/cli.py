"""Interfaz para generar texto con GPT-2."""

import argparse
from pathlib import Path
import time

import torch
from transformers import GPT2Tokenizer

from .generation import generate
from .pretrained import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera texto con GPT-2 pequeño.")
    parser.add_argument("--prompt", default="The planet earth is a beautiful", help="Texto inicial")
    parser.add_argument("--tokens", type=int, default=40, help="Cantidad de tokens nuevos (por defecto: 40)")
    parser.add_argument("--top-k", type=int, default=10, help="Cantidad de candidatos por token")
    parser.add_argument("--seed", type=int, help="Semilla para reproducir la generación")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/gpt2.safetensors"))
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    model = load_model(args.checkpoint, device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    ids = tokenizer.encode(args.prompt)
    if not ids:
        parser.error("El prompt no puede estar vacío")
    context = torch.tensor([ids], dtype=torch.long, device=device)
    start = time.perf_counter()
    output = generate(model, context, args.tokens, args.top_k)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"Dispositivo: {device}; tiempo de generación: {elapsed:.2f} s")
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
