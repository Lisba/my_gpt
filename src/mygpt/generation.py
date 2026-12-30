"""Generación de texto con muestreo top-k."""

import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(model, context: torch.Tensor, tokens: int, top_k: int = 10) -> torch.Tensor:
    if tokens < 0:
        raise ValueError("La cantidad de tokens no puede ser negativa")
    if context.size(1) + tokens > model.wpe.num_embeddings:
        raise ValueError("El prompt y los tokens generados no pueden superar 1024 tokens")
    if not 1 <= top_k <= model.wte.num_embeddings:
        raise ValueError("top-k debe estar entre 1 y el tamaño del vocabulario")
    for _ in range(tokens):
        logits = model(context)[:, -1, :]
        threshold = torch.topk(logits, top_k).values[:, -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
        next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        context = torch.cat((context, next_token), dim=1)
    return context
