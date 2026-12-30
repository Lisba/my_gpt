# MyGPT

Implementación educativa de GPT-2 pequeño basada en el Colab original. Carga pesos preentrenados y genera texto con muestreo top-k.

## Instalación

Necesitas `uv` y Python 3.12 o superior. Desde la raíz del proyecto:

```bash
uv sync
```

`uv` crea `.venv` e instala las dependencias declaradas en `pyproject.toml`.

## Uso

```bash
uv run mygpt --prompt "The planet earth is a beautiful" --tokens 40
```

La primera ejecución necesita conexión a Internet para descargar los pesos en formato `safetensors` en `models/` y el tokenizer en la caché de Hugging Face. Las ejecuciones posteriores reutilizan esos archivos. El checkpoint ocupa varios cientos de MB. `models/` no se incluye en Git.

Opciones útiles:

```bash
uv run mygpt --prompt "Once upon a time" --tokens 30 --seed 42
uv run mygpt --prompt "Hello" --tokens 20 --device cpu --top-k 10
uv run mygpt --help
```

El dispositivo automático elige CUDA, MPS (Apple Silicon) o CPU según su disponibilidad. Para usar otro archivo de pesos compatible en formato `safetensors`, pasa `--checkpoint RUTA`. El prompt más los tokens generados no pueden superar 1024 tokens. La generación vuelve a procesar el contexto en cada paso, así que puede tardar en CPU.

## Archivos

- `src/mygpt/model.py`: arquitectura del modelo.
- `src/mygpt/pretrained.py`: descarga y carga de pesos.
- `src/mygpt/generation.py`: generación de tokens.
- `src/mygpt/cli.py`: argumentos y ejecución.

La atención usa una máscara causal: cada token solo puede atender a tokens anteriores. El Colab original definía esa máscara pero no la aplicaba, por lo que los resultados pueden diferir. El modelo preentrenado es principalmente en inglés.
