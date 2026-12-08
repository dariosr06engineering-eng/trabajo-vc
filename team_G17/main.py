"""Proyecto final de Visión por Computador, grupo G17.

    python main.py detect --input <input folder> --output <predictions file> --device cuda

Parte 1: detecta las frutas de cada imagen de <input folder>/images (la lista está
en <input folder>/images.json) y escribe en <predictions file> un JSON con el
formato de resultados de COCO: una entrada por fruta con su máscara (RLE), su
especie y su confianza.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

# En la máquina de evaluación solo se puede escribir la salida y temporales en /tmp. Ultralytics guarda su fichero
# de configuración en la carpeta del usuario, así que lo mandamos a la carpeta temporal antes de importarlo.
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
# Allí no hay internet: que Ultralytics no compruebe la conexión al importarse ni intente instalar paquetes con pip
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from detector import FruitDetector  # noqa: E402

MAX_DETS = 300


def to_rle(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")      # bytes -> str, para poder escribirlo en JSON
    return rle


def progress(k, n, name):
    print(f"\rDetectando frutas {k}/{n}: {name}".ljust(60), end="\n" if k == n else "", flush=True)


def detect(args):
    images = json.loads((args.input / "images.json").read_text())["images"]
    options = {"device": args.device, "species_vote": args.species_vote}
    if args.weights:
        options["weights"] = args.weights
    if args.scale:
        options["scale"] = args.scale
    if args.tiles:
        options["tiles"] = args.tiles if args.tiles == "prioridad" else tuple(int(v) for v in args.tiles.split("x"))
    detector = FruitDetector(**options)
    results = []
    for k, im in enumerate(images, 1):
        progress(k, len(images), im["file_name"])
        dets = detector.detect(args.input / "images" / im["file_name"])
        dets = sorted(dets, key=lambda d: -d[2])[:MAX_DETS]
        for mask, category_id, score in dets:
            results.append({"image_id": im["id"], "category_id": category_id, "score": score,
                            "segmentation": to_rle(mask)})
    args.output.write_text(json.dumps(results))
    print(f"{len(results)} detecciones escritas en {args.output}")
    if detector.device != "cpu":
        import torch
        print(f"Pico de memoria de GPU: {torch.cuda.max_memory_reserved() / 2**30:.2f} GB")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--input", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    # Opciones para experimentar; el profesor ejecuta main.py sin ellas, con los valores por defecto del detector
    d.add_argument("--species-vote", action="store_true", help="una sola especie por imagen (votación)")
    d.add_argument("--weights", type=Path, help="modelo a usar (por defecto weights/fruits.pt)")
    d.add_argument("--scale", type=int, help="ampliación de la imagen (por defecto 4; la del entrenamiento)")
    d.add_argument("--tiles", help="colocación de los trozos: 'prioridad' (por defecto: 9 trozos de media imagen, "
                                    "principales, auxiliares y central) o una rejilla como 2x2; 1x1 = imagen entera")
    args = p.parse_args()
    if args.task == "detect":
        detect(args)


if __name__ == "__main__":
    main()
