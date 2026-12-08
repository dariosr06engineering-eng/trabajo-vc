"""Detector de frutas de la Parte 1: YOLO de segmentación ajustado con nuestro dataset.

Para cada imagen devuelve una lista de (máscara, category_id, score), el formato
que pide el enunciado.

La imagen se analiza AMPLIADA x4 y POR TROZOS:

  - Por qué ampliar. YOLO-seg genera las máscaras a 1/4 de la resolución de su
    entrada y detecta, como mucho, a 1/8. La fruta mediana mide 13x13 píxeles:
    a esa escala son 3x3 celdas de máscara. Con la imagen ampliada x4, las
    máscaras salen exactamente a la resolución de la imagen original (4 x 1/4)
    y la detección trabaja a 1/2.
  - Por qué trozos. La imagen ampliada mide 5120x3840, demasiado para procesarla
    de una vez en una GPU de 6 GB.
  - Cómo se parte y cómo se juntan los trozos. Hay dos colocaciones; en las dos
    cada fruta le corresponde a un único trozo, en el que sale entera, así que no
    hay duplicados ni frutas cortadas y no hace falta comparar detecciones entre
    trozos:
      "prioridad" (por defecto): 9 trozos de media imagen. 4 principales (los
        cuadrantes), 4 auxiliares a caballo sobre las líneas que separan a los
        principales y 1 central sobre el cruce. Ver priority_tiles().
      rejilla (por ejemplo 2x2): trozos solapados OVERLAP píxeles; cada trozo se
        queda con las detecciones cuyo centro cae en su zona. Ver zone_tiles().
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "fruits.pt"

SCALE = 4              # ampliación de la imagen (debe coincidir con la escala a la que se entrenó el modelo)
TILES = "prioridad"    # colocación de los trozos: "prioridad" (9 trozos) o una rejilla (columnas, filas)
OVERLAP = 192          # rejilla: solape entre trozos, en píxeles de la imagen original (>= fruta más grande)
EDGE = 2.0             # colocación "prioridad": una caja "toca" una línea si se acerca a menos de estos píxeles
STRIDE = 32           # el lado de la entrada de YOLO tiene que ser múltiplo de 32
CONF = 0.001           # umbral muy bajo: la AP premia devolver muchas detecciones ordenadas por score
MAX_DET = 300          # máximo que tiene en cuenta la evaluación por imagen


def tile_starts(size, n, overlap, scale):
    """Inicio y tamaño de n trozos que cubren `size` píxeles solapándose al menos `overlap`.
    El tamaño se redondea hacia arriba para que, ampliado, sea múltiplo de 32."""
    if n == 1:
        return [0], size
    step = STRIDE // math.gcd(STRIDE, scale)
    length = -(-(size + (n - 1) * overlap) // n)        # techo
    length = min(size, -(-length // step) * step)
    return [round(i * (size - length) / (n - 1)) for i in range(n)], length


def zone_limits(starts, length, size):
    """Zona de la que es dueño cada trozo: [lo, hi). Las fronteras están en la mitad de cada solape."""
    cuts = [0.0] + [(starts[i] + length + starts[i + 1]) / 2 for i in range(len(starts) - 1)] + [float(size)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(starts))]


def zone_tiles(w, h, tiles, scale):
    """Colocación "zonas": rejilla de trozos solapados OVERLAP. Cada trozo se queda con las detecciones cuyo centro
    cae en su zona. Devuelve una lista de (x0, y0, ancho, alto, función que dice qué detecciones conservar)."""
    xs, tw = tile_starts(w, tiles[0], OVERLAP, scale)
    ys, th = tile_starts(h, tiles[1], OVERLAP, scale)
    out = []
    for y0, (ylo, yhi) in zip(ys, zone_limits(ys, th, h)):
        for x0, (xlo, xhi) in zip(xs, zone_limits(xs, tw, w)):
            def keep(b, xlo=xlo, xhi=xhi, ylo=ylo, yhi=yhi):
                cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                return (cx >= xlo) & (cx < xhi) & (cy >= ylo) & (cy < yhi)
            out.append((x0, y0, tw, th, keep))
    return out


def priority_tiles(w, h):
    """Colocación "prioridad": 9 trozos de medio ancho x medio alto.
      - 4 principales: los cuadrantes. Se quedan con las frutas que no tocan las líneas que los separan
        (la vertical x = w/2 y la horizontal y = h/2).
      - 4 auxiliares, a caballo sobre una de esas líneas: se quedan con las frutas que tocan SU línea y no la otra.
      - 1 central, sobre el cruce: se queda con las frutas que tocan las dos líneas.
    Cada fruta toca ninguna, una o las dos líneas, así que le corresponde un único trozo, y en él sale entera
    siempre que mida menos de w/2 x h/2. "Tocar" es acercarse a menos de EDGE píxeles."""
    tw, th = w // 2, h // 2
    out = []
    for j, y0 in enumerate((0, h // 4, h // 2)):
        for i, x0 in enumerate((0, w // 4, w // 2)):
            def keep(b, on_v=(i == 1), on_h=(j == 1)):
                touch_v = (b[:, 0] < w / 2 + EDGE) & (b[:, 2] > w / 2 - EDGE)
                touch_h = (b[:, 1] < h / 2 + EDGE) & (b[:, 3] > h / 2 - EDGE)
                return (touch_v == on_v) & (touch_h == on_h)
            out.append((x0, y0, tw, th, keep))
    return out


class FruitDetector:
    def __init__(self, device="cuda", weights=WEIGHTS, scale=SCALE, tiles=TILES, species_vote=False):
        self.device = "cuda:0" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.half = self.device != "cpu"           # media precisión en GPU: más rápido y menos memoria
        self.model = YOLO(str(weights), task="segment")
        self.scale = scale
        self.tiles = tiles
        self.species_vote = species_vote

    def detect(self, image_path):
        """Lista de (mask, category_id, score). mask: array booleano (alto, ancho) del tamaño de la imagen."""
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        tiles = priority_tiles(w, h) if self.tiles == "prioridad" else zone_tiles(w, h, self.tiles, self.scale)

        found = []                                  # (score, clase, x0, y0, máscara del trozo)
        for x0, y0, tw, th, keep_fn in tiles:
            r = self.model.predict(
                img[y0:y0 + th, x0:x0 + tw],
                imgsz=self.scale * max(tw, th),    # YOLO amplía el trozo hasta este lado largo
                conf=CONF, max_det=MAX_DET, device=self.device, half=self.half,
                retina_masks=True,             # máscaras a la resolución del trozo original
                rect=True,                     # sin relleno hasta un cuadrado
                verbose=False,
            )[0]
            if r.masks is None or len(r.boxes) == 0:
                continue
            boxes = r.boxes.xyxy.cpu().numpy() + [x0, y0, x0, y0]      # cajas en coordenadas de la imagen
            keep = np.nonzero(keep_fn(boxes))[0]
            if len(keep) == 0:
                continue
            masks = (r.masks.data[torch.as_tensor(keep, device=r.masks.data.device)] > 0.5).cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)[keep]
            scores = r.boxes.conf.cpu().numpy().astype(float)[keep]
            found += [(s, c, x0, y0, m) for s, c, m in zip(scores, classes, masks) if m.any()]

        found.sort(key=lambda d: -d[0])
        found = found[:MAX_DET]
        if not found:
            return []
        classes = np.array([d[1] for d in found])
        if self.species_vote:
            classes = vote_species(classes, np.array([d[0] for d in found]))
        out = []
        for (score, _, x0, y0, m), c in zip(found, classes):
            full = np.zeros((h, w), dtype=bool)
            full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
            out.append((full, int(c) + 1, float(score)))      # clases de YOLO 0..3 -> category_id 1..4
        return out


def vote_species(classes, scores):
    """Una sola especie por imagen: la que más confianza acumula entre todas las detecciones."""
    totals = np.bincount(classes, weights=scores, minlength=4)
    return np.full_like(classes, int(np.argmax(totals)))
