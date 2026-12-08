# Grupo G17. Parte 1: detección de frutas

**Miembros:** Darío Sanjuán Romero y Laura Santiago Medina.

```
python main.py detect --input <carpeta> --output <predicciones.json> --device cuda
```

## Método

Segmentación de instancias con **YOLO11s-seg** (Ultralytics), ajustado (*fine-tuning*) con nuestras imágenes a partir de los pesos preentrenados en COCO. El modelo da directamente la máscara, la especie y la confianza de cada fruta. La imagen se analiza **ampliada ×4 y por trozos**.

**Por qué YOLO:** es el mismo flujo de trabajo que la práctica 7.5 de la asignatura (cargar un modelo preentrenado, ajustarlo y predecir), pero en su variante de segmentación, que devuelve una máscara por objeto. Además es rápido y ligero, así que cabe con margen en la máquina de evaluación (RTX 2060 de 6 GB, 20 minutos).

**Por qué ampliar ×4.** El 87,5 % de las frutas miden menos de 32×32 píxeles (la mediana, unos 13×13). YOLO-seg genera las máscaras a 1/4 de la resolución de su entrada y detecta, como mucho, a 1/8: una fruta de 13×13 queda en 3×3 celdas de máscara. Simulando un detector perfecto con esa limitación, la AP máxima es ≈ 0,30, y nuestra primera versión (imagen a su tamaño original) ya estaba ahí: 0,331. Con la imagen ampliada ×4, las máscaras salen a la resolución de la imagen original.

**Por qué trozos, y cómo se juntan.** La imagen ampliada mide 5120×3840, demasiado para una GPU de 6 GB. Se parte en **9 trozos de media imagen** (640×480, que ampliados son 2560×1920):

- 4 **principales**: los cuadrantes.
- 4 **auxiliares**, a caballo sobre las dos líneas que separan a los principales.
- 1 **central**, sobre el cruce de las dos líneas.

Cada trozo se queda solo con las frutas que le corresponden, por orden de prioridad: los principales, las que no tocan ninguna de las dos líneas; cada auxiliar, las que tocan su línea y no la otra; el central, las que tocan las dos. Así cada fruta le corresponde a un único trozo, en el que sale entera (mientras mida menos de media imagen; la mayor del dataset mide 192 píxeles), y no hay frutas cortadas ni duplicadas sin tener que comparar detecciones entre trozos. Lo hemos comprobado: con el mismo modelo, detectar por trozos da la misma AP que con la imagen entera (0,3297 frente a 0,3305).

**Otras decisiones:**
- **Entrenamiento con recortes.** Recortes de 240×240 de las imágenes, que Ultralytics amplía a 960 (`imgsz=960`): la misma escala ×4 que al detectar. Con la imagen completa no cabía en memoria (hay hasta 110 frutas por imagen).
- **Conversión propia de las máscaras** (COCO RLE → polígono de YOLO), en `src/prepare_dataset.py`. Hace lo mismo que la de Ultralytics, pero corrige un desplazamiento de un píxel que esta introducía. Las frutas que una hoja parte en varios trozos se unen en un solo polígono, como exige el formato de YOLO.
- **Los fragmentos `iscrowd` (menos de 20 píxeles) se usan al entrenar** como frutas: la evaluación los ignora, pero si se dejaran fuera, el modelo aprendería que las frutas muy pequeñas son fondo.
- **Al detectar:** umbral de confianza muy bajo (0,001) y las 300 detecciones con más confianza de cada imagen, porque la AP premia devolver muchas detecciones ordenadas; máscaras a la resolución de la imagen (`retina_masks=True`); y media precisión en la GPU.
- **Sin internet y escribiendo solo en `/tmp`:** `main.py` desactiva las comprobaciones de conexión y las instalaciones automáticas de Ultralytics, y manda su fichero de configuración a la carpeta temporal.

## Entrenamiento

**Datos:** solo el train de `fruits_part1` del Campus Virtual (200 imágenes). Ningún dataset externo.

**Validación:** las 200 imágenes son de 4 árboles (uno por especie), que identificamos porque las imágenes del mismo árbol comparten `fruit_id`. Separamos 10 imágenes de cada árbol para validación (40) y usamos las otras 160 para entrenar. Como no hay árboles distintos con los que validar, la validación sale algo optimista respecto al test.

**Cómo reproducirlo** (desde esta carpeta):

```
python src/prepare_dataset.py --data <fruits_part1>/train --out <dataset> --crop 240
python src/train.py --data <dataset>/data.yaml --name y11s_x4 --model yolo11s-seg.pt --imgsz 960 --batch 8 --time 2 --workers 2 --save-to weights/fruits.pt
```

- `prepare_dataset.py` separa train y validación (`--val-per-tree 10`, `--seed 0`), convierte las anotaciones a polígonos de YOLO y guarda los recortes (`--crop 240`: 24 por imagen). También escribe `val_ids.txt`, para puntuar solo la validación con `evaluate.py --images-file`.
- `train.py` parte de `yolo11s-seg.pt` (Ultralytics lo descarga la primera vez) y entrena durante `--time` horas con `--batch 8` e `--imgsz 960`; el resto de opciones son las de Ultralytics por defecto (aumentos de datos incluidos). Guarda el entrenamiento en `../runs/<name>/` y copia el mejor modelo a `weights/fruits.pt`, el que carga `main.py`.
- El modelo entregado se entrenó así en Google Colab (GPU T4): 2 horas, 40 épocas.
- `check_conversion.py` mide la calidad de la conversión de las máscaras.

## Resultados en validación

Con `evaluate.py` del starter kit, sobre las 40 imágenes de validación:

| | AP | AP50 | AP75 | AP naranja / manzana / pera / limón | accuracy | AP_small / medium / large |
|---|---|---|---|---|---|---|
| Imagen a tamaño original (primera versión) | 0,331 | 0,605 | 0,304 | 0,308 / 0,442 / 0,263 / 0,313 | 1,000 | 0,254 / 0,825 / 0,953 |
| **Ampliada ×4, 9 trozos (entregado)** | **0,394** | 0,663 | 0,383 | 0,349 / 0,509 / 0,332 / 0,386 | 0,997 | 0,322 / 0,860 / 0,835 |

El margen de mejora sigue estando en las frutas más pequeñas. En una RTX 3060, `main.py detect` tarda unos 2,3 s por imagen (incluida la carga del modelo) y usa como máximo 2,5 GB de memoria de GPU.

## Recursos externos

- **Ultralytics** 8.4.218: entrenamiento e inferencia de YOLO. https://github.com/ultralytics/ultralytics
- **Pesos preentrenados `yolo11s-seg.pt`** (COCO), de Ultralytics: punto de partida del ajuste. https://docs.ultralytics.com/models/yolo11/
- **PyTorch** y **torchvision**. https://pytorch.org
- **pycocotools**: lectura de las anotaciones y codificación RLE de las máscaras. https://github.com/cocodataset/cocoapi
- **OpenCV** y **NumPy**: lectura de las imágenes, contornos y procesado de las máscaras. https://opencv.org · https://numpy.org
- **Google Colab**: GPU para el entrenamiento. https://colab.research.google.com

No usamos datasets externos.
