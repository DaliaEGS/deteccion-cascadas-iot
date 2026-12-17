import cv2
from pathlib import Path
from functools import lru_cache

from src.config import (
    HAAR_FACE_MODEL,
    LBP_FACE_MODEL,
    SCALE_FACTOR,
    MIN_NEIGHBORS,
    MIN_SIZE,
)
@lru_cache(maxsize=2)
def cargar_clasificador(tipo):
    """
    Carga el clasificador Haar o LBP.
    """
    if tipo.lower() == "haar":
        ruta = str(HAAR_FACE_MODEL)

    elif tipo.lower() == "lbp":
        ruta = str(LBP_FACE_MODEL)

    else:
        raise ValueError("El tipo debe ser 'haar' o 'lbp'.")

    clasificador = cv2.CascadeClassifier(ruta)

    if clasificador.empty():
        raise RuntimeError(f"No se pudo cargar el modelo: {ruta}")

    return clasificador


def detectar_rostros(imagen, tipo):
    """
    Detecta rostros en una imagen usando Haar o LBP.

    Retorna:
        detecciones: coordenadas (x, y, ancho, alto)
        tiempo_ms: tiempo de ejecución en milisegundos
    """
    clasificador = cargar_clasificador(tipo)

    if imagen is None:
        raise ValueError("La imagen no pudo cargarse.")

    if len(imagen.shape) == 3:
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    else:
        gris = imagen.copy()

    inicio = cv2.getTickCount()

    detecciones = clasificador.detectMultiScale(
        gris,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=MIN_SIZE,
    )

    fin = cv2.getTickCount()

    tiempo_ms = (fin - inicio) / cv2.getTickFrequency() * 1000

    return detecciones, tiempo_ms
