import cv2
import numpy as np

from src.config import IMAGES_DIR
from src.deteccion import detectar_rostros

ruta_imagen = IMAGES_DIR / "BioID_0000.pgm"
imagen = cv2.imread(str(ruta_imagen), cv2.IMREAD_GRAYSCALE)

if imagen is None:
    raise FileNotFoundError(f"No se encontró: {ruta_imagen}")

REPETICIONES = 10

print("=" * 60)
print("MEDICIÓN REPETIDA: HAAR VS LBP")
print("=" * 60)

print(f"Imagen: {ruta_imagen.name}")
print(f"Dimensiones: {imagen.shape[1]} x {imagen.shape[0]}")
print(f"Repeticiones: {REPETICIONES}")

resultados = {}

for tipo in ("haar", "lbp"):

    # Calentamiento: no se incluye en las mediciones
    detectar_rostros(imagen, tipo)

    tiempos = []
    detecciones_finales = None

    for _ in range(REPETICIONES):
        detecciones, tiempo_ms = detectar_rostros(imagen, tipo)
        tiempos.append(tiempo_ms)
        detecciones_finales = detecciones

    resultados[tipo] = {
        "tiempos": tiempos,
        "media": np.mean(tiempos),
        "mediana": np.median(tiempos),
        "desviacion": np.std(tiempos),
        "rostros": len(detecciones_finales),
    }

    print(f"\nCLASIFICADOR {tipo.upper()}")
    print(f"Rostros detectados: {len(detecciones_finales)}")
    print(f"Tiempo medio: {np.mean(tiempos):.4f} ms")
    print(f"Mediana: {np.median(tiempos):.4f} ms")
    print(f"Desviación estándar: {np.std(tiempos):.4f} ms")

haar = resultados["haar"]["media"]
lbp = resultados["lbp"]["media"]

print("\n" + "=" * 60)
print("COMPARACIÓN")
print("=" * 60)

if lbp > 0:
    print(f"Relación Haar/LBP: {haar / lbp:.2f}x")

print("\nPRUEBA FINALIZADA")
