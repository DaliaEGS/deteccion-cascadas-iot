
from pathlib import Path
import time
import cv2
import psutil
import pandas as pd

from src.config import (
    IMAGES_DIR,
    SCALE_FACTOR,
    MIN_NEIGHBORS,
    MIN_SIZE,
)
from src.deteccion import cargar_clasificador

NUM_IMAGENES = 300
NUCLEOS_LOGICOS = psutil.cpu_count(logical=True)

def medir_recursos(tipo, archivos):
    clasificador = cargar_clasificador(tipo)
    proceso = psutil.Process()

    tiempos_deteccion = []
    memoria = []

    # Calentamiento del clasificador
    imagen_prueba = cv2.imread(str(archivos[0]), cv2.IMREAD_GRAYSCALE)
    clasificador.detectMultiScale(
        imagen_prueba,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=MIN_SIZE,
    )

    cpu_inicio = proceso.cpu_times()
    tiempo_inicio = time.perf_counter()

    for i, ruta in enumerate(archivos, start=1):
        imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

        inicio = time.perf_counter()

        clasificador.detectMultiScale(
            imagen,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=MIN_SIZE,
        )

        fin = time.perf_counter()

        tiempos_deteccion.append((fin - inicio) * 1000)
        memoria.append(proceso.memory_info().rss / (1024 ** 2))

        if i % 100 == 0:
            print(f"{tipo.upper()}: {i}/{len(archivos)}")

    tiempo_total = time.perf_counter() - tiempo_inicio
    cpu_final = proceso.cpu_times()

    cpu_consumida = (
        (cpu_final.user + cpu_final.system)
        - (cpu_inicio.user + cpu_inicio.system)
    )

    cpu_porcentaje = (cpu_consumida / tiempo_total) * 100
    cpu_normalizado = cpu_porcentaje / NUCLEOS_LOGICOS
    return {
        "modelo": tipo.upper(),
        "imagenes": len(archivos),
        "tiempo_total_s": tiempo_total,
        "tiempo_promedio_ms": sum(tiempos_deteccion) / len(tiempos_deteccion),
        "cpu_promedio_pct": cpu_porcentaje,
        "cpu_normalizado_pct": cpu_normalizado,
        "ram_promedio_mb": sum(memoria) / len(memoria),
        "ram_maxima_mb": max(memoria),
    }


def main():
    archivos = sorted(
        ruta for ruta in IMAGES_DIR.iterdir()
        if ruta.suffix.lower() in (".pgm", ".png", ".jpg", ".jpeg")
    )[:NUM_IMAGENES]

    if not archivos:
        raise RuntimeError("No se encontraron imágenes.")

    print("=" * 60)
    print("MEDICIÓN DE RECURSOS COMPUTACIONALES")
    print("=" * 60)
    print(f"Imágenes: {len(archivos)}")
    print(f"Núcleos lógicos: {NUCLEOS_LOGICOS}")
    print()

    resultados = []

    for tipo in ("haar", "lbp"):
        print(f"Evaluando {tipo.upper()}...")
        resultado = medir_recursos(tipo, archivos)
        resultados.append(resultado)

    df = pd.DataFrame(resultados)

    salida = Path("resultados/tablas/consumo_recursos.csv")
    salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida, index=False, encoding="utf-8-sig")

    print("\nRESULTADOS")
    print(df.to_string(index=False))
    print(f"\nArchivo guardado en: {salida}")


if __name__ == "__main__":
    main()
