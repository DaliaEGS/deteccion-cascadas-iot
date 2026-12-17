
import cv2
import pandas as pd
import time

from src.config import (
    IMAGES_DIR,
    ANNOTATIONS_DIR,
    TABLES_DIR,
    IMAGE_EXTENSIONS,
    MIN_SIZE,
)

from src.deteccion import cargar_clasificador
from src.validacion import cargar_anotacion


# Configuraciones experimentales
SCALE_FACTORS = [1.05, 1.1, 1.2]
MIN_NEIGHBORS_VALUES = [3, 5, 7]


def ambos_ojos_dentro(detecciones, ojo_izquierdo, ojo_derecho):

    for x, y, ancho, alto in detecciones:

        izquierdo = (
            x <= ojo_izquierdo[0] <= x + ancho
            and y <= ojo_izquierdo[1] <= y + alto
        )

        derecho = (
            x <= ojo_derecho[0] <= x + ancho
            and y <= ojo_derecho[1] <= y + alto
        )

        if izquierdo and derecho:
            return True

    return False


def ejecutar_optimizacion():

    imagenes = sorted(
        archivo
        for archivo in IMAGES_DIR.iterdir()
        if archivo.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not imagenes:
        raise FileNotFoundError("No se encontraron imágenes BioID.")

    configuraciones = [
        (scale, vecinos)
        for scale in SCALE_FACTORS
        for vecinos in MIN_NEIGHBORS_VALUES
    ]

    resultados = []

    print("=" * 65)
    print("EXPERIMENTO DE OPTIMIZACIÓN HAAR VS LBP")
    print("=" * 65)

    print(f"Imágenes: {len(imagenes)}")
    print(f"Configuraciones por clasificador: {len(configuraciones)}")
    print(f"Clasificadores: HAAR y LBP")

    # Calentar los clasificadores antes de medir
    primera = cv2.imread(
        str(imagenes[0]),
        cv2.IMREAD_GRAYSCALE
    )

    for tipo in ("haar", "lbp"):
        clasificador = cargar_clasificador(tipo)

        for scale, vecinos in configuraciones:
            clasificador.detectMultiScale(
                primera,
                scaleFactor=scale,
                minNeighbors=vecinos,
                minSize=MIN_SIZE
            )

    inicio_total = time.perf_counter()

    for indice, ruta_imagen in enumerate(imagenes, start=1):

        imagen = cv2.imread(
            str(ruta_imagen),
            cv2.IMREAD_GRAYSCALE
        )

        if imagen is None:
            continue

        ruta_anotacion = (
            ANNOTATIONS_DIR / f"{ruta_imagen.stem}.eye"
        )

        if not ruta_anotacion.exists():
            continue

        try:
            ojo_izquierdo, ojo_derecho = cargar_anotacion(
                ruta_anotacion
            )
        except (ValueError, OSError):
            continue

        for tipo in ("haar", "lbp"):

            clasificador = cargar_clasificador(tipo)

            for scale, vecinos in configuraciones:

                inicio = cv2.getTickCount()

                detecciones = clasificador.detectMultiScale(
                    imagen,
                    scaleFactor=scale,
                    minNeighbors=vecinos,
                    minSize=MIN_SIZE
                )

                fin = cv2.getTickCount()

                tiempo_ms = (
                    (fin - inicio)
                    / cv2.getTickFrequency()
                    * 1000
                )

                cobertura = ambos_ojos_dentro(
                    detecciones,
                    ojo_izquierdo,
                    ojo_derecho
                )

                resultados.append({
                    "imagen": ruta_imagen.name,
                    "clasificador": tipo.upper(),
                    "scaleFactor": scale,
                    "minNeighbors": vecinos,
                    "detecciones": len(detecciones),
                    "sin_deteccion": len(detecciones) == 0,
                    "ambos_ojos_cubiertos": cobertura,
                    "tiempo_ms": tiempo_ms
                })

        if indice % 100 == 0 or indice == len(imagenes):
            print(f"Procesadas: {indice}/{len(imagenes)}")

    tiempo_total = time.perf_counter() - inicio_total

    df = pd.DataFrame(resultados)

    if df.empty:
        raise RuntimeError("No se generaron resultados.")

    # Guardar resultados individuales
    ruta_detalle = TABLES_DIR / "optimizacion_detalle.csv"

    df.to_csv(
        ruta_detalle,
        index=False,
        encoding="utf-8-sig"
    )

    # Resumen por configuración
    resumen = df.groupby([
        "clasificador",
        "scaleFactor",
        "minNeighbors"
    ]).agg(
        imagenes_evaluadas=("imagen", "nunique"),
        tiempo_medio_ms=("tiempo_ms", "mean"),
        tiempo_mediano_ms=("tiempo_ms", "median"),
        desviacion_ms=("tiempo_ms", "std"),
        promedio_detecciones=("detecciones", "mean"),
        imagenes_sin_deteccion=("sin_deteccion", "sum"),
        ambos_ojos_cubiertos=("ambos_ojos_cubiertos", "sum")
    ).reset_index()

    resumen["cobertura_pct"] = (
        resumen["ambos_ojos_cubiertos"]
        / resumen["imagenes_evaluadas"]
        * 100
    )

    ruta_resumen = TABLES_DIR / "optimizacion_resumen.csv"

    resumen.to_csv(
        ruta_resumen,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nRESUMEN DE CONFIGURACIONES")
    print(
        resumen.sort_values(
            ["clasificador", "cobertura_pct"],
            ascending=[True, False]
        ).round(3).to_string(index=False)
    )

    print(f"\nTiempo total: {tiempo_total:.2f} segundos")
    print(f"Detalle: {ruta_detalle}")
    print(f"Resumen: {ruta_resumen}")


if __name__ == "__main__":
    ejecutar_optimizacion()
