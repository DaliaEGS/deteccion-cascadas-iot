
import cv2
import pandas as pd
import time

from src.config import IMAGES_DIR, TABLES_DIR, IMAGE_EXTENSIONS
from src.deteccion import detectar_rostros


def evaluar_conjunto():
    imagenes = sorted(
        archivo
        for archivo in IMAGES_DIR.iterdir()
        if archivo.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not imagenes:
        raise FileNotFoundError("No se encontraron imágenes en BioID.")

    resultados = []

    print("=" * 65)
    print("EVALUACIÓN DEL CONJUNTO BIOID: HAAR VS LBP")
    print("=" * 65)
    print(f"Total de imágenes: {len(imagenes)}")

    # Calentamiento de ambos clasificadores
    imagen_prueba = cv2.imread(str(imagenes[0]), cv2.IMREAD_GRAYSCALE)

    if imagen_prueba is None:
        raise ValueError("No se pudo cargar la imagen de calentamiento.")

    detectar_rostros(imagen_prueba, "haar")
    detectar_rostros(imagen_prueba, "lbp")

    inicio_total = time.perf_counter()

    for indice, ruta in enumerate(imagenes, start=1):

        imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

        if imagen is None:
            print(f"Imagen omitida: {ruta.name}")
            continue

        for tipo in ("haar", "lbp"):

            detecciones, tiempo_ms = detectar_rostros(imagen, tipo)

            resultados.append({
                "imagen": ruta.name,
                "clasificador": tipo.upper(),
                "rostros_detectados": len(detecciones),
                "tiempo_ms": tiempo_ms,
                "coordenadas": str([
                    tuple(map(int, d)) for d in detecciones
                ])
            })

        if indice % 100 == 0 or indice == len(imagenes):
            print(f"Procesadas: {indice}/{len(imagenes)}")

    tiempo_total = time.perf_counter() - inicio_total

    df = pd.DataFrame(resultados)

    ruta_csv = TABLES_DIR / "evaluacion_bioid.csv"
    df.to_csv(ruta_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 65)
    print("RESUMEN DE RESULTADOS")
    print("=" * 65)

    resumen = df.groupby("clasificador").agg(
        imagenes_evaluadas=("imagen", "nunique"),
        promedio_detecciones=("rostros_detectados", "mean"),
        imagenes_sin_deteccion=(
            "rostros_detectados",
            lambda x: (x == 0).sum()
        ),
        tiempo_medio_ms=("tiempo_ms", "mean"),
        tiempo_mediano_ms=("tiempo_ms", "median"),
        desviacion_ms=("tiempo_ms", "std")
    )

    print(resumen.round(4).to_string())

    print(f"\nTiempo total: {tiempo_total:.2f} segundos")
    print(f"CSV guardado en: {ruta_csv}")


if __name__ == "__main__":
    evaluar_conjunto()
