import cv2
import pandas as pd

from src.config import (
    IMAGES_DIR,
    ANNOTATIONS_DIR,
    TABLES_DIR,
    IMAGE_EXTENSIONS,
)
from src.deteccion import detectar_rostros


def cargar_anotacion(ruta):
    """
    Lee las coordenadas LX, LY, RX, RY de BioID.
    """
    with open(ruta, "r", encoding="utf-8") as archivo:
        lineas = [
            linea.strip()
            for linea in archivo
            if linea.strip() and not linea.startswith("#")
        ]

    if not lineas:
        raise ValueError(f"Anotación vacía: {ruta}")

    valores = list(map(int, lineas[0].split()))

    if len(valores) != 4:
        raise ValueError(f"Formato incorrecto: {ruta}")

    lx, ly, rx, ry = valores

    return (lx, ly), (rx, ry)


def punto_dentro_rectangulo(punto, rectangulo):
    """
    Comprueba si un punto está dentro de un rectángulo.
    """
    px, py = punto
    x, y, ancho, alto = rectangulo

    return (
        x <= px <= x + ancho
        and y <= py <= y + alto
    )


def evaluar_cobertura_ojos():
    imagenes = sorted(
        archivo
        for archivo in IMAGES_DIR.iterdir()
        if archivo.suffix.lower() in IMAGE_EXTENSIONS
    )

    resultados = []

    print("=" * 65)
    print("VALIDACIÓN GEOMÉTRICA CON ANOTACIONES BIOID")
    print("=" * 65)

    for indice, ruta_imagen in enumerate(imagenes, start=1):

        ruta_anotacion = ANNOTATIONS_DIR / (
            ruta_imagen.stem + ".eye"
        )

        if not ruta_anotacion.exists():
            continue

        imagen = cv2.imread(
            str(ruta_imagen),
            cv2.IMREAD_GRAYSCALE
        )

        if imagen is None:
            continue

        try:
            ojo_izquierdo, ojo_derecho = cargar_anotacion(
                ruta_anotacion
            )
        except (ValueError, OSError):
            continue

        for tipo in ("haar", "lbp"):

            detecciones, tiempo_ms = detectar_rostros(
                imagen,
                tipo
            )

            mejor_cobertura = 0
            mejor_rectangulo = None

            for deteccion in detecciones:
                rectangulo = tuple(map(int, deteccion))

                cobertura = sum([
                    punto_dentro_rectangulo(
                        ojo_izquierdo, rectangulo
                    ),
                    punto_dentro_rectangulo(
                        ojo_derecho, rectangulo
                    )
                ])

                if cobertura > mejor_cobertura:
                    mejor_cobertura = cobertura
                    mejor_rectangulo = rectangulo

            resultados.append({
                "imagen": ruta_imagen.name,
                "clasificador": tipo.upper(),
                "detecciones": len(detecciones),
                "ojo_izquierdo_cubierto": (
                    mejor_rectangulo is not None
                    and punto_dentro_rectangulo(
                        ojo_izquierdo, mejor_rectangulo
                    )
                ),
                "ojo_derecho_cubierto": (
                    mejor_rectangulo is not None
                    and punto_dentro_rectangulo(
                        ojo_derecho, mejor_rectangulo
                    )
                ),
                "ambos_ojos_cubiertos": (
                    mejor_cobertura == 2
                ),
                "tiempo_ms": tiempo_ms,
            })

        if indice % 100 == 0 or indice == len(imagenes):
            print(f"Procesadas: {indice}/{len(imagenes)}")

    df = pd.DataFrame(resultados)

    if df.empty:
        raise RuntimeError("No se generaron resultados de validación.")

    ruta_csv = TABLES_DIR / "validacion_bioid.csv"

    df.to_csv(
        ruta_csv,
        index=False,
        encoding="utf-8-sig"
    )

    resumen = df.groupby("clasificador").agg(
        imagenes_evaluadas=("imagen", "nunique"),
        ambos_ojos_cubiertos=("ambos_ojos_cubiertos", "sum"),
        ojo_izquierdo_cubierto=("ojo_izquierdo_cubierto", "sum"),
        ojo_derecho_cubierto=("ojo_derecho_cubierto", "sum"),
        tiempo_medio_ms=("tiempo_ms", "mean")
    )

    resumen["cobertura_ambos_ojos_pct"] = (
        resumen["ambos_ojos_cubiertos"]
        / resumen["imagenes_evaluadas"] * 100
    )

    print("\nRESUMEN DE VALIDACIÓN")
    print(resumen.round(3).to_string())

    print(f"\nArchivo guardado: {ruta_csv}")


if __name__ == "__main__":
    evaluar_cobertura_ojos()
