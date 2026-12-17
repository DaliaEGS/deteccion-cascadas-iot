
import pandas as pd
import matplotlib.pyplot as plt

from src.config import TABLES_DIR, IMAGES_RESULTS_DIR


def generar_graficas():

    ruta_evaluacion = TABLES_DIR / "evaluacion_bioid.csv"
    ruta_validacion = TABLES_DIR / "validacion_bioid.csv"

    if not ruta_evaluacion.exists():
        raise FileNotFoundError(
            "No existe evaluacion_bioid.csv. "
            "Ejecuta primero src.evaluacion."
        )

    if not ruta_validacion.exists():
        raise FileNotFoundError(
            "No existe validacion_bioid.csv. "
            "Ejecuta primero src.validacion."
        )

    evaluacion = pd.read_csv(ruta_evaluacion)
    validacion = pd.read_csv(ruta_validacion)

    resumen_tiempo = evaluacion.groupby(
        "clasificador"
    )["tiempo_ms"].mean()

    resumen_cobertura = validacion.groupby(
        "clasificador"
    )["ambos_ojos_cubiertos"].mean() * 100

    resumen_detecciones = evaluacion.groupby(
        "clasificador"
    )["rostros_detectados"].mean()

    clasificadores = ["HAAR", "LBP"]

    # 1. Tiempo promedio
    plt.figure(figsize=(8, 5))

    valores = [
        resumen_tiempo.get(tipo, 0)
        for tipo in clasificadores
    ]

    barras = plt.bar(
        clasificadores,
        valores
    )

    plt.title("Tiempo promedio de detección")
    plt.ylabel("Tiempo (ms)")
    plt.xlabel("Clasificador")

    plt.bar_label(
        barras,
        fmt="%.2f ms",
        padding=3
    )

    plt.tight_layout()
    plt.savefig(
        IMAGES_RESULTS_DIR / "comparacion_tiempo.png",
        dpi=300
    )
    plt.close()

    # 2. Cobertura de ambos ojos
    plt.figure(figsize=(8, 5))

    valores = [
        resumen_cobertura.get(tipo, 0)
        for tipo in clasificadores
    ]

    barras = plt.bar(
        clasificadores,
        valores
    )

    plt.title("Cobertura geométrica de ambos ojos")
    plt.ylabel("Cobertura (%)")
    plt.xlabel("Clasificador")
    plt.ylim(0, 100)

    plt.bar_label(
        barras,
        fmt="%.2f%%",
        padding=3
    )

    plt.tight_layout()
    plt.savefig(
        IMAGES_RESULTS_DIR / "comparacion_cobertura.png",
        dpi=300
    )
    plt.close()

    # 3. Promedio de rostros detectados
    plt.figure(figsize=(8, 5))

    valores = [
        resumen_detecciones.get(tipo, 0)
        for tipo in clasificadores
    ]

    barras = plt.bar(
        clasificadores,
        valores
    )

    plt.title("Promedio de detecciones por imagen")
    plt.ylabel("Número promedio de detecciones")
    plt.xlabel("Clasificador")

    plt.bar_label(
        barras,
        fmt="%.3f",
        padding=3
    )

    plt.tight_layout()
    plt.savefig(
        IMAGES_RESULTS_DIR / "comparacion_detecciones.png",
        dpi=300
    )
    plt.close()

    print("=" * 55)
    print("GRÁFICAS GENERADAS CORRECTAMENTE")
    print("=" * 55)

    print("1. comparacion_tiempo.png")
    print("2. comparacion_cobertura.png")
    print("3. comparacion_detecciones.png")

    print(f"\nDirectorio: {IMAGES_RESULTS_DIR}")


if __name__ == "__main__":
    generar_graficas()
