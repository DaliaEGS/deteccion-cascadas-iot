
import pandas as pd

from src.config import TABLES_DIR


def ejecutar_analisis():

    ruta_evaluacion = TABLES_DIR / "evaluacion_bioid.csv"
    ruta_validacion = TABLES_DIR / "validacion_bioid.csv"

    evaluacion = pd.read_csv(ruta_evaluacion)
    validacion = pd.read_csv(ruta_validacion)

    # Estadísticas de tiempo
    tiempo = evaluacion.groupby("clasificador").agg(
        tiempo_promedio_ms=("tiempo_ms", "mean"),
        tiempo_mediano_ms=("tiempo_ms", "median"),
        desviacion_tiempo_ms=("tiempo_ms", "std"),
        imagenes_sin_deteccion=(
            "rostros_detectados",
            lambda x: (x == 0).sum()
        ),
        promedio_detecciones=("rostros_detectados", "mean")
    )

    # Cobertura geométrica
    cobertura = validacion.groupby("clasificador").agg(
        imagenes_evaluadas=("imagen", "nunique"),
        ambos_ojos_cubiertos=("ambos_ojos_cubiertos", "sum")
    )

    cobertura["cobertura_pct"] = (
        cobertura["ambos_ojos_cubiertos"]
        / cobertura["imagenes_evaluadas"] * 100
    )

    # Unir resultados
    resumen = tiempo.join(cobertura)

    haar = resumen.loc["HAAR"]
    lbp = resumen.loc["LBP"]

    diferencia_tiempo = (
        (haar["tiempo_promedio_ms"] -
         lbp["tiempo_promedio_ms"])
        / haar["tiempo_promedio_ms"]
    ) * 100

    diferencia_cobertura = (
        haar["cobertura_pct"] -
        lbp["cobertura_pct"]
    )

    relacion_velocidad = (
        haar["tiempo_promedio_ms"] /
        lbp["tiempo_promedio_ms"]
    )

    print("=" * 65)
    print("ANÁLISIS COMPARATIVO HAAR VS LBP")
    print("=" * 65)

    print("\nESTADÍSTICAS POR CLASIFICADOR")
    print(resumen.round(4).to_string())

    print("\nDIFERENCIAS ENTRE CLASIFICADORES")
    print(
        f"Reducción de tiempo de LBP respecto a Haar: "
        f"{diferencia_tiempo:.2f}%"
    )

    print(
        f"Ventaja de cobertura de Haar: "
        f"{diferencia_cobertura:.2f} puntos porcentuales"
    )

    print(
        f"Relación de velocidad Haar/LBP: "
        f"{relacion_velocidad:.2f}x"
    )

    print("\nINTERPRETACIÓN AUTOMÁTICA")

    if lbp["tiempo_promedio_ms"] < haar["tiempo_promedio_ms"]:
        print("LBP presentó menor tiempo promedio de procesamiento.")

    if haar["cobertura_pct"] > lbp["cobertura_pct"]:
        print("Haar presentó mayor cobertura geométrica de ambos ojos.")

    print(
        "\nNota: la cobertura geométrica no equivale "
        "a precisión o sensibilidad facial."
    )

    # Exportar resumen
    ruta_salida = TABLES_DIR / "resumen_comparativo.csv"

    resumen.to_csv(
        ruta_salida,
        encoding="utf-8-sig"
    )

    print(f"\nResumen exportado: {ruta_salida}")


if __name__ == "__main__":
    ejecutar_analisis()
