
import cv2
import matplotlib.pyplot as plt

from src.config import (
    IMAGES_DIR,
    ANNOTATIONS_DIR,
    IMAGES_RESULTS_DIR,
)
from src.deteccion import detectar_rostros
from src.validacion import cargar_anotacion


def generar_comparacion(nombre_imagen="BioID_0000.pgm"):

    ruta_imagen = IMAGES_DIR / nombre_imagen
    ruta_anotacion = ANNOTATIONS_DIR / (
        ruta_imagen.stem + ".eye"
    )

    imagen = cv2.imread(str(ruta_imagen))

    if imagen is None:
        raise FileNotFoundError(
            f"No se pudo cargar: {ruta_imagen}"
        )

    if not ruta_anotacion.exists():
        raise FileNotFoundError(
            f"No existe la anotación: {ruta_anotacion}"
        )

    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

    ojo_izquierdo, ojo_derecho = cargar_anotacion(
        ruta_anotacion
    )

    imagenes = []

    for tipo in ("haar", "lbp"):

        detecciones, tiempo_ms = detectar_rostros(
            gris,
            tipo
        )

        resultado = imagen.copy()

        for x, y, ancho, alto in detecciones:

            cv2.rectangle(
                resultado,
                (x, y),
                (x + ancho, y + alto),
                (0, 255, 0),
                2
            )

        # Marcar coordenadas reales de los ojos
        for punto in (ojo_izquierdo, ojo_derecho):

            cv2.circle(
                resultado,
                punto,
                4,
                (0, 0, 255),
                -1
            )

        titulo = (
            f"{tipo.upper()} | "
            f"{len(detecciones)} detecciones | "
            f"{tiempo_ms:.2f} ms"
        )

        imagenes.append((resultado, titulo))

    # Mostrar imagen original y resultados
    figura, ejes = plt.subplots(1, 3, figsize=(15, 5))

    ejes[0].imshow(
        cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    )
    ejes[0].set_title("Imagen original")

    for indice, (resultado, titulo) in enumerate(imagenes):

        ejes[indice + 1].imshow(
            cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB)
        )

        ejes[indice + 1].set_title(titulo)

    for eje in ejes:
        eje.axis("off")

    figura.suptitle(
        "Comparación visual de detectores faciales - BioID"
    )

    plt.tight_layout()

    ruta_salida = (
        IMAGES_RESULTS_DIR / "comparacion_visual_bioid.png"
    )

    plt.savefig(
        ruta_salida,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(f"\nImagen guardada en: {ruta_salida}")


if __name__ == "__main__":
    generar_comparacion()
