
from pathlib import Path
import cv2

# Directorio raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent

# Directorios de datos
DATA_DIR = BASE_DIR / "data"
BIOID_DIR = DATA_DIR / "raw" / "bioid"
IMAGES_DIR = BIOID_DIR / "imagenes"
ANNOTATIONS_DIR = BIOID_DIR / "anotaciones"

# Directorios de resultados
RESULTS_DIR = BASE_DIR / "resultados"
TABLES_DIR = RESULTS_DIR / "tablas"
IMAGES_RESULTS_DIR = RESULTS_DIR / "imagenes"

# Clasificador Haar
HAAR_FACE_MODEL = (
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Clasificador LBP
LBP_FACE_MODEL = (
    BASE_DIR / "modelos" / "lbp" / "lbpcascade_frontalface.xml"
)

# Parámetros de detección
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
MIN_SIZE = (30, 30)

# Extensiones de imágenes
IMAGE_EXTENSIONS = (".pgm", ".png", ".jpg", ".jpeg")

# Crear directorios de resultados
TABLES_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
