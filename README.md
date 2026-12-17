# Detección eficiente en el borde: Haar vs. LBP

## Descripción

Proyecto académico de visión artificial enfocado en la implementación, evaluación y comparación de clasificadores en cascada Haar y LBP para la detección facial en dispositivos con recursos computacionales limitados.

El proyecto busca identificar las diferencias entre ambos clasificadores en términos de velocidad de procesamiento, cobertura geométrica de las regiones faciales y consumo de recursos computacionales, como etapa experimental para su posible integración en una plataforma IoT médica basada en Raspberry Pi.

## Objetivo general

Evaluar y comparar el rendimiento de los clasificadores Haar y LBP para la detección facial, considerando el tiempo de procesamiento, el comportamiento de detección y el consumo de CPU y memoria RAM, con el propósito de analizar su viabilidad en dispositivos de computación en el borde (Edge Computing).

## Tecnologías utilizadas

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Psutil
- Git y GitHub
- Raspberry Pi 5 (plataforma prevista para pruebas posteriores)

## Conjunto de datos

Se utiliza el conjunto de datos **BioID Face Database**, compuesto por 1,521 imágenes faciales en escala de grises.

Las imágenes cuentan con archivos de anotación `.eye` que contienen las coordenadas de los ojos izquierdo y derecho.

Estas coordenadas se utilizan como referencia geométrica para comprobar si las regiones faciales detectadas contienen ambos puntos oculares. Esta evaluación representa una medida de cobertura geométrica y no equivale a métricas convencionales de precisión, sensibilidad o recall, debido a que el conjunto utilizado no proporciona cajas delimitadoras faciales de referencia.

## Métodos de detección

### Haar Cascade

Clasificador en cascada basado en características Haar. Se utiliza el modelo frontal predeterminado de OpenCV:

`haarcascade_frontalface_default.xml`

### LBP Cascade

Clasificador en cascada basado en patrones binarios locales (Local Binary Patterns). Se utiliza un modelo de detección facial LBP externo almacenado en:

`modelos/lbp/lbpcascade_frontalface.xml`

## Metodología

1. Preparación y carga del conjunto de datos BioID.
2. Lectura de imágenes en escala de grises.
3. Implementación de los clasificadores Haar y LBP.
4. Evaluación de ambos métodos sobre las 1,521 imágenes.
5. Medición del tiempo de procesamiento por imagen.
6. Validación geométrica mediante las coordenadas oculares anotadas.
7. Optimización experimental de los parámetros `scaleFactor` y `minNeighbors`.
8. Comparación visual de las detecciones.
9. Evaluación del consumo de CPU y memoria RAM.
10. Análisis comparativo de los resultados.

## Métricas de evaluación

- Tiempo promedio de procesamiento por imagen (ms).
- Tiempo total de ejecución (s).
- Número promedio de detecciones.
- Imágenes sin detecciones.
- Cobertura geométrica de ambos puntos oculares.
- Utilización promedio de CPU del proceso.
- Utilización de CPU normalizada respecto a los núcleos lógicos.
- Consumo promedio y máximo de memoria RAM.

## Resultados experimentales en Windows 11

La evaluación inicial se realizó utilizando las 1,521 imágenes de BioID.

| Métrica | Haar | LBP |
|---|---:|---:|
| Imágenes evaluadas | 1,521 | 1,521 |
| Tiempo promedio | 10.32 ms | 6.02 ms |
| Detecciones promedio | 1.0145 | 0.8928 |
| Imágenes sin detección | 64 | 207 |
| Cobertura de ambos ojos | 95.66% | 86.19% |

### Evaluación de recursos computacionales

Se realizó una prueba adicional con 300 imágenes, utilizando los parámetros `scaleFactor=1.05` y `minNeighbors=3`.

| Métrica | Haar | LBP |
|---|---:|---:|
| Tiempo promedio | 18.95 ms | 11.83 ms |
| CPU normalizada | 36.55% | 35.98% |
| RAM promedio | 204.17 MB | 208.05 MB |

**Nota:** La CPU normalizada representa el porcentaje de capacidad total de los 12 núcleos lógicos del equipo de prueba. La memoria corresponde al proceso completo de Python, no exclusivamente al clasificador.

Los resultados corresponden al equipo Windows 11 y no deben interpretarse como resultados de ejecución en Raspberry Pi.

## Optimización de parámetros

Se evaluaron distintas combinaciones de:

- `scaleFactor`: 1.05, 1.10 y 1.20.
- `minNeighbors`: 3, 5 y 7.
- `minSize`: (30, 30).

La selección de parámetros depende del equilibrio entre cobertura geométrica y tiempo de procesamiento. Las configuraciones con mayor cobertura no necesariamente son las más rápidas.

## Estructura del proyecto

```text
deteccion-cascadas-iot/
├── data/
│   ├── raw/
│   │   └── bioid/
│   └── processed/
├── modelos/
│   ├── haar/
│   └── lbp/
├── src/
│   ├── config.py
│   ├── deteccion.py
│   ├── prueba_deteccion.py
│   ├── evaluacion.py
│   ├── validacion.py
│   ├── visualizacion.py
│   ├── comparacion_visual.py
│   ├── optimizacion.py
│   ├── recursos.py
│   ├── analisis.py
│   └── graficas.py
├── resultados/
│   ├── imagenes/
│   └── tablas/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Instalación

Clonar el repositorio:

```bash
git clone https://github.com/DaliaEGS/deteccion-cascadas-iot.git
cd deteccion-cascadas-iot
```

Crear y activar un entorno virtual en Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

Antes de ejecutar las evaluaciones, descargar y extraer el conjunto de datos BioID en la ruta:

`data/raw/bioid/`

Las imágenes deben ubicarse en `imagenes/` y las anotaciones correspondientes en `anotaciones/`.

## Ejecución

Los módulos principales se ejecutan desde la raíz del proyecto:

```bash
python -m src.prueba_deteccion
python -m src.evaluacion
python -m src.validacion
python -m src.visualizacion
python -m src.comparacion_visual
python -m src.optimizacion
python -m src.analisis
python -m src.recursos
```

## Estado del proyecto

**Etapa experimental en Windows 11 completada.**

Pendiente:

- Despliegue y pruebas de rendimiento en Raspberry Pi 5.
- Comparación entre los resultados obtenidos en Windows y Raspberry Pi.
- Análisis de viabilidad para su integración en una arquitectura IoT médica.

## Autoría

Proyecto académico – Visión Artificial e IoT Médico.