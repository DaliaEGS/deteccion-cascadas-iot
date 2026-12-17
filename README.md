# Detección eficiente en el borde: Haar vs. LBP

## Descripción

Proyecto de visión artificial enfocado en la evaluación y comparación de clasificadores en cascada Haar y LBP para la detección de rostros y ojos en una plataforma IoT médica basada en Raspberry Pi.

El objetivo es identificar qué clasificador ofrece un mejor equilibrio entre precisión, velocidad de procesamiento y consumo de recursos en dispositivos embebidos.

## Objetivo

Evaluar la viabilidad de los clasificadores Haar y LBP en una Raspberry Pi con recursos limitados, utilizando la detección como una representación compacta de información.

En lugar de transmitir la imagen completa, el nodo emisor enviará únicamente la región detectada y sus coordenadas.

## Tecnologías

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Psutil
- Raspberry Pi

## Estructura del proyecto

```text
deteccion-cascadas-iot/
├── data/
│   ├── raw/
│   └── processed/
├── modelos/
│   ├── haar/
│   └── lbp/
├── src/
├── resultados/
│   ├── imagenes/
│   └── tablas/
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Metodología

1. Carga de imágenes en escala de grises.
2. Aplicación opcional de CLAHE.
3. Detección de rostros y ojos mediante clasificadores Haar y LBP.
4. Recorte de regiones detectadas y almacenamiento de coordenadas.
5. Evaluación de rendimiento.
6. Comparación de resultados.

## Métricas de evaluación

- Cuadros por segundo (FPS).
- Tiempo de procesamiento por imagen.
- Uso de CPU.
- Consumo de memoria RAM.
- Detecciones correctas.
- Falsos positivos.
- Tamaño de los datos transmitidos.

## Conjunto de datos

WIDER FACE.

## Entregables

- Código de detección y recorte.
- Comparación de clasificadores Haar y LBP.
- Imágenes con las detecciones dibujadas.
- Tabla comparativa de rendimiento en Raspberry Pi.
- Discusión sobre precisión, velocidad y eficiencia de transmisión.

## Estado del proyecto

En desarrollo.

## Autoría

Proyecto académico – Visión Artificial e IoT Médico.