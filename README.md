# Códigos de la tesis

Repositorio con el procesamiento de datos GPS y las simulaciones numéricas utilizadas para estudiar el movimiento de la tortuga terrestre argentina (*Chelonoidis chilensis*).

## GPS

Código asociado al análisis de datos experimentales:

- `filter_data.ipynb`: filtrado de registros GPS, eliminación de mediciones inválidas y detección de datos duplicados.
- `ruido_GPS_nocturno.ipynb`: caracterización del error del GPS y su correlación temporal.
- `comportamiento_diario.ipynb`: cálculo de P(d), MSD diario, clasificación de trayectorias diarias y detección de la hora de salida.
- `Burrow_Evolution_Metrics.ipynb`: análisis estacional de refugios, tipos de caminata y radio de giro.
- `Song2010_scaling_laws.ipynb`: análisis de la revisita y la selección de refugios según las leyes de escala estudiadas por Song et al.
- `Functions.py`: funciones auxiliares utilizadas en los distintos análisis.
- `build_burrows_expanding.py`: construcción y asignación de refugios mediante ventanas nocturnas expandibles.
- `debug_refuges.py`: herramientas para verificar la asignación de refugios.

## Modelo Simple

Implementaciones iniciales del modelo estocástico con dos estados:

- `caminante_dos_estados.ipynb`: modelo *Stop and Go* con ley de potencias, error del GPS, hora de salida y variabilidad de la velocidad.
- `Caminante_dos_estados_T_cte.ipynb`: variante con tiempos constantes en los estados de movimiento y reposo.

## Modelos por tipo de día

Modelado separado de los tres tipos de trayectorias identificados:

- `Modelo_Reposo.ipynb`: individuos quietos en el refugio, representados únicamente por el error del GPS.
- `Modelo_Cambio_de_refugio.ipynb`: caminatas que finalizan en un refugio distinto al de partida.
- `Modelo_Exploracion_y_retorno.ipynb`: caminatas que incorporan memoria y llevan al individuo de regreso a su refugio.
- `Modelo_anual.ipynb`: combinación ponderada de los tres submodelos.
- `Apendice_metricas.ipynb`: análisis adicionales y sensibilidad incluidos en los apéndices de la tesis.

## Modelos viejos cluster

Versiones anteriores utilizadas en barridos de parámetros mediante CPU o GPU:

- `GPU_FINAL_Noches_v2.py`: simulaciones optimizadas para GPU.
- `LogNormal_CPU_FINAL.py`: barridos con velocidades variables según una distribución lognormal.

## Organización respecto de la tesis

- **Capítulo 1:** preparación y caracterización de los datos de GPS; carpeta `GPS/`.
- **Capítulo 2:** construcción progresiva del modelo *Stop and Go*; carpeta `Modelo Simple/`.
- **Capítulo 3:** clasificación y modelado de reposo, exploración y retorno, y cambio de refugio; carpeta `Modelos por tipo de día/`.
- **Capítulo 4:** variación estacional de trayectorias, refugios y horas de salida; notebooks de `GPS/` y `Modelos por tipo de día/`.
- **Apéndices:** tiempos constantes, sensibilidad al umbral de clasificación y implementaciones numéricas; variantes presentes en `Modelo Simple/` y `Modelos por tipo de día/`.

## Ejecución

La mayor parte del análisis se realizó en Jupyter Notebook. Los notebooks requieren datos locales de GPS y las librerías habituales de Python para cálculo numérico y visualización, como NumPy, pandas, SciPy y Matplotlib.
