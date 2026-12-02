# Parallel Fashion Intelligence Challenge

Inferencia de baja latencia sobre Fashion-MNIST (TC2038, Capítulo 6). El proyecto compara una red plana contra una jerarquía
(router + especialistas) y mide el tiempo de respuesta con PyTorch, con backends propios en C++ (OpenMP + SIMD) y CUDA (cuDNN, cuBLAS, kernels
propios), y con MPI. El entrenamiento es solo preparación: todo lo que se mide es inferencia sobre checkpoints congelados.

Las conclusiones y sus advertencias están en [CONCLUSIONES.txt](CONCLUSIONES.txt). Las tablas completas están en `results/` (ver más abajo).

## Resumen

| | Plano (MLP 784-256-128-10) | Jerarquía (router + 3 especialistas) |
|---|---|---|
| Parámetros | 235,146 | 231,597 (113,281 activos en promedio) |
| Exactitud en test | 0.8919 | 0.9022 |
| Macro-F1 | 0.8920 | 0.9024 |

La jerarquía no redujo el tiempo de respuesta en este problema (detalles y límites en `CONCLUSIONES.txt`). Los backends propios coinciden con PyTorch
(0 diferencias de predicción) y son más rápidos que PyTorch con batch 1 y con lotes en GPU, pero más lentos con lotes grandes en CPU.

## Estructura

```
src/            Python: datos, entrenamiento, referencias PyTorch, benchmarks, análisis, MPI con mpi4py
cpp/            C++/CUDA: backend CPU (OpenMP+SIMD), backend GPU (cuDNN/cuBLAS/CUDA), MPI, benchmark
docker/         Dockerfile con CUDA 12.4, cuDNN 9, OpenMPI y PyTorch (para la Parte 3)
part3/          run_all.sh: orquesta compilación, verificación, ablación, benchmarks y MPI dentro del contenedor
data/fashion/   Fashion-MNIST (.gz oficiales) y su licencia
checkpoints/    Pesos congelados (plano, router, tres especialistas) y estadísticas de normalización
export/         Pesos en binario float32, imágenes de test, secuencias de benchmark y salidas de referencia de PyTorch
results/        Índices del split, métricas, CSV por petición, tablas y gráficas (p3/ contiene la Parte 3)
```

## Organización por partes

1. **Parte 1, referencia plana:** `src/common.py`, `src/train_flat.py`, `src/bench_flat.py`, `src/analyze_flat.py`.
2. **Parte 2, jerarquía en PyTorch:** `src/hier.py`, `src/train_hier.py`, `src/analyze_hier.py`.
3. **Parte 3, implementación propia:** `cpp/`, `src/export_weights.py`, `src/verify_custom.py`, `src/mpi_hier_torch.py`, `src/analyze_p3.py`, `part3/run_all.sh`.

## Diseño

- **Datos:** el entrenamiento oficial se divide en 50,000 imágenes de entrenamiento y 10,000 de validación, estratificado, con semilla 0.
  Los índices están en `results/split_indices.json`. La normalización (media y desviación) se ajusta solo con las 50,000 de entrenamiento y se guarda en
  `checkpoints/norm.json`. El conjunto de test se evalúa una sola vez, con el diseño ya congelado.
- **Grupos:** Upper-body {0, 2, 4, 6}, Lower/full-body {1, 3}, Footwear {5, 7, 9}, Accessories {8}. Bag es un grupo de un solo elemento, sin especialista.
  La ruta sale solo de la imagen, nunca de la etiqueta.
- **Modelos:** router MLP 784-64-4; Upper-body CNN de dos convoluciones 3x3 y dos capas densas; Lower y Footwear MLP pequeños.
  Todos los especialistas son más pequeños que el modelo plano.
- **Medición:** la métrica principal es la latencia de punta a punta con una imagen (preprocesado, transferencias, ruteo, comunicación y sincronización).
  Se hacen 20 peticiones de calentamiento y 1,000 medidas con batch 1 (100 con batch 64 y 256), repetidas 5 veces en procesos nuevos.
  Se reportan mediana, p95 y p99 con intervalos bootstrap al 95 %.
- **Precisión:** FP32 (en GPU se desactiva TF32).

## Requisitos

- **Partes 1 y 2:** Python 3.12, `torch==2.6.0` (CUDA 12.4 si quieres medir en GPU), `numpy<2.3`, `scikit-learn`, `matplotlib`, `psutil`.
- **Parte 3:** Docker con soporte de GPU NVIDIA (en Windows, Docker Desktop con WSL2), y una GPU NVIDIA. El `Makefile` compila para `sm_86`
  (RTX 30xx); cambia `GPUARCH` en `cpp/Makefile` si tu GPU es otra. La imagen pesa unos 22 GB.
- Los datos ya están en `data/fashion/`. Si no los tienes, descarga los cuatro `.gz` de
  [fashion-mnist](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) en esa carpeta.

```bash
pip install numpy"<2.3" scikit-learn matplotlib psutil
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## Cómo reproducir

Todos los comandos se ejecutan desde la raíz del repositorio. Los checkpoints, los índices del split y los archivos de `export/` ya están incluidos;
los pasos 1 a 3 sirven para regenerarlos.

### Partes 1 y 2 (PyTorch)

```bash
python src/train_flat.py            # entrena y congela el modelo plano; escribe results/flat_accuracy.json
python src/train_hier.py            # entrena router y especialistas; escribe results/hier_accuracy.json
python src/run_bench_flat.py        # benchmark plano y jerarquía, CPU (1, 4, 8 hilos) y GPU; tablas en results/*.md
```

`run_bench_flat.py` lanza unos 120 procesos y tarda un buen rato. Cierra otras aplicaciones mientras corre: la medición es sensible al ruido.
Los CSV por petición quedan en `results/raw/`. Para regenerar solo las tablas: `python src/analyze_flat.py` y `python src/analyze_hier.py`.

### Parte 3 (C++, CUDA y MPI, dentro de Docker)

```bash
python src/export_weights.py        # opcional: regenera export/ a partir de los checkpoints
docker build -t fashion-hpc -f docker/Dockerfile docker
```

Los siguientes comandos están escritos para PowerShell; en Linux o macOS usa `$(pwd)` en lugar de `${PWD}`.

```powershell
# compilar (cpp/bench_cpu, bench_gpu, mpi_cpu, mpi_gpu) y guardar versiones y hardware en results/p3/
docker run --rm --gpus all -v "${PWD}:/work" fashion-hpc bash part3/run_all.sh build

# corrección contra PyTorch: debe terminar con ALL PASS (detalle en results/p3/verify/correctness.json)
docker run --rm --gpus all -v "${PWD}:/work" fashion-hpc bash part3/run_all.sh verify

# ablación de la capa densa: escalar, SIMD, SIMD + OpenMP (results/p3/kernel_ablation.csv)
docker run --rm --gpus all -v "${PWD}:/work" fashion-hpc bash part3/run_all.sh kernels

# benchmarks completos (propio vs PyTorch emparejado) y MPI con 1, 2 y 4 rangos: tardan mucho
docker run --rm --gpus all -v "${PWD}:/work" fashion-hpc bash part3/run_all.sh bench mpi
```

Luego, fuera del contenedor, genera las tablas con intervalos bootstrap:

```bash
python src/analyze_p3.py            # escribe results/p3/results_p3.md
```

Los CSV por petición de la Parte 3 quedan en `results/p3/raw/`. También puedes ejecutar los binarios a mano dentro del contenedor, por ejemplo:

```bash
./cpp/bench_gpu --backend gpu --model hier --batch 1 --out /tmp/t
mpirun --oversubscribe --bind-to core -n 4 ./cpp/mpi_cpu --backend cpu --threads 1 --batch 256 --out /tmp/t
```

Para compilar solo la parte de CPU sin Docker (Linux con g++ y OpenMP): `make -C cpp bench_cpu`. Las compilaciones de GPU y MPI necesitan `nvcc`, cuDNN y OpenMPI.

## Qué hace cada backend

- **CPU propio** (`cpp/cpu_backend.cpp`): capa densa con `#pragma omp simd reduction` y `parallel for collapse(2)` (cada hilo escribe salidas distintas),
  convolución 3x3 con ReLU fusionada y vectorizada a lo largo de la fila, max-pool y preprocesado. La variante escalar (`cpp/cpu_scalar.cpp`) se compila con
  `-fno-tree-vectorize` y sirve de línea base. El reporte del compilador queda en `results/p3/vectorization_report.txt`.
- **GPU propio** (`cpp/gpu_backend.cu`): convolución y pooling con cuDNN (convolución + sesgo + ReLU fusionados; algoritmo, descriptores para los tamaños de lote
  usuales y workspace preparados antes de medir), GEMM con cuBLAS y kernels CUDA propios (preprocesado, sesgo + ReLU, gather por grupo, argmax).
  Usa pinned memory, un solo stream y una sincronización por petición.
- **MPI** (`cpp/mpi_hier.cpp`): el rango 0 hace preprocesado y router; los demás alojan a los especialistas. Cada petición viaja en un mensaje con
  identificadores y datos, y el rango 0 devuelve las etiquetas en el orden original. Los rangos vacíos reciben una cabecera y no responden, así que no hay
  bloqueos. La latencia se mide solo con el reloj del rango 0. `src/mpi_hier_torch.py` implementa el mismo protocolo con PyTorch y mpi4py, para comparar
  sistemas equivalentes.

## Límites a tener en cuenta

- Los números de las Partes 1 y 2 se midieron con PyTorch en Windows nativo; los de la Parte 3 usan PyTorch dentro del contenedor (WSL2), y solo
  son comparables entre sí dentro de la misma parte.
- Con una sola GPU, los rangos MPI que comparten GPU miden contención, no escalamiento multi-GPU.
- No hay control del governor de CPU ni garantía de máquina en reposo; cualquier diferencia dentro de la variación entre corridas debe leerse como
  "sin cambio medible".
- Ausente por ahora: pruebas de peticiones concurrentes, TF32 o precisión mixta, particiones híbridas CPU-GPU y evidencia de paralelismo a nivel de
  instrucción con `perf` o ensamblador.

## Licencia y datos

Fashion-MNIST es de Zalando Research (licencia MIT, en `data/LICENSE-fashion-mnist`). Cita: Xiao, Rasul y Vollgraf, "Fashion-MNIST: a Novel Image Dataset
for Benchmarking Machine Learning Algorithms" (2017).
