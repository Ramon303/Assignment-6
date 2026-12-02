#!/bin/bash
# Run inside the container from /work (the repo root):  bash part3/run_all.sh [stage ...]
# stages: build verify kernels bench mpi   (default: all)
set -e
cd /work
export PYTHONPATH=/work/src
R=results/p3; RAW=$R/raw; V=$R/verify
mkdir -p $RAW $V
CORES=${CORES:-0-15}
# OpenMP threads are pinned to cores in order; library thread counts (PyTorch intra-op) are set explicitly per run.
export OMP_PROC_BIND=close OMP_PLACES=cores
stages=${@:-build verify kernels bench mpi}
has() { [[ " $stages " == *" $1 "* ]]; }

if has build; then
  make -C cpp clean && make -C cpp 2>&1 | tail -5
  cp cpp/vec_report.txt $R/vectorization_report.txt
  python3 - <<'EOF' > $R/versions.txt
import torch, subprocess
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
for c in (["g++","--version"],["nvcc","--version"],["mpirun","--version"],["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"]):
    print(subprocess.run(c,capture_output=True,text=True).stdout.strip().splitlines()[-1 if c[0]=="nvcc" else 0])
EOF
  (lscpu | head -20; nproc) > $R/hardware.txt
fi

if has verify; then
  ./cpp/bench_cpu --action verify --backend cpu --threads 4 --dir export --out $V
  ./cpp/bench_gpu --action verify --backend gpu --dir export --out $V
  for P in 1 2 3 4; do
    mpirun --oversubscribe --bind-to none -n $P ./cpp/mpi_cpu --action verify --backend cpu --threads 1 --out $V
    mpirun --oversubscribe --bind-to none -n $P ./cpp/mpi_gpu --action verify --backend gpu --threads 1 --out $V
    mpirun --oversubscribe --bind-to none -n $P python3 src/mpi_hier_torch.py --action verify --backend cpu --out $V
  done
  python3 src/verify_custom.py $V
fi

if has kernels; then
  # dense 784->256 (the flat net's first layer), batch 256 and batch 1: scalar vs SIMD vs SIMD+OpenMP
  echo variant,threads,B,I,O,min_us,median_us,gflops,gbps_compulsory > $R/kernel_ablation.csv
  for B in 1 256; do
    ./cpp/bench_cpu --action kernel --dense 0 --threads 1 --B $B --I 784 --O 256 >> $R/kernel_ablation.csv
    ./cpp/bench_cpu --action kernel --dense 1 --threads 1 --B $B --I 784 --O 256 >> $R/kernel_ablation.csv
    for T in 1 2 4 8 16; do ./cpp/bench_cpu --action kernel --dense 2 --threads $T --B $B --I 784 --O 256 >> $R/kernel_ablation.csv; done
  done
fi

if has bench; then
  for M in flat hier; do
    for B in 1 64 256; do
      for r in 0 1 2 3 4; do
        for T in 1 4 8; do
          ./cpp/bench_cpu --backend cpu --model $M --threads $T --batch $B --rep $r --out $RAW
          python3 src/bench_flat.py --device cpu --model $M --threads $T --batch $B --rep $r --out $RAW
        done
        ./cpp/bench_gpu --backend gpu --model $M --threads 1 --batch $B --rep $r --out $RAW
        python3 src/bench_flat.py --device cuda --model $M --threads 1 --batch $B --rep $r --out $RAW
      done
    done
  done
fi

if has mpi; then
  # one rank per core: OMP_PROC_BIND=close would pin every rank's thread to the same core
  unset OMP_PROC_BIND OMP_PLACES
  for B in 1 256; do
    for r in 0 1 2 3 4; do
      for P in 1 2 4; do
        mpirun --oversubscribe --bind-to core -n $P ./cpp/mpi_cpu --backend cpu --threads 1 --batch $B --rep $r --out $RAW
        mpirun --oversubscribe --bind-to core -n $P ./cpp/mpi_gpu --backend gpu --threads 1 --batch $B --rep $r --out $RAW
        mpirun --oversubscribe --bind-to core -n $P python3 src/mpi_hier_torch.py --backend cpu --threads 1 --batch $B --rep $r --out $RAW
        mpirun --oversubscribe --bind-to core -n $P python3 src/mpi_hier_torch.py --backend cuda --threads 1 --batch $B --rep $r --out $RAW
      done
    done
  done
fi
echo DONE
