# make -C cpp           -> bench_cpu, bench_gpu, mpi_cpu, mpi_gpu (GPU targets need nvcc + cuDNN, e.g. inside docker)
CXXFLAGS = -O3 -march=native -fopenmp -std=c++17 -Wall
VEC      = -fopt-info-vec-optimized
GPUARCH  = -gencode arch=compute_86,code=sm_86
NVCC     = nvcc -O3 -std=c++17 $(GPUARCH) -Xcompiler -fopenmp

all: bench_cpu bench_gpu mpi_cpu mpi_gpu

cpu_scalar.o: cpu_scalar.cpp cpu_kernels.h
	g++ -O2 -fno-tree-vectorize -std=c++17 -c $< -o $@
cpu_backend.o: cpu_backend.cpp backend.h cpu_kernels.h
	g++ $(CXXFLAGS) $(VEC) -c $< -o $@ 2> vec_report.txt
gpu_backend.o: gpu_backend.cu backend.h
	$(NVCC) -DHAVE_GPU -c $< -o $@

bench_cpu: bench.cpp cpu_backend.o cpu_scalar.o backend.h common_io.h
	g++ $(CXXFLAGS) bench.cpp cpu_backend.o cpu_scalar.o -o $@
bench_gpu: bench.cpp cpu_backend.o cpu_scalar.o gpu_backend.o backend.h common_io.h
	g++ $(CXXFLAGS) -DHAVE_GPU bench.cpp cpu_backend.o cpu_scalar.o gpu_backend.o -o $@ -L/usr/local/cuda/lib64 -lcudart -lcublas -lcudnn
mpi_cpu: mpi_hier.cpp cpu_backend.o cpu_scalar.o backend.h common_io.h
	mpicxx $(CXXFLAGS) mpi_hier.cpp cpu_backend.o cpu_scalar.o -o $@
mpi_gpu: mpi_hier.cpp cpu_backend.o cpu_scalar.o gpu_backend.o backend.h common_io.h
	mpicxx $(CXXFLAGS) -DHAVE_GPU mpi_hier.cpp cpu_backend.o cpu_scalar.o gpu_backend.o -o $@ -L/usr/local/cuda/lib64 -lcudart -lcublas -lcudnn

clean:
	rm -f *.o bench_cpu bench_gpu mpi_cpu mpi_gpu vec_report.txt
