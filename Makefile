CXX      = g++
CXXFLAGS = -O3 -std=c++17 -Wall
MPICXX   = mpicxx
NVCC     = nvcc
NVCCFLAGS = -O3 -arch=sm_70

# `make all` only builds the two backends that need nothing beyond a
# standard C++ compiler. MPI needs an MPI implementation (OpenMPI/MPICH);
# CUDA needs the nvcc toolchain and an NVIDIA GPU — build those explicitly
# with `make mpi` / `make cuda` on a machine that has them.
all: serial openmp

serial: serial.cpp common.h
	$(CXX) $(CXXFLAGS) -o serial serial.cpp

openmp: openmp.cpp common.h
	$(CXX) $(CXXFLAGS) -fopenmp -o openmp openmp.cpp

mpi: mpi.cpp common.h
	$(MPICXX) $(CXXFLAGS) -o mpi mpi.cpp

cuda: cuda.cu common.h
	$(NVCC) $(NVCCFLAGS) -o cuda cuda.cu

clean:
	rm -f serial openmp mpi cuda *.o results.csv *.png

.PHONY: all clean
