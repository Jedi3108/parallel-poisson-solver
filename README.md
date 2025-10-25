# Parallel Poisson Solver — MPI and OpenMP Implementation

### Overview
This project implements a **parallel solver for the 2D Poisson equation**, developed as part of the *Practical Course on Parallel Numerical Methods* at the University of Bayreuth.  
The solver evolves from a sequential baseline to an optimized, multi-core and distributed version using **MPI** and **OpenMP**.

The objective is to explore **domain decomposition, communication patterns, and scalability** for elliptic partial differential equations.


## Project Stages

### **Stage 0 — Sequential Code**
- Baseline CPU implementation of the 2D Poisson equation using finite differences  
- CRS (Compressed Row Storage) matrix format  
- Conjugate Gradient (CG) solver for sparse systems  

### **Stage 1 — Matrix Decomposition**
- Introduction of distributed matrix handling  
- Partitioning CRS data across MPI ranks  
- Ghost cell and boundary data exchange setup  

### **Stage 2 — 1D Domain Decomposition**
- MPI parallelization in one spatial dimension  
- Explicit send/receive routines using point-to-point communication  
- Validation of correctness and consistency with the sequential baseline  

### **Stage 3 — 2D Domain Decomposition**
- Full 2D block-wise partitioning of the computational grid  
- Implementation of structured neighborhood communication  
- Performance comparison with 1D decomposition  

### **Stage 4 — Testing and Optimization**
- Profiling and communication performance analysis  
- Use of non-blocking and collective MPI operations  
- Scaling tests for different grid sizes and process counts  

### **OpenMP Extension**
- Hybrid MPI + OpenMP model for shared-memory nodes  
- Thread-level parallelism inside each subdomain solver  
- Comparative benchmarks for pure MPI vs hybrid execution  



## Build and Run

### **Requirements**
- C++ compiler (GCC ≥ 9 or Clang)  
- MPI implementation (e.g., OpenMPI or MPICH)  
- OpenMP support enabled  

### **Build Example**
```bash
mpicxx -O3 -fopenmp poisson_solver.cpp -o poisson_solver
```

### Authors

Akshat Shukla
University of Bayreuth — Scientific Computing
Course: Practical Course on Parallel Numerical Methods (WS 2024/25)

### License
MIT License © 2025 Akshat Shukla
