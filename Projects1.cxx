/* 
  ----------------------------------------------------------------------------
  Hello! So, this program solves the 2D Poisson problem with Dirichlet boundary conditions
  using a 5-point finite-difference stencil on an N x N interior grid:

      -Δu = f(x, y),  for 0 < x, y < 1
      u = g(x, y),    on the boundary

  * The system is assembled into a sparse matrix in CRS format.
  * The RHS is adjusted for Dirichlet boundary conditions.
  * The solution is computed via a parallel Conjugate Gradient (CG) method with MPI.
  * Finally, the code compares the numerical solution with the exact solution and
    prints the infinity norm of the error, along with total execution time.

  Usage:
      mpirun -np <num_processes> ./project1 <N>
  where:
      N    = number of interior points in each dimension.
  ----------------------------------------------------------------------------
*/

#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>

// --------------------------------------------------------------------------
// Data structure for CRS (Compressed Row Storage) format
// --------------------------------------------------------------------------
struct SparseMatrixCRS {
    std::vector<double> val;      // Non-zero values
    std::vector<size_t> col_idx;  // Column indices
    std::vector<size_t> row_ptr;  // Row pointers (row_index)
};

// --------------------------------------------------------------------------
// Exact solution u(x,y) = sin(pi x)*cos(pi y)
// --------------------------------------------------------------------------
double exact_solution(double x, double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// --------------------------------------------------------------------------
// Right-hand side function: f(x, y) = 2 pi^2 sin(pi x) cos(pi y)
// --------------------------------------------------------------------------
double fRHS(double x, double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// --------------------------------------------------------------------------
// Dirichlet boundary condition, same as exact solution
// --------------------------------------------------------------------------
double boundaryCondition(double x, double y) {
    return exact_solution(x, y);
}

// --------------------------------------------------------------------------
// Discrete infinity norm of error
// --------------------------------------------------------------------------
double computeInfinityNorm(const std::vector<double>& exact,
                           const std::vector<double>& approx,
                           size_t N)
{
    double norm = 0.0;
    for (size_t i = 0; i < N * N; ++i) {
        norm = std::max(norm, std::abs(exact[i] - approx[i]));
    }
    return norm;
}

// --------------------------------------------------------------------------
// Build the exact solution on an N x N interior grid
// --------------------------------------------------------------------------
std::vector<double> assembleExactOnGrid(size_t N) {
    std::vector<double> sol(N * N);
    double h = 1.0 / (N + 1);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;
            sol[i * N + j] = exact_solution(x, y);
        }
    }
    return sol;
}

// --------------------------------------------------------------------------
// Assemble 5-point Laplacian in CRS format
// --------------------------------------------------------------------------
SparseMatrixCRS assembleLaplacian5Point(size_t N) {
    std::vector<double> vals;
    std::vector<size_t> cols;
    std::vector<size_t> rows(N * N + 1);

    // Reserve approx space
    vals.reserve(5 * N * N);
    cols.reserve(5 * N * N);

    size_t nnz_count = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            size_t row_idx = i * N + j;
            rows[row_idx] = nnz_count;

            // Up neighbor
            if (i > 0) {
                vals.push_back(-1.0);
                cols.push_back((i - 1) * N + j);
                nnz_count++;
            }
            // Left neighbor
            if (j > 0) {
                vals.push_back(-1.0);
                cols.push_back(i * N + (j - 1));
                nnz_count++;
            }

            // Diagonal
            vals.push_back(4.0);
            cols.push_back(i * N + j);
            nnz_count++;

            // Right neighbor
            if (j < N - 1) {
                vals.push_back(-1.0);
                cols.push_back(i * N + (j + 1));
                nnz_count++;
            }
            // Down neighbor
            if (i < N - 1) {
                vals.push_back(-1.0);
                cols.push_back((i + 1) * N + j);
                nnz_count++;
            }
        }
    }
    rows[N * N] = nnz_count;

    SparseMatrixCRS A;
    A.val = std::move(vals);
    A.col_idx = std::move(cols);
    A.row_ptr = std::move(rows);
    return A;
}

// --------------------------------------------------------------------------
// Build right-hand side vector
// --------------------------------------------------------------------------
std::vector<double> assembleRHS(size_t N) {
    std::vector<double> rhs(N * N);
    double h = 1.0 / (N + 1);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;
            rhs[i * N + j] = fRHS(x, y) * h * h;
        }
    }
    return rhs;
}

// --------------------------------------------------------------------------
// Apply Dirichlet boundary conditions
// --------------------------------------------------------------------------
void applyDirichletBCs(std::vector<double>& rhs, size_t N) {
    double h = 1.0 / (N + 1);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;

            // bottom boundary
            if (i == 0) {
                rhs[i * N + j] += boundaryCondition(x, 0.0);
            }
            // top boundary
            if (i == N - 1) {
                rhs[i * N + j] += boundaryCondition(x, 1.0);
            }
            // left boundary
            if (j == 0) {
                rhs[i * N + j] += boundaryCondition(0.0, y);
            }
            // right boundary
            if (j == N - 1) {
                rhs[i * N + j] += boundaryCondition(1.0, y);
            }
        }
    }
}

// --------------------------------------------------------------------------
// Parallel SpMV using CRS (collective gather of p_local -> p_global)
// --------------------------------------------------------------------------
std::vector<double> spmvCRS_MPI(const SparseMatrixCRS& A,
                                const std::vector<double>& p_local,
                                const std::vector<int>& recvcounts,
                                const std::vector<int>& displs,
                                size_t local_start,
                                size_t local_end,
                                MPI_Comm comm)
{
    size_t N_total = A.row_ptr.size() - 1;
    // Gather the full vector across processes
    std::vector<double> p_global(N_total, 0.0);

    MPI_Allgatherv(p_local.data(), (int)(local_end - local_start), MPI_DOUBLE,
                   p_global.data(),
                   recvcounts.data(),
                   displs.data(),
                   MPI_DOUBLE,
                   comm);

    // Perform local multiplication
    std::vector<double> result(local_end - local_start, 0.0);

    for (size_t i = local_start; i < local_end; ++i) {
        double sum = 0.0;
        size_t row_beg = A.row_ptr[i];
        size_t row_end_ = A.row_ptr[i + 1];
        for (size_t jj = row_beg; jj < row_end_; ++jj) {
            sum += A.val[jj] * p_global[A.col_idx[jj]];
        }
        result[i - local_start] = sum;
    }
    return result;
}

// --------------------------------------------------------------------------
// Parallel dot product
// --------------------------------------------------------------------------
double dotProductMPI(const std::vector<double>& u_local,
                     const std::vector<double>& v_local,
                     MPI_Comm comm)
{
    double local_sum = 0.0;
    for (size_t i = 0; i < u_local.size(); ++i) {
        local_sum += u_local[i] * v_local[i];
    }
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global_sum;
}

// --------------------------------------------------------------------------
// Parallel Conjugate Gradient Solver
// b_local is the local portion of the global RHS b
// --------------------------------------------------------------------------
std::vector<double> conjugateGradientMPI(const SparseMatrixCRS& A,
                                         const std::vector<double>& b_local,
                                         double tol,
                                         MPI_Comm comm,
                                         const std::vector<int>& recvcounts,
                                         const std::vector<int>& displs,
                                         size_t local_start,
                                         size_t local_end)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    size_t N_total = A.row_ptr.size() - 1; // global size
    size_t local_N = local_end - local_start;

    // Initialize (x^0 = 0)
    std::vector<double> x_local(local_N, 0.0);
    // r^0 = b - A x^0 = b
    std::vector<double> r_local = b_local; // since x^0=0
    // p^0 = r^0
    std::vector<double> p_local = r_local;

    double rho = dotProductMPI(r_local, r_local, comm); // norm^2 of residual
    double init_rho = rho;

    size_t maxIter = 20000;
    size_t k = 0;
    while (rho > tol*tol && k < maxIter) {
        // Ap
        std::vector<double> Ap_local =
            spmvCRS_MPI(A, p_local, recvcounts, displs, local_start, local_end, comm);

        double pAp = dotProductMPI(p_local, Ap_local, comm);
        double alpha = rho / pAp;

        // update x and r
        for (size_t i = 0; i < local_N; ++i) {
            x_local[i] += alpha * p_local[i];
            r_local[i] -= alpha * Ap_local[i];
        }

        double rho_new = dotProductMPI(r_local, r_local, comm);
        double beta = rho_new / rho;

        // update p
        for (size_t i = 0; i < local_N; ++i) {
            p_local[i] = r_local[i] + beta * p_local[i];
        }

        rho = rho_new;
        k++;
    }

    // Gather final x
    std::vector<double> x_global(N_total, 0.0);
    MPI_Allgatherv(x_local.data(), (int)local_N, MPI_DOUBLE,
                   x_global.data(),
                   recvcounts.data(),
                   displs.data(),
                   MPI_DOUBLE,
                   comm);

    if (rank == 0) {
        double final_res = std::sqrt(rho);
        if (final_res <= tol) {
            std::cout << "CG converged in " << k << " iterations, "
                      << "residual norm = " << final_res << "\n";
        } else {
            std::cout << "WARNING: CG stopped at iteration " << k
                      << " with residual norm = " << final_res << "\n";
        }
    }

    return x_global;
}

// --------------------------------------------------------------------------
// Main
// --------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    // Start timing overall
    double start_time = MPI_Wtime();

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Problem parameters
    const double tol = 1e-6;
    const int N = (argc > 1) ? std::atoi(argv[1]) : 10;

    if (rank == 0) {
        std::cout << "========================================\n";
        std::cout << "2D Poisson Problem\n";
        std::cout << "Selected Grid size (N) = " << N << "\n";
        std::cout << "Selected Number of processes(4/8/16) = " << size << "\n";
        std::cout << "========================================\n\n";
    }

    // Assemble matrix A (same on all ranks; distributing is possible but more complex)
    SparseMatrixCRS A = assembleLaplacian5Point(N);

    // Build and modify RHS with BC
    std::vector<double> b = assembleRHS(N);
    applyDirichletBCs(b, N);

    // Next: distribute b among ranks using Scatterv
    int N_total = (int)b.size(); // N*N
    int base_count = N_total / size;
    int remainder  = N_total % size;

    // Scatterv arrays
    std::vector<int> sendcounts(size, 0), displs(size, 0);

    if (rank == 0) {
        int offset = 0;
        for (int i = 0; i < size; i++) {
            sendcounts[i] = base_count + (i < remainder ? 1 : 0);
            displs[i]     = offset;
            offset       += sendcounts[i];
        }
    }

    // local_size, local_start, local_end
    int local_size = base_count + (rank < remainder ? 1 : 0);

    int local_start = 0;
    // replicate the offset logic for "rank"
    for (int r = 0; r < rank; r++) {
        local_start += base_count + (r < remainder ? 1 : 0);
    }
    int local_end = local_start + local_size;

    // Prepare local portion of b
    std::vector<double> b_local(local_size, 0.0);

    // Scatter
    MPI_Scatterv(b.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 b_local.data(), local_size, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    // Broadcast the arrays so all ranks know them
    MPI_Bcast(sendcounts.data(), size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(displs.data(),    size, MPI_INT, 0, MPI_COMM_WORLD);

    // Solve via parallel CG
    std::vector<double> x = conjugateGradientMPI(A, b_local, tol, MPI_COMM_WORLD,
                                                 sendcounts, displs,
                                                 (size_t)local_start,
                                                 (size_t)local_end);

    // On rank 0, compute error wrt exact solution
    if (rank == 0) {
        std::vector<double> exact = assembleExactOnGrid(N);
        double err = computeInfinityNorm(exact, x, N);
        std::cout << "error norm = " << err << "\n";
    }

    // Stop timing
    double end_time = MPI_Wtime();
    double total_time = end_time - start_time;

    // Report total time
    if (rank == 0) {
        std::cout << "\nTotal time taken: " << total_time << " seconds!.\n";
    }

    MPI_Finalize();
    return 0;
}

