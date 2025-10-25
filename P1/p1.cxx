#include <mpi.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>

//------------------------------------------------------
// Data structures
//------------------------------------------------------
struct crs_matrix {
    std::vector<int>    row_ptr;
    std::vector<int>    col_idx;
    std::vector<double> val;
};

//------------------------------------------------------
// Helper routines
//------------------------------------------------------

// Flatten 2D index (i, j) -> 1D index (for an n x n grid)
inline int idx(int i, int j, int n) {
    return i + j * n;
}

// Right-hand side function (for the PDE)
double rhs_function(const double x, const double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Dirichlet boundary condition function
double dirichlet_bc(const double x, const double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Analytical solution for error comparison
double analytical_solution(const double x, const double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

//------------------------------------------------------
// Assembly routines (executed on the root process)
//------------------------------------------------------

// Assemble the 5-point Laplacian in CRS format on an (N-1)x(N-1) grid.
crs_matrix assemble_FD_stiffness_matrix(std::size_t N)
{
    std::size_t n = N - 1;
    std::size_t size = n * n;
    crs_matrix A;
    A.row_ptr.resize(size + 1);
    // Reserve space assuming up to 5 nonzeros per row.
    A.col_idx.reserve(5 * size);
    A.val.reserve(5 * size);
    double h = 1.0 / static_cast<double>(N);
    std::size_t count = 0;

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            int row = static_cast<int>(j * n + i);
            A.row_ptr[row] = static_cast<int>(count);

            // 1) LOWER neighbor => (i, j+1)
            if (j < n - 1) {
                A.val.push_back(-1.0 / (h * h));
                A.col_idx.push_back(static_cast<int>((j + 1) * n + i));
                count++;
            }
            // 2) LEFT neighbor => (i-1, j)
            if (i > 0) {
                A.val.push_back(-1.0 / (h * h));
                A.col_idx.push_back(static_cast<int>(j * n + (i - 1)));
                count++;
            }
            // 3) DIAGONAL => (i, j)
            A.val.push_back(4.0 / (h * h));
            A.col_idx.push_back(row);
            count++;
            // 4) RIGHT neighbor => (i+1, j)
            if (i < n - 1) {
                A.val.push_back(-1.0 / (h * h));
                A.col_idx.push_back(static_cast<int>(j * n + (i + 1)));
                count++;
            }
            // 5) TOP neighbor => (i, j-1)
            if (j > 0) {
                A.val.push_back(-1.0 / (h * h));
                A.col_idx.push_back(static_cast<int>((j - 1) * n + i));
                count++;
            }
        }
    }
    A.row_ptr[size] = static_cast<int>(count);
    return A;
}

// Assemble the right-hand side vector.
std::vector<double> assemble_rhs(const size_t N) {
    int n = N - 1;
    std::vector<double> rhs(n * n, 0.0);
    double h = 1.0 / N;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            int id = idx(i, j, n);
            double x = (i + 1) * h;
            double y = (j + 1) * h;
            rhs[id] = rhs_function(x, y);
        }
    }
    return rhs;
}

// Impose Dirichlet boundary conditions on the rhs vector.
void impose_dirichlet_bc(const size_t N, std::vector<double> &rhs) {
    int n = N - 1;
    double h = 1.0 / N;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            int id = idx(i, j, n);
            double x = (i + 1) * h;
            double y = (j + 1) * h;
            double coeff = 1.0 / (h * h);
            // Left boundary
            if (i == 0)
                rhs[id] += coeff * dirichlet_bc(0.0, y);
            // Right boundary
            if (i == n - 1)
                rhs[id] += coeff * dirichlet_bc(1.0, y);
            // Bottom boundary
            if (j == 0)
                rhs[id] += coeff * dirichlet_bc(x, 0.0);
            // Top boundary
            if (j == n - 1)
                rhs[id] += coeff * dirichlet_bc(x, 1.0);
        }
    }
}

//------------------------------------------------------
// Main function
//------------------------------------------------------
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // Global grid parameter (can be tuned)
    size_t N = std::atoi(argv[1]); 
    int M = (N - 1) * (N - 1);  // total number of unknowns

    crs_matrix globalA;
    std::vector<double> global_rhs;
    if (rank == 0) {
        // Assemble global matrix and rhs on the root process.
        globalA = assemble_FD_stiffness_matrix(N);
        global_rhs = assemble_rhs(N);
        impose_dirichlet_bc(N, global_rhs);
    }

    //===========================================================
    // Distribute the data: rows are distributed among processes.
    //===========================================================
    // Compute number of rows per process.
    std::vector<int> rows_per_proc(nprocs, 0);
    int base = M / nprocs;
    int rem = M % nprocs;
    for (int i = 0; i < nprocs; ++i) {
        rows_per_proc[i] = base + (i < rem ? 1 : 0);
    }
    // Compute row displacements.
    std::vector<int> row_disp(nprocs, 0);
    row_disp[0] = 0;
    for (int i = 1; i < nprocs; ++i) {
        row_disp[i] = row_disp[i - 1] + rows_per_proc[i - 1];
    }

    // --- Scatter the CRS row pointer array ---
    // Each process receives (local_rows + 1) integers.
    int local_rowptr_count = rows_per_proc[rank] + 1;
    std::vector<int> local_row_ptr(local_rowptr_count, 0);
    std::vector<int> rowptr_counts(nprocs, 0);
    std::vector<int> rowptr_displs(nprocs, 0);
    if (rank == 0) {
        for (int i = 0; i < nprocs; ++i) {
            rowptr_counts[i] = rows_per_proc[i] + 1;
            rowptr_displs[i] = row_disp[i];
        }
    }
    MPI_Scatterv(rank == 0 ? globalA.row_ptr.data() : nullptr,
                 rowptr_counts.data(), rowptr_displs.data(), MPI_INT,
                 local_row_ptr.data(), local_rowptr_count, MPI_INT,
                 0, MPI_COMM_WORLD);

    // Adjust local row pointer so that it starts at 0.
    int base_nnz = local_row_ptr[0];
    for (int i = 0; i < local_rowptr_count; ++i) {
        local_row_ptr[i] -= base_nnz;
    }

    // --- Scatter the col_idx and val arrays ---
    // First, compute the number of nonzeros (nnz) per process on the root.
    std::vector<int> nnz_per_proc(nprocs, 0);
    if (rank == 0) {
        for (int i = 0; i < nprocs; ++i) {
            nnz_per_proc[i] = globalA.row_ptr[row_disp[i] + rows_per_proc[i]] - 
                              globalA.row_ptr[row_disp[i]];
        }
    }
    // Broadcast nnz_per_proc.
    MPI_Bcast(nnz_per_proc.data(), nprocs, MPI_INT, 0, MPI_COMM_WORLD);
    int local_nnz = nnz_per_proc[rank];

    std::vector<int> colidx_counts(nprocs, 0), colidx_displs(nprocs, 0);
    std::vector<int> val_counts(nprocs, 0), val_displs(nprocs, 0);
    if (rank == 0) {
        colidx_displs[0] = 0;
        val_displs[0] = 0;
        for (int i = 0; i < nprocs; ++i) {
            colidx_counts[i] = nnz_per_proc[i];
            val_counts[i] = nnz_per_proc[i];
            if (i > 0) {
                colidx_displs[i] = colidx_displs[i - 1] + nnz_per_proc[i - 1];
                val_displs[i] = val_displs[i - 1] + nnz_per_proc[i - 1];
            }
        }
    }
    std::vector<int> local_col_idx(local_nnz, 0);
    std::vector<double> local_val(local_nnz, 0.0);
    MPI_Scatterv(rank == 0 ? globalA.col_idx.data() : nullptr,
                 colidx_counts.data(), colidx_displs.data(), MPI_INT,
                 local_col_idx.data(), local_nnz, MPI_INT,
                 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? globalA.val.data() : nullptr,
                 val_counts.data(), val_displs.data(), MPI_DOUBLE,
                 local_val.data(), local_nnz, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    // --- Scatter the rhs vector ---
    std::vector<double> local_rhs(rows_per_proc[rank], 0.0);
    std::vector<int> rhs_counts(nprocs, 0), rhs_displs(nprocs, 0);
    if (rank == 0) {
        for (int i = 0; i < nprocs; ++i) {
            rhs_counts[i] = rows_per_proc[i];
            rhs_displs[i] = row_disp[i];
        }
    }
    MPI_Scatterv(rank == 0 ? global_rhs.data() : nullptr,
                 rhs_counts.data(), rhs_displs.data(), MPI_DOUBLE,
                 local_rhs.data(), rows_per_proc[rank], MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    // Now each process has its local CRS matrix and local rhs.
    crs_matrix localA;
    localA.row_ptr = local_row_ptr;
    localA.col_idx = local_col_idx;
    localA.val     = local_val;

    //===========================================================
    // Parallel Conjugate Gradient Solver
    //===========================================================
    int local_size = rows_per_proc[rank];
    std::vector<double> local_x(local_size, 0.0);  // initial guess x = 0
    std::vector<double> local_r = local_rhs;         // initial residual r = rhs
    std::vector<double> local_p = local_r;           // initial search direction p = r
    std::vector<double> local_Ap(local_size, 0.0);

    // Compute initial residual norm.
    double local_rr = 0.0;
    for (int i = 0; i < local_size; ++i) {
        local_rr += local_r[i] * local_r[i];
    }
    double global_rr;
    MPI_Allreduce(&local_rr, &global_rr, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double initial_residuum = std::sqrt(global_rr);
    double reduction_factor = 1e-12;
    int max_iterations = N;  // you may adjust this

    // For gathering the global vector p.
    std::vector<double> global_p(M, 0.0);

    // Start timing.
    double t_start = MPI_Wtime();
    int iter = 0;
    double global_pAp = 0.0;

    while (iter < max_iterations) {
        // Gather the full vector p from all processes.
        MPI_Allgatherv(local_p.data(), local_size, MPI_DOUBLE,
                       global_p.data(), rows_per_proc.data(), row_disp.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);

        // Compute local Ap = A_local * global_p.
        std::fill(local_Ap.begin(), local_Ap.end(), 0.0);
        for (int i = 0; i < local_size; ++i) {
            for (int k = localA.row_ptr[i]; k < localA.row_ptr[i + 1]; ++k) {
                int col = localA.col_idx[k]; // Note: global column index
                local_Ap[i] += localA.val[k] * global_p[col];
            }
        }

        // Compute local dot product p^T * Ap.
        double local_dot = 0.0;
        for (int i = 0; i < local_size; ++i) {
            local_dot += local_p[i] * local_Ap[i];
        }
        MPI_Allreduce(&local_dot, &global_pAp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (std::fabs(global_pAp) < 1e-30)
            break;  // Avoid division by zero

        // Compute dot product r^T * r.
        double local_rr_old = 0.0;
        for (int i = 0; i < local_size; ++i) {
            local_rr_old += local_r[i] * local_r[i];
        }
        double global_rr_old;
        MPI_Allreduce(&local_rr_old, &global_rr_old, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double alpha = global_rr_old / global_pAp;

        // Update local solution and residual: x = x + alpha * p, r = r - alpha * Ap.
        for (int i = 0; i < local_size; ++i) {
            local_x[i] += alpha * local_p[i];
            local_r[i] -= alpha * local_Ap[i];
        }

        // Compute new residual norm.
        double local_rr_new = 0.0;
        for (int i = 0; i < local_size; ++i) {
            local_rr_new += local_r[i] * local_r[i];
        }
        double global_rr_new;
        MPI_Allreduce(&local_rr_new, &global_rr_new, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double residuum = std::sqrt(global_rr_new);
        iter++;
        if (residuum < reduction_factor * initial_residuum)
            break;
        double beta = global_rr_new / global_rr_old;

        // Update search direction: p = r + beta * p.
        for (int i = 0; i < local_size; ++i) {
            local_p[i] = local_r[i] + beta * local_p[i];
        }
    }
    double t_end = MPI_Wtime();
    double elapsed = t_end - t_start;

    //===========================================================
    // Gather final solution and compute error (on root)
    //===========================================================
    std::vector<double> global_x(M, 0.0);
    MPI_Gatherv(local_x.data(), local_size, MPI_DOUBLE,
                global_x.data(), rows_per_proc.data(), row_disp.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double error = 0.0;
        double h = 1.0 / N;
        int n = N - 1;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                int id = idx(i, j, n);
                double x_coord = (i + 1) * h;
                double y_coord = (j + 1) * h;
                double diff = global_x[id] - analytical_solution(x_coord, y_coord);
                error += diff * diff;
            }
        }
        error = std::sqrt(error * h * h);
        std::cout << "Iterations:  " << iter << "\n"
                  << "L2 Error:    " << error << "\n"
                  << "Time Elapsed: " << elapsed << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}
