#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstdlib>  // For std::stoul
#include <omp.h>    // OpenMP header

// Structures for matrix and solution
struct crs_matrix {
    std::vector<int>    row_ptr;
    std::vector<int>    col_idx;
    std::vector<double> val;
};

struct solution {
    std::vector<double> solution;
    size_t iterations;
    double final_residuum;
    double initial_residuum;
};

// Flatten 2D index (i, j) -> 1D index: i + j*n
inline int idx(int i, int j, int n) {
    return i + j * n;
}

// Problem definitions (Poisson-like PDE)
double rhs_function(const double x, const double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

double dirichlet_bc(const double x, const double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

double analytical_solution(const double x, const double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

//----------------------------------------------------------------------------
// Assemble the 5-point Laplacian (on an (N-1)x(N-1) interior grid)
// in CRS format, with the specific neighbor order:
//     1) lower (j+1)
//     2) left  (i-1)
//     3) diagonal (i, j) itself
//     4) right (i+1)
//     5) top   (j-1)
//----------------------------------------------------------------------------
crs_matrix assemble_FD_stiffness_matrix(std::size_t N)
{
    // We'll use an (N-1) x (N-1) grid of unknowns
    std::size_t n = N - 1;
    std::size_t size = n * n;

    crs_matrix A;
    // row_ptr has 'size + 1' entries
    A.row_ptr.resize(size + 1);
    // Reserve space for up to 5 non-zeros per row
    A.col_idx.reserve(5 * size);
    A.val.reserve(5 * size);

    double h = 1.0 / static_cast<double>(N);
    std::size_t count = 0;

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            // Flatten (i, j) into row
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

    // The final entry in row_ptr
    A.row_ptr[size] = static_cast<int>(count);

    return A;
}

// Assemble right-hand side for the PDE on the (N-1)x(N-1) interior
std::vector<double> assemble_rhs(const size_t N) {
    size_t n = N - 1;
    std::vector<double> rhs(n * n);
    double h = 1.0 / N;

    for (int j = 0; j < static_cast<int>(n); ++j) {
        for (int i = 0; i < static_cast<int>(n); ++i) {
            int id = idx(i, j, n);
            double x = (i + 1) * h;
            double y = (j + 1) * h;
            rhs[id] = rhs_function(x, y);
        }
    }
    return rhs;
}

// Impose Dirichlet boundary condition contributions on the RHS
void impose_dirichlet_bc(const size_t N, std::vector<double> &rhs) {
    size_t n = N - 1;
    double h = 1.0 / N;

    for (int j = 0; j < static_cast<int>(n); ++j) {
        for (int i = 0; i < static_cast<int>(n); ++i) {
            int id = idx(i, j, n);
            double x = (i + 1) * h;
            double y = (j + 1) * h;
            double coeff = 1.0 / (h * h);

            // If on left boundary
            if (i == 0) {
                rhs[id] += coeff * dirichlet_bc(0.0, y);
            }
            // Right boundary
            if (i == static_cast<int>(n) - 1) {
                rhs[id] += coeff * dirichlet_bc(1.0, y);
            }
            // Bottom boundary
            if (j == 0) {
                rhs[id] += coeff * dirichlet_bc(x, 0.0);
            }
            // Top boundary
            if (j == static_cast<int>(n) - 1) {
                rhs[id] += coeff * dirichlet_bc(x, 1.0);
            }
        }
    }
}

// Sparse matrix-vector multiply (parallelized)
void sparse_matrix_vector_mult(const crs_matrix &matrix,
                               const std::vector<double> &x,
                               std::vector<double> &result)
{
    size_t rows = matrix.row_ptr.size() - 1;
    result.assign(rows, 0.0);

    #pragma omp parallel for
    for (size_t i = 0; i < rows; ++i) {
        for (int k = matrix.row_ptr[i]; k < matrix.row_ptr[i + 1]; ++k) {
            result[i] += matrix.val[k] * x[matrix.col_idx[k]];
        }
    }
}

// Basic linear-algebra helper: dot product (parallelized)
double dot_product(const std::vector<double> &vec_1,
                   const std::vector<double> &vec_2)
{
    double sum = 0.0;
    #pragma omp parallel for reduction(+:sum)
    for (size_t i = 0; i < vec_1.size(); ++i) {
        sum += vec_1[i] * vec_2[i];
    }
    return sum;
}

double euclidean_norm(const std::vector<double> &x) {
    return std::sqrt(dot_product(x, x));
}

// Add in place: vec_1 = alpha_1 * vec_1 + alpha_2 * vec_2 (parallelized)
void scaled_vector_addition_inplace(std::vector<double> &vec_1,
                                    const std::vector<double> &vec_2,
                                    const double alpha_1,
                                    const double alpha_2)
{
    #pragma omp parallel for
    for (size_t i = 0; i < vec_1.size(); ++i) {
        vec_1[i] = alpha_1 * vec_1[i] + alpha_2 * vec_2[i];
    }
}

// Conjugate Gradient solver (with OpenMP directives)
solution CG(const crs_matrix &A, const std::vector<double> &b,
            const double reduction_factor, const size_t max_iterations)
{
    size_t n = b.size();
    std::vector<double> x(n, 0.0), r(n), p(n), Ap(n);

    // Initial residual: r = b - A*x (x initially zero)
    sparse_matrix_vector_mult(A, x, r);
    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        r[i] = b[i] - r[i];
    }
    p = r;

    double rr_old = dot_product(r, r);
    double initial_residuum = std::sqrt(rr_old);

    size_t iter;
    for (iter = 0; iter < max_iterations; ++iter) {
        sparse_matrix_vector_mult(A, p, Ap);
        double denom = dot_product(p, Ap);
        if (std::fabs(denom) < 1.0e-30) {
            break;
        }
        double alpha = rr_old / denom;

        // Update x and r in parallel
        #pragma omp parallel for
        for (size_t j = 0; j < n; ++j) {
            x[j] += alpha * p[j];
            r[j] -= alpha * Ap[j];
        }

        double rr_new = dot_product(r, r);
        if (std::sqrt(rr_new) < reduction_factor * initial_residuum) {
            iter++;
            rr_old = rr_new;
            break;
        }
        double beta = rr_new / rr_old;

        // Update p in parallel
        #pragma omp parallel for
        for (size_t j = 0; j < n; ++j) {
            p[j] = r[j] + beta * p[j];
        }
        rr_old = rr_new;
    }

    return {x, iter, std::sqrt(rr_old), initial_residuum};
}

// Discrete L2 error vs. the known analytical solution
double discete_l2_norm(const size_t N, const std::vector<double> &approx_sol) {
    size_t n = N - 1;
    double h = 1.0 / N;
    double error = 0.0;

    for (int j = 0; j < static_cast<int>(n); ++j) {
        for (int i = 0; i < static_cast<int>(n); ++i) {
            int id = idx(i, j, n);
            double x = (i + 1) * h;
            double y = (j + 1) * h;
            double diff = approx_sol[id] - analytical_solution(x, y);
            error += diff * diff;
        }
    }
    return std::sqrt(error * h * h);
}

// Main function (accepts grid size N as a command-line argument)
int main(int argc, char* argv[]) {
    // Default grid size
    size_t N = 1000;
    if (argc > 1) {
        N = std::stoul(argv[1]);
    }

    // Assemble matrix and right-hand side
    crs_matrix A = assemble_FD_stiffness_matrix(N);
    std::vector<double> rhs = assemble_rhs(N);
    impose_dirichlet_bc(N, rhs);

    // Solve using Conjugate Gradient with OpenMP-parallelized loops
    auto start = std::chrono::high_resolution_clock::now();
    solution sol = CG(A, rhs, 1e-12, N);
    auto end = std::chrono::high_resolution_clock::now();

    double l2_error = discete_l2_norm(N, sol.solution);
    double elapsed  = std::chrono::duration<double>(end - start).count();

    // Print results
    std::cout << "Iterations:  " << sol.iterations       << "\n"
              << "L2 Error:    " << l2_error            << "\n"
              << "Time Elapsed: " << elapsed << " seconds\n";

    return 0;
}
