/*Implemented openMP at norms, rhs assembly, analytical solution, sparse matrix-vec mult, CG for loops. It cannot be implemented to crs matrix assembly due to race conditions or invalid memory access requested by the threads. Maybe it can be, it would get a bit complex (useing pthreads and manually adapting the thread-safe implementation). But this should do.
g++ main.cxx -fopenmp -Wall -O3 -o test
*/

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <omp.h>
#include <chrono>


// Data structures
struct crs_matrix {
    std::vector<double> non_zero_vals;
    std::vector<size_t> col_index;
    std::vector<size_t> row_index;
};

// Analytical solution
double analytical_solution(double x, double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Right-hand side function: f(x, y) = 2π² sin(πx) cos(πy)
double rhs_function(double x, double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Dirichlet boundary condition: g(x, y) = u(x, y)
double bc_function(double x, double y) {
    return analytical_solution(x, y);
}

//L2 norm which also has the integral
double l2_norm_2D(const std::vector<double>& v1, const std::vector<double>& v2, int N) {
    if (v1.size() != v2.size()) {
        throw std::invalid_argument("Vectors must be of the same size");
    }

    double h = 1.0 / N; // Grid spacing
    double norm = 0.0;

    #pragma omp parallel for reduction(+:norm)
    for (size_t i = 0; i < v1.size(); ++i) {
        double diff = v1[i] - v2[i];
        norm += diff * diff;
    }

    return std::sqrt(norm * h * h); // Multiply by h^2 for 2D integral approximation
}

// Calculate the L2 norm (Euclidean distance) between two vectors
double l2_norm(const std::vector<double>& v1, const std::vector<double>& v2) {
    if (v1.size() != v2.size()) {
        throw std::invalid_argument("Vectors must be of the same size");
    }

    double norm = 0.0;
    #pragma omp parallel for reduction(+:norm)
    for (size_t i = 0; i < v1.size(); ++i) {
        norm += (v1[i] - v2[i]) * (v1[i] - v2[i]);
    }
    return std::sqrt(norm);
}

// Euclidean norm
double euclidean_norm(const std::vector<double>& x) {
    double norm = 0.0;
    #pragma omp parallel for reduction(+:norm)
    for (auto&& i : x)
        norm += i * i;
    return std::sqrt(norm);
}

// Infinity discrete norm between analytical and approximate solutions
double inf_discrete_norm(const std::vector<double>& analytical, const std::vector<double>& approx, size_t N) {
    double norm = 0.0;
    #pragma omp parallel for reduction(max:norm)
    for (size_t i = 0; i < N * N; ++i)
        norm = std::max(norm, std::abs(analytical[i] - approx[i]));
    return norm;
}

// Assemble analytical solution on grid points
std::vector<double> analytical_sol_grid_points(size_t N) {
    std::vector<double> solution(N * N);
    double h = 1.0 / (N + 1);
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;
            solution[i * N + j] = analytical_solution(x, y);
        }
    }
    return solution;
}

// Assemble stiffness matrix in CRS format (5-point stencil)
crs_matrix assemble_stiffness_matrix(size_t N) {
    std::vector<double> vals;
    std::vector<size_t> col_ind;
    std::vector<size_t> row_ind(N * N + 1);

    vals.reserve(5 * N * N);
    col_ind.reserve(5 * N * N);

    size_t counter = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            row_ind[i * N + j] = counter;

            if (i > 0) {
                vals.push_back(-1.0);
                col_ind.push_back((i - 1) * N + j);
                ++counter;
            }

            if (j > 0) {
                vals.push_back(-1.0);
                col_ind.push_back(i * N + (j - 1));
                ++counter;
            }

            vals.push_back(4.0);
            col_ind.push_back(i * N + j);
            ++counter;

            if (j < N - 1) {
                vals.push_back(-1.0);
                col_ind.push_back(i * N + (j + 1));
                ++counter;
            }

            if (i < N - 1) {
                vals.push_back(-1.0);
                col_ind.push_back((i + 1) * N + j);
                ++counter;
            }
        }
    }
    row_ind[N * N] = counter;

    return { vals, col_ind, row_ind };
}

// Assemble right-hand side vector
std::vector<double> assemble_rhs_vector(size_t N) {
    std::vector<double> rhs(N * N);
    double h = 1.0 / (N + 1);

    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;
            rhs[i * N + j] = rhs_function(x, y) * h * h;
        }
    }

    return rhs;
}

// Apply Dirichlet boundary conditions to rhs vector
void apply_boundary_conditions(std::vector<double>& rhs, size_t N) {
    double h = 1.0 / (N + 1);

    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;

            // Bottom boundary (y = 0)
            if (i == 0) {
                rhs[i * N + j] += bc_function(x, 0.0);
            }
            // Top boundary (y = 1)
            if (i == N - 1) {
                rhs[i * N + j] += bc_function(x, 1.0);
            }
            // Left boundary (x = 0)
            if (j == 0) {
                rhs[i * N + j] += bc_function(0.0, y);
            }
            // Right boundary (x = 1)
            if (j == N - 1) {
                rhs[i * N + j] += bc_function(1.0, y);
            }
        }
    }
}

// Sparse matrix-vector multiplication (CRS format)
std::vector<double> sparse_matrix_vector_mult(const crs_matrix& A, const std::vector<double>& x) {
    std::vector<double> result(x.size(), 0.0);

    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); ++i) {
        size_t start = A.row_index[i];
        size_t end = A.row_index[i + 1];
        for (size_t j = start; j < end; ++j) {
            result[i] += A.non_zero_vals[j] * x[A.col_index[j]];
        }
    }

    return result;
}

// Dot product between two vectors
double dot_product(const std::vector<double>& v1, const std::vector<double>& v2) {
    double result = 0.0;
    #pragma omp parallel for reduction(+:result)
    for (size_t i = 0; i < v1.size(); ++i)
        result += v1[i] * v2[i];
    return result;
}

// Conjugate Gradient solver
void conjugate_gradient(const crs_matrix& A, const std::vector<double>& b, double tol, const int& maxItr, std::vector<double>& num_sol) {
    size_t n = b.size();
    std::vector<double> x(n, 0.0); // initial guess x0 = 0
    std::vector<double> r = b;
    std::vector<double> p = r;
    std::vector<double> Ap(n);

    double rho = dot_product(r, r);
    double rho0 = rho;

    int k = 0;
    while (rho > tol * tol * rho0 && k < maxItr) {
        Ap = sparse_matrix_vector_mult(A, p);
        double alpha = rho / dot_product(p, Ap);
        
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rho_new = dot_product(r, r);
        double beta = rho_new / rho;

        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i)
            p[i] = r[i] + beta * p[i];

        rho = rho_new;
        ++k;
    }

    std::cout << "Conjugate Gradient converged in " << k << " iterations." << std::endl;
    num_sol = x;
}

// Main program
int main(int argc, char* argv[]) {
    const double tol = 1e-6;
    const int N = atoi(argv[1]);
    std::cout << "N = " << N << std::endl;

    crs_matrix A = assemble_stiffness_matrix(N);
    std::vector<double> b = assemble_rhs_vector(N);
    apply_boundary_conditions(b, N);

    auto start = std::chrono::high_resolution_clock::now();
    std::vector<double> numerical_sol;
    conjugate_gradient(A, b, tol, N*N, numerical_sol);
    auto stop = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time = stop - start;
    std::cout << "Time taken: " << time.count() << " s to converge\n";
    std::vector<double> analytical_sol = analytical_sol_grid_points(N);

    double error = inf_discrete_norm(analytical_sol, numerical_sol, N);
    double error_L2 = l2_norm_2D(analytical_sol, numerical_sol, N);
    double error_eu = l2_norm(analytical_sol, numerical_sol);
    std::cout << "L2 norm of the error: " << error_L2 << std::endl;
    return 0;
}
