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

// Right-hand side function: f(x, y) = 2pi^2 sin(pi x) cos(pi y)
double rhs_function(double x, double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Dirichlet boundary condition
double bc_function(double x, double y) {
    return analytical_solution(x, y);
}

// L2 norm with integral
double l2_norm_2D(const std::vector<double>& v1, const std::vector<double>& v2, int N) {
    double h = 1.0 / N;
    double norm = 0.0;
    #pragma omp parallel for reduction(+:norm)
    for (size_t i = 0; i < v1.size(); ++i) {
        double diff = v1[i] - v2[i];
        norm += diff * diff;
    }
    return std::sqrt(norm * h * h);
}

// L2 Euclidean norm
double l2_norm(const std::vector<double>& v1, const std::vector<double>& v2) {
    double norm = 0.0;
    #pragma omp parallel for reduction(+:norm)
    for (size_t i = 0; i < v1.size(); ++i) {
        norm += (v1[i] - v2[i]) * (v1[i] - v2[i]);
    }
    return std::sqrt(norm);
}

// Fixed Euclidean norm implementation
double euclidean_norm(const std::vector<double>& x) {
    double norm = 0.0;
    #pragma omp parallel for reduction(+:norm)
    for (size_t i = 0; i < x.size(); ++i)
        norm += x[i] * x[i];
    return std::sqrt(norm);
}

// Infinity discrete norm
double inf_discrete_norm(const std::vector<double>& analytical, const std::vector<double>& approx, size_t N) {
    double norm = 0.0;
    #pragma omp parallel for reduction(max:norm)
    for (size_t i = 0; i < N * N; ++i)
        norm = std::max(norm, std::abs(analytical[i] - approx[i]));
    return norm;
}

// Analytical solution on grid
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

// Assemble CRS matrix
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
            if (i > 0) { vals.push_back(-1.0); col_ind.push_back((i - 1) * N + j); ++counter; }
            if (j > 0) { vals.push_back(-1.0); col_ind.push_back(i * N + (j - 1)); ++counter; }
            vals.push_back(4.0); col_ind.push_back(i * N + j); ++counter;
            if (j < N - 1) { vals.push_back(-1.0); col_ind.push_back(i * N + (j + 1)); ++counter; }
            if (i < N - 1) { vals.push_back(-1.0); col_ind.push_back((i + 1) * N + j); ++counter; }
        }
    }
    row_ind[N * N] = counter;
    return { vals, col_ind, row_ind };
}

// RHS vector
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

// Apply BC
void apply_boundary_conditions(std::vector<double>& rhs, size_t N) {
    double h = 1.0 / (N + 1);
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double y = (i + 1) * h;
            if (i == 0) rhs[i * N + j] += bc_function(x, 0.0);
            if (i == N - 1) rhs[i * N + j] += bc_function(x, 1.0);
            if (j == 0) rhs[i * N + j] += bc_function(0.0, y);
            if (j == N - 1) rhs[i * N + j] += bc_function(1.0, y);
        }
    }
}

// CRS matrix-vector multiplication
std::vector<double> sparse_matrix_vector_mult(const crs_matrix& A, const std::vector<double>& x) {
    std::vector<double> result(x.size(), 0.0);
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); ++i) {
        for (size_t j = A.row_index[i]; j < A.row_index[i + 1]; ++j) {
            result[i] += A.non_zero_vals[j] * x[A.col_index[j]];
        }
    }
    return result;
}

// Dot product
double dot_product(const std::vector<double>& v1, const std::vector<double>& v2) {
    double result = 0.0;
    #pragma omp parallel for reduction(+:result)
    for (size_t i = 0; i < v1.size(); ++i)
        result += v1[i] * v2[i];
    return result;
}

// Conjugate Gradient
void conjugate_gradient(const crs_matrix& A, const std::vector<double>& b, double tol, const int& maxItr, std::vector<double>& num_sol) {
    size_t n = b.size();
    std::vector<double> x(n, 0.0), r = b, p = r, Ap(n);
    double rho = dot_product(r, r), rho0 = rho;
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

// Main
int main(int argc, char* argv[]) {
    const double tol = 1e-6;
    const int N = atoi(argv[1]);
    std::cout << "N = " << N << std::endl;
    std::cout << "OMP threads: " << omp_get_max_threads() << std::endl;

    crs_matrix A = assemble_stiffness_matrix(N);
    std::vector<double> b = assemble_rhs_vector(N);
    apply_boundary_conditions(b, N);

    auto start = std::chrono::high_resolution_clock::now();
    std::vector<double> numerical_sol;
    conjugate_gradient(A, b, tol, N * N, numerical_sol);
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
