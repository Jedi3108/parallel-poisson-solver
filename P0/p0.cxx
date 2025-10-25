/*******************************************************
 * 2D Poisson Equation - Finite Difference - Conjugate Gradient
 *
 * PDE:
 *   -Delta u = f,        in Omega = (0,1)^2
 *   u = g,               on boundary of Omega
 *
 * Exact solution: u(x,y) = sin(pi*x)*cos(pi*y)
 * => f(x,y) = 2 * (pi^2) * sin(pi*x)*cos(pi*y)
 *
 * Discretization:
 *   * Uniform grid with (N+1)x(N+1) points in [0,1]^2.
 *   * h = 1/N, unknowns at interior points i=1..N-1, j=1..N-1.
 *   * 5-point stencil with Dirichlet boundary conditions.
 *
 * CRS matrix + CG solver, measure solver time, compute L2 error.
 *******************************************************/

#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>   // for timing
#include <cstdlib>  // for atoi

//----------------------------------------------------------------------------
// Exact solution u(x,y) = sin(pi*x)*cos(pi*y) => used for f and boundary g
//----------------------------------------------------------------------------

// Right-hand side f for the PDE  -Delta u = f
// If u(x,y) = sin(pi*x)*cos(pi*y), then
// Laplacian(u) = -2*pi^2*sin(pi*x)*cos(pi*y), so -Delta(u) = +2*pi^2*sin(pi*x)*cos(pi*y).
inline double rhs_function(double x, double y) {
    static const double pi = 3.141592653589793;
    return 2.0 * pi * pi * std::sin(pi*x) * std::cos(pi*y);
}

// Dirichlet boundary condition g = u on boundary
// For the exact solution u(x,y) = sin(pi*x)*cos(pi*y),
inline double boundary_function(double x, double y) {
    static const double pi = 3.141592653589793;
    return std::sin(pi*x)*std::cos(pi*y);
}

//----------------------------------------------------------------------------
// CRS storage for sparse matrix
//----------------------------------------------------------------------------
struct SparseMatrixCRS {
    std::vector<double> values;     // Non-zero values
    std::vector<int>    col_index;  // Column indices for each non-zero
    std::vector<int>    row_ptr;    // row_ptr[r] = index in values[] where row r starts
};

//----------------------------------------------------------------------------
// Matrix-vector product for CRS
//----------------------------------------------------------------------------
void matvec(const SparseMatrixCRS &A, const std::vector<double> &x, std::vector<double> &y) {
    int nrows = static_cast<int>(A.row_ptr.size()) - 1;
    y.assign(nrows, 0.0);  // reset output
    for (int row = 0; row < nrows; ++row) {
        // Entries from row_ptr[row] up to (but not including) row_ptr[row+1]
        for (int idx = A.row_ptr[row]; idx < A.row_ptr[row+1]; ++idx) {
            int col = A.col_index[idx];
            y[row] += A.values[idx] * x[col];
        }
    }
}

//----------------------------------------------------------------------------
// Inner product
//----------------------------------------------------------------------------
double dot(const std::vector<double> &r, const std::vector<double> &s) {
    double sum = 0.0;
    for (size_t i = 0; i < r.size(); ++i) {
        sum += r[i] * s[i];
    }
    return sum;
}

//----------------------------------------------------------------------------
// axpby: y = alpha*x + beta*y
//----------------------------------------------------------------------------
void axpby(double alpha, const std::vector<double> &x,
           double beta,  std::vector<double> &y) {
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = alpha*x[i] + beta*y[i];
    }
}

//----------------------------------------------------------------------------
// Conjugate Gradient solver for A x = b with tolerance tol
//----------------------------------------------------------------------------
int conjugate_gradient(const SparseMatrixCRS &A,
                       const std::vector<double> &b,
                       std::vector<double> &x,
                       double tol,
                       int max_iter)
{
    int n = static_cast<int>(b.size());
    std::vector<double> r(n), p(n), Ap(n);

    // r = b - A*x
    matvec(A, x, r);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - r[i];
    }
    p = r;  // initial search direction
    double rr_old = dot(r, r);

    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        // Ap = A*p
        matvec(A, p, Ap);
        double alpha = rr_old / dot(p, Ap);

        // x = x + alpha * p
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
        }
        // r = r - alpha * Ap
        for (int i = 0; i < n; ++i) {
            r[i] -= alpha * Ap[i];
        }

        double rr_new = dot(r, r);
        // Check convergence
        if (std::sqrt(rr_new) < tol) {
            break;
        }
        // p = r + (rr_new/rr_old) * p
        double beta = rr_new / rr_old;
        for (int i = 0; i < n; ++i) {
            p[i] = r[i] + beta * p[i];
        }
        rr_old = rr_new;
    }
    return iter;
}

//----------------------------------------------------------------------------
// Build the 2D Poisson matrix in CRS format using a 5-point stencil.
// We have (N-1)*(N-1) unknowns (i,j) with i,j=1..(N-1).
// h = 1.0 / N, typical finite-difference scheme: ( -4, +1, +1, +1, +1 ) / h^2
//----------------------------------------------------------------------------
SparseMatrixCRS build_poisson_matrix_crs(int N, double h) {
    // Total interior unknowns
    int interior_size = (N-1)*(N-1);

    SparseMatrixCRS A;
    A.row_ptr.resize(interior_size+1, 0);

    // We will store for each row a small set of (col, val)
    // Then we'll convert them into (values, col_index) sorted by col, and build row_ptr.

    std::vector<std::vector<std::pair<int,double>>> rowData(interior_size);

    double inv_h2 = 1.0/(h*h);

    // Helper lambda to map (i,j) -> row index
    auto index = [N](int i, int j) {
        return i + (N-1)*j;
    };

    for(int j = 1; j < N; ++j) {
        for(int i = 1; i < N; ++i) {
            // global row for interior point (i,j)
            int row = index(i-1, j-1);

            // main diagonal: -4/h^2
            rowData[row].push_back({row, -4.0 * inv_h2});

            // If there's a left neighbor
            if(i - 1 >= 1) {
                int col = index((i-1)-1, j-1);
                rowData[row].push_back({col, inv_h2});
            }
            // If there's a right neighbor
            if(i + 1 <= N-1) {
                int col = index((i+1)-1, j-1);
                rowData[row].push_back({col, inv_h2});
            }
            // If there's a down neighbor
            if(j - 1 >= 1) {
                int col = index(i-1, (j-1)-1);
                rowData[row].push_back({col, inv_h2});
            }
            // If there's an up neighbor
            if(j + 1 <= N-1) {
                int col = index(i-1, (j+1)-1);
                rowData[row].push_back({col, inv_h2});
            }
        }
    }

    // Now we sort each row by column index and fill in the CRS structure
    int nnz = 0;
    for(int r = 0; r < interior_size; ++r) {
        // Sort by col index
        std::sort(rowData[r].begin(), rowData[r].end(),
                  [](auto &a, auto &b){return a.first < b.first;});
        // Count unique entries
        nnz += static_cast<int>(rowData[r].size());
    }

    A.values.resize(nnz);
    A.col_index.resize(nnz);

    int idx = 0;
    for(int r = 0; r < interior_size; ++r) {
        A.row_ptr[r] = idx;
        for (auto &cv : rowData[r]) {
            A.col_index[idx] = cv.first;
            A.values[idx]    = cv.second;
            idx++;
        }
    }
    A.row_ptr[interior_size] = nnz;

    return A;
}

//----------------------------------------------------------------------------
// Build the RHS vector b. Also incorporate boundary conditions:
// For each interior point (i,j), the PDE is: -4u(i,j) + u(i+/-1,j) + u(i,j+/-1) = h^2 * f(i,j)
// BUT if a neighbor is on the boundary, that known boundary value g is subtracted from the RHS.
// (N-1)*(N-1) system unknowns, indexing (i-1, j-1).
//----------------------------------------------------------------------------
std::vector<double> build_rhs(int N, double h) {
    int interior_size = (N-1)*(N-1);
    std::vector<double> b(interior_size, 0.0);

    // map (i,j) in 1..N-1 to row index
    auto index = [N](int i, int j) {
        return i + (N-1)*j;
    };

    for (int j = 1; j < N; ++j) {
        double y = j*h;
        for (int i = 1; i < N; ++i) {
            double x = i*h;
            int row = index(i-1, j-1);

            // Right-hand side from the PDE: h^2 * f(x,y)
            double val = (h*h) * rhs_function(x,y);

            // Check if neighbor is on boundary => subtract boundary value from val
            // 5-pt stencil => each direction if it hits boundary
            // left neighbor i-1=0 => boundary
            if (i - 1 == 0) {
                val -= boundary_function(0.0, y);
            }
            // right neighbor i+1=N => boundary
            if (i + 1 == N) {
                val -= boundary_function(1.0, y);
            }
            // down neighbor j-1=0 => boundary
            if (j - 1 == 0) {
                val -= boundary_function(x, 0.0);
            }
            // up neighbor j+1=N => boundary
            if (j + 1 == N) {
                val -= boundary_function(x, 1.0);
            }
            b[row] = val;
        }
    }
    return b;
}

//----------------------------------------------------------------------------
// Compute the discrete L2 error: sum_{i,j} ( u_approx(i,j) - u_exact(i,j) )^2 * h^2
// Then take sqrt(...) of that sum. i=1..N-1, j=1..N-1
// The index in the solution vector is row = (i-1) + (N-1)*(j-1).
//----------------------------------------------------------------------------
double compute_L2_error(const std::vector<double> &x, int N, double h) {
    double sum_sq = 0.0;

    // map (i,j) to index in the solution x
    auto index = [N](int i, int j) {
        return i + (N-1)*j;
    };

    for (int j = 1; j < N; ++j) {
        double y = j*h;
        for (int i = 1; i < N; ++i) {
            double X = x[index(i-1, j-1)];  // numerical solution
            double Xe = boundary_function(i*h, y); // exact = sin(pi*x)*cos(pi*y)
            double diff = (X - Xe);
            sum_sq += diff*diff;
        }
    }
    sum_sq *= (h*h);
    return std::sqrt(sum_sq);
}

//----------------------------------------------------------------------------
// Main
//----------------------------------------------------------------------------
int main(int argc, char** argv) {
    // 1) Parse command line for N
    int N = 64; // default
    if (argc > 1) {
        N = std::atoi(argv[1]);
        if (N < 2) {
            std::cerr << "N must be >= 2. Using N=2.\n";
            N = 2;
        }
    }
    double h = 1.0 / double(N);

    // 2) Build the Poisson matrix in CRS
    SparseMatrixCRS A = build_poisson_matrix_crs(N, h);

    // 3) Build the RHS vector (including boundary terms)
    std::vector<double> b = build_rhs(N, h);

    int interior_size = (N-1)*(N-1);
    std::vector<double> x(interior_size, 0.0);  // initial guess = 0

    // 4) Solve the system using Conjugate Gradient
    double tol = 1e-10;
    int max_iter = 20000;

    // Measure time of the solver
    auto start_time = std::chrono::high_resolution_clock::now();

    int iters = conjugate_gradient(A, b, x, tol, max_iter);

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(end_time - start_time).count();

    // 5) Compute the L2 error
    double L2_error = compute_L2_error(x, N, h);

    // 6) Print results
    std::cout << "====================================================\n";
    std::cout << "2D Poisson using 5-pt finite difference, N=" << N << "\n";
    std::cout << "(Grid has (N+1)x(N+1) points, system size = " << interior_size << ")\n";
    std::cout << "CG converged in " << iters << " iterations.\n";
    std::cout << "Solver time: " << elapsed_sec << " seconds.\n";
    std::cout << "L2 error wrt exact solution: " << L2_error << "\n";
    std::cout << "Expected convergence ~ O(h^2) => h=" << h << "\n";
    std::cout << "====================================================\n";

    return 0;
}
