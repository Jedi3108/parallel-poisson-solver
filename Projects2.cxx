#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>

// Convergence parameters
static const double TOL = 1e-6;
static const int    MAX_ITERS = 10000;

// Exact solution: u(x, y) = sin(pi*x) * cos(pi*y)
double exact_solution(double x, double y)
{
    // This is zero on x=0, x=1, y=0, y=1, so it matches homogeneous Dirichlet
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Right-hand side: f(x, y) = -∆u
// For u = sin(pi*x)*cos(pi*y), f = 2*pi^2*sin(pi*x)*cos(pi*y)
double fRHS(double x, double y)
{
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Compute the global L2 error norm of a local solution chunk
double computeL2Error(const std::vector<double> &uLocal,
                      int N, int localRows,
                      int rowOffset, double h)
{
    double localSum = 0.0;
    for (int i = 0; i < localRows; ++i) {
        int global_i = rowOffset + i;
        double y = (global_i + 1) * h;   // local row -> y-coordinate
        for (int j = 0; j < N; ++j) {
            double x = (j + 1) * h;
            double diff = exact_solution(x, y) - uLocal[i*N + j];
            localSum += diff * diff;
        }
    }
    double globalSum = 0.0;
    MPI_Allreduce(&localSum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(globalSum);
}

// Dot product across all ranks
double dotProduct(const std::vector<double> &a, const std::vector<double> &b)
{
    double localSum = 0.0;
    for (size_t i = 0; i < a.size(); i++)
        localSum += a[i] * b[i];

    double globalSum = 0.0;
    MPI_Allreduce(&localSum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return globalSum;
}

// y = alpha*x + beta*y (local, in-place)
void axpby(const std::vector<double> &x, std::vector<double> &y,
           double alpha, double beta)
{
    for (size_t i = 0; i < x.size(); i++)
        y[i] = alpha * x[i] + beta * y[i];
}

// Exchange halos: bottom row with neighborBelow, top row with neighborAbove
void exchangeHalos(const std::vector<double> &u,
                   std::vector<double> &haloBelow,   // row from neighborBelow
                   std::vector<double> &haloAbove,   // row from neighborAbove
                   int N, int localRows,
                   int neighborBelow, int neighborAbove,
                   MPI_Comm cartComm)
{
    // Each row has N elements
    MPI_Request requests[4];
    int reqCount = 0;

    // Exchange with neighborBelow (which physically is rank-1 in this setup)
    if (neighborBelow != MPI_PROC_NULL) {
        // We will receive *their top row* into our haloBelow
        MPI_Irecv(haloBelow.data(), N, MPI_DOUBLE,
                  neighborBelow, 0, cartComm, &requests[reqCount++]);
        // We send our bottom row (i=0) to them
        MPI_Isend(&u[0], N, MPI_DOUBLE,
                  neighborBelow, 1, cartComm, &requests[reqCount++]);
    }

    // Exchange with neighborAbove (rank+1)
    if (neighborAbove != MPI_PROC_NULL) {
        // We will receive *their bottom row* into haloAbove
        MPI_Irecv(haloAbove.data(), N, MPI_DOUBLE,
                  neighborAbove, 1, cartComm, &requests[reqCount++]);
        // We send our top row (i=localRows-1) to them
        MPI_Isend(&u[(localRows - 1)*N], N, MPI_DOUBLE,
                  neighborAbove, 0, cartComm, &requests[reqCount++]);
    }

    if (reqCount > 0)
        MPI_Waitall(reqCount, requests, MPI_STATUSES_IGNORE);
}

// Apply the 5-point stencil: result = A*u
// We need the local data "u" plus the two halo rows.
void applyStencil(const std::vector<double> &u,
                  std::vector<double> &result,
                  const std::vector<double> &haloBelow,
                  const std::vector<double> &haloAbove,
                  int N, int localRows,
                  int neighborBelow, int neighborAbove)
{
    for (int i = 0; i < localRows; ++i) {
        for (int j = 0; j < N; ++j) {
            int idx = i*N + j;
            double val = 4.0 * u[idx];

            // Row below
            if (i == 0) {
                // if there's a neighborBelow, use haloBelow
                val -= (neighborBelow == MPI_PROC_NULL ? 0.0 : haloBelow[j]);
            } else {
                val -= u[(i - 1)*N + j];
            }

            // Row above
            if (i == localRows - 1) {
                // if there's a neighborAbove, use haloAbove
                val -= (neighborAbove == MPI_PROC_NULL ? 0.0 : haloAbove[j]);
            } else {
                val -= u[(i + 1)*N + j];
            }

            // Column left
            if (j > 0) {
                val -= u[i*N + (j - 1)];
            }
            // Column right
            if (j < N - 1) {
                val -= u[i*N + (j + 1)];
            }

            result[idx] = val;
        }
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Number of interior points in x and y
    int N = (argc > 1) ? std::atoi(argv[1]) : 50;

    if (rank == 0) {
        std::cout << "1D Domain Decomposition for 2D Poisson Equation\n";
        std::cout << "Grid Size N = " << N << std::endl;
        std::cout << "MPI Processes = " << size << std::endl;
    }

    // Create a 1D Cartesian topology
    MPI_Comm cartComm;
    int dims[1] = {size}, periods[1] = {0};
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &cartComm);

    // We want rank=0 to be the "bottom" in the domain, rank=size-1 the "top".
    // -> MPI_Cart_shift(..., 1, &neighborBelow, &neighborAbove) means:
    //    neighborBelow = rank-1, neighborAbove = rank+1
    int neighborBelow, neighborAbove;
    MPI_Cart_shift(cartComm, 0, 1, &neighborBelow, &neighborAbove);

    // Domain decomposition along y direction
    // localRows = how many rows (in y) does this rank own?
    int baseRows = N / size;
    int remainder = N % size;
    int localRows = baseRows + ((rank < remainder) ? 1 : 0);

    // rowOffset is how many rows are skipped before this rank
    int rowOffset = 0;
    for (int r = 0; r < rank; ++r) {
        rowOffset += baseRows + ((r < remainder) ? 1 : 0);
    }

    if (localRows <= 0) {
        std::cerr << "ERROR: rank " << rank << " has 0 rows!\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Allocate vectors: x (solution), b (RHS), r, p, Ap
    std::vector<double> x(localRows*N, 0.0);
    std::vector<double> b(localRows*N, 0.0);
    std::vector<double> r(localRows*N, 0.0);
    std::vector<double> p(localRows*N, 0.0);
    std::vector<double> Ap(localRows*N, 0.0);

    // Halo rows (each has N elements)
    std::vector<double> haloBelow(N, 0.0);  // from neighborBelow
    std::vector<double> haloAbove(N, 0.0);  // from neighborAbove

    // Grid spacing (assuming domain is [0,1]^2 with N interior points)
    double h = 1.0 / (N + 1);

    // Initialize b = fRHS(x,y)*h^2
    for (int i = 0; i < localRows; ++i) {
        int global_i = rowOffset + i;
        double y = (global_i + 1) * h;
        for (int j = 0; j < N; ++j) {
            double xcoord = (j + 1) * h;
            b[i*N + j] = fRHS(xcoord, y) * h * h;
        }
    }

    // If you needed special boundary handling for non-zero Dirichlet,
    // you'd adjust b[] here. For u=sin(pi*x)*cos(pi*y), boundaries are zero.

    // CG initialization:
    // r = b - A*x, but x=0 => r = b
    r = b;
    p = r;
    double rr_old = dotProduct(r, r);

    if (std::sqrt(rr_old) < TOL) {
        if (rank == 0) {
            std::cout << "Already converged at initial guess.\n";
        }
        MPI_Finalize();
        return 0;
    }

    double startTime = MPI_Wtime();
    int iter;
    for (iter = 0; iter < MAX_ITERS; ++iter) {
        // Ap = A*p
        // 1) Exchange halo for p
        exchangeHalos(p, haloBelow, haloAbove, N, localRows,
                      neighborBelow, neighborAbove, cartComm);
        // 2) apply stencil
        applyStencil(p, Ap, haloBelow, haloAbove, N, localRows,
                     neighborBelow, neighborAbove);

        double pAp = dotProduct(p, Ap);
        // If pAp <= 0 => something is likely incorrect, but let's just check
        if (std::fabs(pAp) < 1e-20) {
            if (rank == 0) {
                std::cerr << "p^T A p ~ 0 => breakdown\n";
            }
            break;
        }

        double alpha = rr_old / pAp;

        // x = x + alpha * p
        axpby(p, x, alpha, 1.0);

        // r = r - alpha * Ap
        axpby(Ap, r, -alpha, 1.0);

        double rr_new = dotProduct(r, r);
        if (std::sqrt(rr_new) < TOL) {
            rr_old = rr_new;
            break;
        }

        double beta = rr_new / rr_old;
        rr_old = rr_new;

        // p = r + beta * p
        axpby(p, r, beta, 1.0);
    }
    double endTime = MPI_Wtime();

    if (rank == 0) {
        std::cout << "CG converged in " << iter << " iterations, "
                  << "residual norm = " << std::sqrt(rr_old) << "\n";
        std::cout << "Solver Time: " << (endTime - startTime) << " seconds\n";
    }

    // Compute L2 error norm w.r.t exact solution
    double errorL2 = computeL2Error(x, N, localRows, rowOffset, h);
    if (rank == 0) {
        std::cout << "L2 Error Norm = " << errorL2 << std::endl;
    }

    MPI_Finalize();
    return 0;
}
