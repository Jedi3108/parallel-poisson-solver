#include <mpi.h>
#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cassert>

//---------------------------------------------------------
// Helper functions
//---------------------------------------------------------
inline double rhs_function(double x, double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

inline double dirichlet_bc(double x, double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

inline double analytical_solution(double x, double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// 2D index: accessing a 2D array stored in 1D (row-major)
inline int idx2D(int i, int j, int nx) {
    return j * nx + i;
}

//---------------------------------------------------------
// Dot product over the interior (excluding ghost rows)
//---------------------------------------------------------
double dot_local(const std::vector<double> &a,
                 const std::vector<double> &b,
                 int nx,       // interior columns
                 int nyLocal)  // number of local interior rows
{
    double sum = 0.0;
    for (int j = 1; j <= nyLocal; ++j)
        for (int i = 0; i < nx; ++i)
            sum += a[idx2D(i, j, nx)] * b[idx2D(i, j, nx)];
    return sum;
}

//---------------------------------------------------------
// Non-blocking halo exchange using MPI_Isend/Irecv.
// Uses the Cartesian topology to communicate with upper and lower neighbors.
//  - If there is an upper neighbor: send row 1 upward, receive into ghost row 0.
//  - If there is a lower neighbor: send row nyLocal downward, receive into ghost row nyLocal+1.
//---------------------------------------------------------
void exchange_ghost_rows(std::vector<double> &arr,
                         int nx,
                         int nyLocal,
                         int rankAbove,
                         int rankBelow,
                         MPI_Comm comm)
{
    MPI_Request requests[4];
    int reqCount = 0;
    // Exchange with the upper neighbor.
        // Receive ghost row (j = 0) from above with tag 101.
        MPI_Irecv(&arr[idx2D(0, 0, nx)], nx, MPI_DOUBLE, rankAbove, 101, comm, &requests[reqCount++]);
        // Send first interior row (j = 1) upward with tag 100.
        MPI_Isend(&arr[idx2D(0, 1, nx)], nx, MPI_DOUBLE, rankAbove, 100, comm, &requests[reqCount++]);
    // Exchange with the lower neighbor.
        // Receive ghost row (j = nyLocal+1) from below with tag 100.
        MPI_Irecv(&arr[idx2D(0, nyLocal+1, nx)], nx, MPI_DOUBLE, rankBelow, 100, comm, &requests[reqCount++]);
        // Send last interior row (j = nyLocal) downward with tag 101.
        MPI_Isend(&arr[idx2D(0, nyLocal, nx)], nx, MPI_DOUBLE, rankBelow, 101, comm, &requests[reqCount++]);
   
    MPI_Waitall(reqCount, requests, MPI_STATUSES_IGNORE);
}

//---------------------------------------------------------
// Apply 5-point stencil: compute Ap = A*p
//---------------------------------------------------------
void apply_stencil(const std::vector<double> &p,
                   std::vector<double> &Ap,
                   int nx,
                   int nyLocal,
                   double inv_h2)
{
    for (int j = 1; j <= nyLocal; ++j) {
        for (int i = 0; i < nx; ++i) {
            double center = p[idx2D(i, j, nx)];
            double left   = (i > 0) ? p[idx2D(i - 1, j, nx)] : 0.0;
            double right  = (i < nx - 1) ? p[idx2D(i + 1, j, nx)] : 0.0;
            double up     = p[idx2D(i, j - 1, nx)];
            double down   = p[idx2D(i, j + 1, nx)];
            Ap[idx2D(i, j, nx)] = inv_h2 * (4.0 * center - left - right - up - down);
        }
    }
}

//---------------------------------------------------------
// Structure for storing local data (with ghost rows)
//---------------------------------------------------------
struct LocalData {
    int nx;         // number of interior columns
    int nyLocal;    // number of local interior rows
    std::vector<double> x;   // current solution
    std::vector<double> r;   // residual
    std::vector<double> p;   // search direction
    std::vector<double> b;   // right-hand side
    
    LocalData(int nx_, int nyLocal_)
        : nx(nx_), nyLocal(nyLocal_),
          x((nyLocal_ + 2) * nx_), r((nyLocal_ + 2) * nx_),
          p((nyLocal_ + 2) * nx_), b((nyLocal_ + 2) * nx_, 0.0)
    {}
};

//---------------------------------------------------------
// Structure to hold solution information
//---------------------------------------------------------
struct solutionInfo {
    size_t iterations;
    double final_residuum;
    double initial_residuum;
};

//---------------------------------------------------------
// Distributed CG solver using halo exchange and the 5-point stencil.
//---------------------------------------------------------
solutionInfo distributed_CG(LocalData &ld,
                            double h,
                            double tol_factor,
                            size_t maxIters,
                            int rankAbove,
                            int rankBelow,
                            MPI_Comm comm)
{
    const int nx = ld.nx;
    const int nyLocal = ld.nyLocal;
    double inv_h2 = 1.0 / (h * h);
    
    // Initialize: x = 0, r = b, p = r (only for interior rows, j = 1..nyLocal)
    for (int j = 1; j <= nyLocal; ++j) {
        for (int i = 0; i < nx; ++i) {
            ld.x[idx2D(i, j, nx)] = 0.0;
            ld.r[idx2D(i, j, nx)] = ld.b[idx2D(i, j, nx)];
            ld.p[idx2D(i, j, nx)] = ld.r[idx2D(i, j, nx)];
        }
    }
    
    double rr_local = dot_local(ld.r, ld.r, nx, nyLocal);
    double rr_global = 0.0;
    MPI_Allreduce(&rr_local, &rr_global, 1, MPI_DOUBLE, MPI_SUM, comm);
    double initial_res = std::sqrt(rr_global);
    double current_res = initial_res;
    
    size_t iter = 0;
    std::vector<double> Ap((nyLocal + 2) * nx, 0.0);
    
    for (; iter < maxIters; ++iter) {
        if (current_res < tol_factor * initial_res)
            break;
        
        // Exchange ghost rows for p using non-blocking communications.
        exchange_ghost_rows(ld.p, nx, nyLocal, rankAbove, rankBelow, comm);
        
        // Compute Ap = A*p using the 5-point stencil.
        apply_stencil(ld.p, Ap, nx, nyLocal, inv_h2);
        
        // Compute dot product: p^T * Ap over the interior.
        double denom_local = 0.0;
        for (int j = 1; j <= nyLocal; ++j)
            for (int i = 0; i < nx; ++i)
                denom_local += ld.p[idx2D(i, j, nx)] * Ap[idx2D(i, j, nx)];
        double denom_global = 0.0;
        MPI_Allreduce(&denom_local, &denom_global, 1, MPI_DOUBLE, MPI_SUM, comm);
        
        if (std::fabs(denom_global) < 1e-30)
            break;
        
        double alpha = rr_global / denom_global;
        
        // Update x and r.
        double rr_new_local = 0.0;
        for (int j = 1; j <= nyLocal; ++j) {
            for (int i = 0; i < nx; ++i) {
                ld.x[idx2D(i, j, nx)] += alpha * ld.p[idx2D(i, j, nx)];
                ld.r[idx2D(i, j, nx)] -= alpha * Ap[idx2D(i, j, nx)];
                double rv = ld.r[idx2D(i, j, nx)];
                rr_new_local += rv * rv;
            }
        }
        double rr_new_global = 0.0;
        MPI_Allreduce(&rr_new_local, &rr_new_global, 1, MPI_DOUBLE, MPI_SUM, comm);
        double rr_new_sqrt = std::sqrt(rr_new_global);
        
        if (rr_new_sqrt < tol_factor * initial_res) {
            iter++;
            current_res = rr_new_sqrt;
            break;
        }
        
        double beta = rr_new_global / rr_global;
        
        // Update search direction: p = r + beta * p.
        for (int j = 1; j <= nyLocal; ++j)
            for (int i = 0; i < nx; ++i)
                ld.p[idx2D(i, j, nx)] = ld.r[idx2D(i, j, nx)] + beta * ld.p[idx2D(i, j, nx)];
        
        rr_global = rr_new_global;
        current_res = rr_new_sqrt;
    }
    
    solutionInfo s;
    s.iterations = iter;
    s.final_residuum = current_res;
    s.initial_residuum = initial_res;
    return s;
}

//---------------------------------------------------------
// Assemble local right-hand side and impose boundary conditions.
//---------------------------------------------------------
void assemble_local_rhs(LocalData &ld,
                        int jStart, int jEnd,
                        double h,
                        int N,
                        int rank,
                        int size)
{
    int nx = ld.nx;
    int nyLocal = ld.nyLocal;
    for (int jLoc = 1; jLoc <= nyLocal; ++jLoc) {
        int j = jStart + (jLoc - 1); // global interior row index
        double y = (j + 1) * h;
        for (int i = 0; i < nx; ++i) {
            double x = (i + 1) * h;
            ld.b[idx2D(i, jLoc, nx)] = rhs_function(x, y);
            double coeff = 1.0 / (h * h);
            if (i == 0)
                ld.b[idx2D(i, jLoc, nx)] += coeff * dirichlet_bc(0.0, y);
            if (i == nx - 1)
                ld.b[idx2D(i, jLoc, nx)] += coeff * dirichlet_bc(1.0, y);
            if (j == 0)
                ld.b[idx2D(i, jLoc, nx)] += coeff * dirichlet_bc(x, 0.0);
            if (j == (N - 2))
                ld.b[idx2D(i, jLoc, nx)] += coeff * dirichlet_bc(x, 1.0);
        }
    }
}

//---------------------------------------------------------
// Compute L2 error by gathering the local solution on rank 0.
//---------------------------------------------------------
double compute_l2_error_gather(const LocalData &ld,
                               int jStart, int jEnd,
                               double h,
                               int N,
                               MPI_Comm comm,
                               int rank, int size)
{
    int localCount = ld.nyLocal * ld.nx; // only interior rows
    std::vector<int> counts(size), displs(size);
    MPI_Gather(&localCount, 1, MPI_INT,
               counts.data(), 1, MPI_INT, 0, comm);
    int totalElems = 0;
    if (rank == 0) {
        for (int r = 0; r < size; ++r)
            totalElems += counts[r];
        displs[0] = 0;
        for (int r = 1; r < size; ++r)
            displs[r] = displs[r - 1] + counts[r - 1];
    }
    
    // Pack local interior solution (exclude ghost rows)
    std::vector<double> xLocalPacked(localCount);
    {
        int idxPack = 0;
        for (int jLoc = 1; jLoc <= ld.nyLocal; ++jLoc)
            for (int i = 0; i < ld.nx; ++i)
                xLocalPacked[idxPack++] = ld.x[idx2D(i, jLoc, ld.nx)];
    }
    
    std::vector<double> xGlobal;
    if (rank == 0)
        xGlobal.resize(totalElems);
    
    MPI_Gatherv(xLocalPacked.data(), localCount, MPI_DOUBLE,
                xGlobal.data(), counts.data(), displs.data(),
                MPI_DOUBLE, 0, comm);
    
    double l2_error = 0.0;
    if (rank == 0) {
        std::vector<double> fullSol((N - 1) * (N - 1), 0.0);
        std::vector<int> rowCountsRank(size), rowStartsRank(size);
        for (int r = 0; r < size; ++r)
            rowCountsRank[r] = counts[r] / ld.nx;
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            rowStartsRank[r] = offset;
            offset += rowCountsRank[r];
        }
        for (int r = 0; r < size; ++r) {
            int rowStartR = rowStartsRank[r];
            int numRowsR  = rowCountsRank[r];
            int startPos  = displs[r];
            for (int jj = 0; jj < numRowsR; ++jj)
                for (int i = 0; i < ld.nx; ++i)
                    fullSol[(rowStartR + jj) * ld.nx + i] = xGlobal[startPos + jj * ld.nx + i];
        }
        double sumSq = 0.0;
        double h2 = h * h;
        for (int j = 0; j < (N - 1); ++j) {
            double y = (j + 1) * h;
            for (int i = 0; i < (N - 1); ++i) {
                double x = (i + 1) * h;
                double diff = fullSol[j * (N - 1) + i] - analytical_solution(x, y);
                sumSq += diff * diff;
            }
        }
        l2_error = std::sqrt(sumSq * h2);
    }
    MPI_Bcast(&l2_error, 1, MPI_DOUBLE, 0, comm);
    return l2_error;
}

//---------------------------------------------------------
// Main function
//---------------------------------------------------------
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Create a 1D Cartesian communicator.
    int dims[1] = { size };
    int periods[1] = { 0 };
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &cart_comm);
    
    int rankAbove, rankBelow;
    MPI_Cart_shift(cart_comm, 0, 1, &rankAbove, &rankBelow);
    
    // Read grid size N from the command line (default 100).
    int N = 100;
    if (argc > 1)
        N = std::stoi(argv[1]);
    
    // Total interior rows = N-1.
    int nyGlobal = N - 1;
    if (size > nyGlobal) {
        if (rank == 0)
            std::cerr << "Number of MPI ranks exceeds interior rows. Exiting.\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    // Decompose the domain in the y-direction.
    int base = nyGlobal / size;
    int rem  = nyGlobal % size;
    int jStart = 0, jEnd = -1;
    {
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            int count = base + (r < rem ? 1 : 0);
            int start = offset;
            int end = offset + count - 1;
            offset += count;
            if (r == rank) {
                jStart = start;
                jEnd = end;
                break;
            }
        }
    }
    int nyLocal = (jEnd - jStart + 1); // local interior rows
    int nx = N - 1;                   // interior columns
    double h = 1.0 / double(N);
    
    // Allocate local data and assemble the local RHS.
    LocalData ld(nx, nyLocal);
    assemble_local_rhs(ld, jStart, jEnd, h, N, rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // Run the Conjugate Gradient solver.
    double tol = 1e-12;
    size_t maxIters = N;
    auto t0 = std::chrono::high_resolution_clock::now();
    solutionInfo sol = distributed_CG(ld, h, tol, maxIters, rankAbove, rankBelow, cart_comm);
    auto t1 = std::chrono::high_resolution_clock::now();
    double localTime = std::chrono::duration<double>(t1 - t0).count();
    
    double totalTime = 0.0;
    MPI_Reduce(&localTime, &totalTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    
    // Compute the L2 error.
    double l2Error = compute_l2_error_gather(ld, jStart, jEnd, h, N, MPI_COMM_WORLD, rank, size);
    
    // Print results on rank 0.
    if (rank == 0) {
        std::cout << "Poisson 2D (5-pt) - Domain Decomp / Halo Exchange\n";
        std::cout << "N = " << N << "  => interior " << (N - 1) << "x" << (N - 1) << "\n"
                  << "MPI ranks:     " << size << "\n"
                  << "Iterations:    " << sol.iterations << "\n"
                  << std::fixed << std::setprecision(8)
                  << "L2 Error:      " << l2Error << "\n"
                  << "Time (max):    " << totalTime << " sec\n";
     //   std::cout << "Initial Res:   " << sol.initial_residuum
        //          << ", Final Res: " << sol.final_residuum << "\n";
    }
    
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
