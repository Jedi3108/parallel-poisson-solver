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
// Dot product over the interior (excluding ghost cells)
//---------------------------------------------------------
double dot_local(const std::vector<double> &a,
                 const std::vector<double> &b,
                 int nxLocal,    // local interior columns
                 int nyLocal)    // local interior rows
{
    double sum = 0.0;
    for (int j = 1; j <= nyLocal; ++j)
        for (int i = 1; i <= nxLocal; ++i)
            sum += a[idx2D(i, j, nxLocal+2)] * b[idx2D(i, j, nxLocal+2)];
    return sum;
}

//---------------------------------------------------------
// Non-blocking ghost exchange: posts all messages and returns
// without waiting. Reuses the pre-created column_type.
//---------------------------------------------------------
void start_exchange_ghost_cells(std::vector<double> &arr,
                                MPI_Request requests[8],
                                int nxLocal,
                                int nyLocal,
                                int rankLeft,
                                int rankRight,
                                int rankAbove,
                                int rankBelow,
                                MPI_Comm comm,
                                MPI_Datatype column_type)
{
    int reqCount = 0;
    // Exchange with left neighbor:
    MPI_Isend(&arr[idx2D(1, 1, nxLocal+2)], 1, column_type, rankLeft, 0, comm, &requests[reqCount++]);
    MPI_Irecv(&arr[idx2D(0, 1, nxLocal+2)], 1, column_type, rankLeft, 1, comm, &requests[reqCount++]);
    
    // Exchange with right neighbor:
    MPI_Isend(&arr[idx2D(nxLocal, 1, nxLocal+2)], 1, column_type, rankRight, 1, comm, &requests[reqCount++]);
    MPI_Irecv(&arr[idx2D(nxLocal+1, 1, nxLocal+2)], 1, column_type, rankRight, 0, comm, &requests[reqCount++]);
    
    // Exchange with top neighbor (rows):
    MPI_Isend(&arr[idx2D(1, 1, nxLocal+2)], nxLocal, MPI_DOUBLE, rankAbove, 2, comm, &requests[reqCount++]);
    MPI_Irecv(&arr[idx2D(1, 0, nxLocal+2)], nxLocal, MPI_DOUBLE, rankAbove, 3, comm, &requests[reqCount++]);
    
    // Exchange with bottom neighbor (rows):
    MPI_Isend(&arr[idx2D(1, nyLocal, nxLocal+2)], nxLocal, MPI_DOUBLE, rankBelow, 3, comm, &requests[reqCount++]);
    MPI_Irecv(&arr[idx2D(1, nyLocal+1, nxLocal+2)], nxLocal, MPI_DOUBLE, rankBelow, 2, comm, &requests[reqCount++]);
}

//---------------------------------------------------------
// Structure for storing local data (with ghost cells)
//---------------------------------------------------------
struct LocalData {
    int nxLocal;    // number of local interior columns
    int nyLocal;    // number of local interior rows
    std::vector<double> x;   // current solution (with ghost cells)
    std::vector<double> r;   // residual (with ghost cells)
    std::vector<double> p;   // search direction (with ghost cells)
    std::vector<double> b;   // right-hand side (with ghost cells)
    
    LocalData(int nxLocal_, int nyLocal_)
        : nxLocal(nxLocal_), nyLocal(nyLocal_),
          x((nyLocal_ + 2) * (nxLocal_ + 2)), r((nyLocal_ + 2) * (nxLocal_ + 2)),
          p((nyLocal_ + 2) * (nxLocal_ + 2)), b((nyLocal_ + 2) * (nxLocal_ + 2), 0.0)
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
// Optimized distributed CG solver using overlapping communications,
// reuse of MPI derived datatypes, and 2D domain decomposition.
//---------------------------------------------------------
solutionInfo distributed_CG(LocalData &ld,
                            double h,
                            double tol_factor,
                            size_t maxIters,
                            int rankLeft,
                            int rankRight,
                            int rankAbove,
                            int rankBelow,
                            MPI_Comm comm)
{
    const int nxLocal = ld.nxLocal;
    const int nyLocal = ld.nyLocal;
    double inv_h2 = 1.0 / (h * h);
    
    // Create and commit the column datatype only once.
    MPI_Datatype column_type;
    MPI_Type_vector(nyLocal, 1, nxLocal+2, MPI_DOUBLE, &column_type);
    MPI_Type_commit(&column_type);
    
    // Initialize: x = 0, r = b, p = r (for interior cells)
    for (int j = 1; j <= nyLocal; ++j) {
        for (int i = 1; i <= nxLocal; ++i) {
            ld.x[idx2D(i, j, nxLocal+2)] = 0.0;
            ld.r[idx2D(i, j, nxLocal+2)] = ld.b[idx2D(i, j, nxLocal+2)];
            ld.p[idx2D(i, j, nxLocal+2)] = ld.r[idx2D(i, j, nxLocal+2)];
        }
    }
    
    double rr_local = dot_local(ld.r, ld.r, nxLocal, nyLocal);
    double rr_global = 0.0;
    MPI_Allreduce(&rr_local, &rr_global, 1, MPI_DOUBLE, MPI_SUM, comm);
    double initial_res = std::sqrt(rr_global);
    double current_res = initial_res;
    
    size_t iter = 0;
    std::vector<double> Ap((nyLocal + 2) * (nxLocal + 2), 0.0);
    
    for (; iter < maxIters; ++iter) {
        if (current_res < tol_factor * initial_res)
            break;
        
        MPI_Request requests[8];
        // Start non-blocking ghost exchange and begin overlapping computation.
        start_exchange_ghost_cells(ld.p, requests, nxLocal, nyLocal,
                                   rankLeft, rankRight, rankAbove, rankBelow,
                                   comm, column_type);
        
        // Overlap: compute the inner region of Ap that does not depend on ghost data.
        // (Inner region: indices where i=2..nxLocal-1 and j=2..nyLocal-1)
        if (nxLocal > 2 && nyLocal > 2) {
            for (int j = 2; j <= nyLocal - 1; ++j) {
                for (int i = 2; i <= nxLocal - 1; ++i) {
                    double center = ld.p[idx2D(i, j, nxLocal+2)];
                    double left   = ld.p[idx2D(i-1, j, nxLocal+2)];
                    double right  = ld.p[idx2D(i+1, j, nxLocal+2)];
                    double up     = ld.p[idx2D(i, j-1, nxLocal+2)];
                    double down   = ld.p[idx2D(i, j+1, nxLocal+2)];
                    Ap[idx2D(i, j, nxLocal+2)] = inv_h2 * (4.0 * center - left - right - up - down);
                }
            }
        }
        
        // Wait for all ghost data to arrive.
        MPI_Waitall(8, requests, MPI_STATUSES_IGNORE);
        
        // Compute the boundary cells that depend on ghost data.
        // Top and bottom rows:
        for (int i = 1; i <= nxLocal; ++i) {
            { // Top row (j = 1)
                int j = 1;
                double center = ld.p[idx2D(i, j, nxLocal+2)];
                double left   = ld.p[idx2D(i-1, j, nxLocal+2)];
                double right  = ld.p[idx2D(i+1, j, nxLocal+2)];
                double up     = ld.p[idx2D(i, j-1, nxLocal+2)];
                double down   = ld.p[idx2D(i, j+1, nxLocal+2)];
                Ap[idx2D(i, j, nxLocal+2)] = inv_h2 * (4.0 * center - left - right - up - down);
            }
            { // Bottom row (j = nyLocal)
                int j = nyLocal;
                double center = ld.p[idx2D(i, j, nxLocal+2)];
                double left   = ld.p[idx2D(i-1, j, nxLocal+2)];
                double right  = ld.p[idx2D(i+1, j, nxLocal+2)];
                double up     = ld.p[idx2D(i, j-1, nxLocal+2)];
                double down   = ld.p[idx2D(i, j+1, nxLocal+2)];
                Ap[idx2D(i, j, nxLocal+2)] = inv_h2 * (4.0 * center - left - right - up - down);
            }
        }
        // Left and right columns (for rows not yet updated)
        for (int j = 2; j <= nyLocal - 1; ++j) {
            { // Left column (i = 1)
                int i = 1;
                double center = ld.p[idx2D(i, j, nxLocal+2)];
                double left   = ld.p[idx2D(i-1, j, nxLocal+2)];
                double right  = ld.p[idx2D(i+1, j, nxLocal+2)];
                double up     = ld.p[idx2D(i, j-1, nxLocal+2)];
                double down   = ld.p[idx2D(i, j+1, nxLocal+2)];
                Ap[idx2D(i, j, nxLocal+2)] = inv_h2 * (4.0 * center - left - right - up - down);
            }
            { // Right column (i = nxLocal)
                int i = nxLocal;
                double center = ld.p[idx2D(i, j, nxLocal+2)];
                double left   = ld.p[idx2D(i-1, j, nxLocal+2)];
                double right  = ld.p[idx2D(i+1, j, nxLocal+2)];
                double up     = ld.p[idx2D(i, j-1, nxLocal+2)];
                double down   = ld.p[idx2D(i, j+1, nxLocal+2)];
                Ap[idx2D(i, j, nxLocal+2)] = inv_h2 * (4.0 * center - left - right - up - down);
            }
        }
        
        // Compute dot product: p^T * Ap over the interior.
        double denom_local = 0.0;
        for (int j = 1; j <= nyLocal; ++j)
            for (int i = 1; i <= nxLocal; ++i)
                denom_local += ld.p[idx2D(i, j, nxLocal+2)] * Ap[idx2D(i, j, nxLocal+2)];
        double denom_global = 0.0;
        MPI_Allreduce(&denom_local, &denom_global, 1, MPI_DOUBLE, MPI_SUM, comm);
        
        if (std::fabs(denom_global) < 1e-30)
            break;
        
        double alpha = rr_global / denom_global;
        
        // Update x and r.
        double rr_new_local = 0.0;
        for (int j = 1; j <= nyLocal; ++j) {
            for (int i = 1; i <= nxLocal; ++i) {
                ld.x[idx2D(i, j, nxLocal+2)] += alpha * ld.p[idx2D(i, j, nxLocal+2)];
                ld.r[idx2D(i, j, nxLocal+2)] -= alpha * Ap[idx2D(i, j, nxLocal+2)];
                double rv = ld.r[idx2D(i, j, nxLocal+2)];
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
            for (int i = 1; i <= nxLocal; ++i)
                ld.p[idx2D(i, j, nxLocal+2)] = ld.r[idx2D(i, j, nxLocal+2)] + beta * ld.p[idx2D(i, j, nxLocal+2)];
        
        rr_global = rr_new_global;
        current_res = rr_new_sqrt;
    }
    
    MPI_Type_free(&column_type);
    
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
                        int iStart, int iEnd,
                        int jStart, int jEnd,
                        double h,
                        int N,
                        int rank,
                        int size)
{
    int nxLocal = ld.nxLocal;
    int nyLocal = ld.nyLocal;
    for (int jLoc = 1; jLoc <= nyLocal; ++jLoc) {
        int j = jStart + (jLoc - 1); // global interior row index
        double y = (j + 1) * h;
        for (int iLoc = 1; iLoc <= nxLocal; ++iLoc) {
            int i = iStart + (iLoc - 1); // global interior column index
            double x = (i + 1) * h;
            ld.b[idx2D(iLoc, jLoc, nxLocal+2)] = rhs_function(x, y);
            
            // Apply boundary conditions if on a physical boundary.
            double coeff = 1.0 / (h * h);
            if (i == 0)
                ld.b[idx2D(iLoc, jLoc, nxLocal+2)] += coeff * dirichlet_bc(0.0, y);
            if (i == (N - 2))
                ld.b[idx2D(iLoc, jLoc, nxLocal+2)] += coeff * dirichlet_bc(1.0, y);
            if (j == 0)
                ld.b[idx2D(iLoc, jLoc, nxLocal+2)] += coeff * dirichlet_bc(x, 0.0);
            if (j == (N - 2))
                ld.b[idx2D(iLoc, jLoc, nxLocal+2)] += coeff * dirichlet_bc(x, 1.0);
        }
    }
}

//---------------------------------------------------------
// Compute L2 error by gathering the local solution on rank 0.
//---------------------------------------------------------
double compute_l2_error_gather(const LocalData &ld,
                               int iStart, int iEnd,
                               int jStart, int jEnd,
                               double h,
                               int N,
                               MPI_Comm comm,
                               int rank, int size)
{
    // Gather decomposition info on rank 0.
    struct DecompInfo {
        int iStart, iEnd, jStart, jEnd;
        int nxLocal, nyLocal;
    };
    
    DecompInfo localInfo = {iStart, iEnd, jStart, jEnd, ld.nxLocal, ld.nyLocal};
    std::vector<DecompInfo> allDecomp(size);
    MPI_Gather(&localInfo, sizeof(DecompInfo), MPI_BYTE,
               allDecomp.data(), sizeof(DecompInfo), MPI_BYTE, 0, comm);
    
    // Pack local interior solution (exclude ghost cells)
    int localCount = ld.nyLocal * ld.nxLocal;
    std::vector<double> xLocalPacked(localCount);
    {
        int idxPack = 0;
        for (int jLoc = 1; jLoc <= ld.nyLocal; ++jLoc)
            for (int iLoc = 1; iLoc <= ld.nxLocal; ++iLoc)
                xLocalPacked[idxPack++] = ld.x[idx2D(iLoc, jLoc, ld.nxLocal+2)];
    }
    
    // Prepare for gathering.
    std::vector<int> counts(size), displs(size);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            counts[r] = allDecomp[r].nxLocal * allDecomp[r].nyLocal;
            displs[r] = (r == 0) ? 0 : displs[r-1] + counts[r-1];
        }
    }
    
    std::vector<double> xGlobal;
    if (rank == 0)
        xGlobal.resize((N-1)*(N-1));
    
    MPI_Gatherv(xLocalPacked.data(), localCount, MPI_DOUBLE,
                xGlobal.data(), counts.data(), displs.data(),
                MPI_DOUBLE, 0, comm);
    
    double l2_error = 0.0;
    if (rank == 0) {
        // Reconstruct global solution.
        std::vector<double> fullSol((N-1)*(N-1), 0.0);
        for (int r = 0; r < size; ++r) {
            const auto& info = allDecomp[r];
            int offset = displs[r];
            for (int j = info.jStart; j <= info.jEnd; ++j) {
                for (int i = info.iStart; i <= info.iEnd; ++i) {
                    int local_i = i - info.iStart;
                    int local_j = j - info.jStart;
                    fullSol[j * (N-1) + i] = xGlobal[offset + local_j * info.nxLocal + local_i];
                }
            }
        }
        
        // Compute L2 error.
        double sumSq = 0.0;
        double h2 = h * h;
        for (int j = 0; j < (N-1); ++j) {
            double y = (j+1) * h;
            for (int i = 0; i < (N-1); ++i) {
                double x = (i+1) * h;
                double diff = fullSol[j*(N-1)+i] - analytical_solution(x, y);
                sumSq += diff * diff;
            }
        }
        l2_error = std::sqrt(sumSq * h2);
    }
    
    MPI_Bcast(&l2_error, 1, MPI_DOUBLE, 0, comm);
    return l2_error;
}

//---------------------------------------------------------
// Main function with custom optimal 2D process grid calculation
//---------------------------------------------------------
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Compute optimal grid dimensions on rank 0.
    int dims[2] = {0, 0};
    if (rank == 0) {
        int best_i = 1, best_j = size;
        int min_diff = size - 1; // Initialize with worst-case difference.
        for (int i = 1; i <= static_cast<int>(std::sqrt(size)); ++i) {
            if (size % i == 0) {
                int j = size / i;
                int diff = std::abs(i - j);
                if (diff < min_diff) {
                    min_diff = diff;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        dims[0] = best_i;
        dims[1] = best_j;
    }
    // Broadcast dims to all processes.
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Create a 2D Cartesian communicator using the optimal grid.
    int periods[2] = {0, 0}; // Non-periodic boundaries.
    int reorder = 1;         // Allow reordering for optimization.
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, reorder, &cart_comm);
    
    // Get our coordinates in the Cartesian grid.
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    
    // Find our neighbors.
    int rankLeft, rankRight, rankAbove, rankBelow;
    MPI_Cart_shift(cart_comm, 0, 1, &rankLeft, &rankRight);
    MPI_Cart_shift(cart_comm, 1, 1, &rankAbove, &rankBelow);
    
    // Read grid size N from the command line (default 100).
    int N = 100;
    if (argc > 1)
        N = std::stoi(argv[1]);
    
    // Total interior points: N-1 in each direction.
    int nxGlobal = N - 1;
    int nyGlobal = N - 1;
    
    // Decompose the domain in both x and y directions.
    int nxLocal = nxGlobal / dims[0];
    int nyLocal = nyGlobal / dims[1];
    int remX = nxGlobal % dims[0];
    int remY = nyGlobal % dims[1];
    
    if (coords[0] < remX) nxLocal++;
    if (coords[1] < remY) nyLocal++;
    
    // Calculate starting indices.
    int iStart = 0, jStart = 0;
    for (int i = 0; i < coords[0]; ++i) {
        int add = (i < remX) ? 1 : 0;
        iStart += (nxGlobal / dims[0]) + add;
    }
    for (int j = 0; j < coords[1]; ++j) {
        int add = (j < remY) ? 1 : 0;
        jStart += (nyGlobal / dims[1]) + add;
    }
    int iEnd = iStart + nxLocal - 1;
    int jEnd = jStart + nyLocal - 1;
    
    double h = 1.0 / double(N);
    
    // Allocate local data and assemble the local RHS.
    LocalData ld(nxLocal, nyLocal);
    assemble_local_rhs(ld, iStart, iEnd, jStart, jEnd, h, N, rank, size);
    MPI_Barrier(cart_comm);
    
    // Run the Conjugate Gradient solver.
    double tol = 1e-12;
    size_t maxIters = N;
    auto t0 = std::chrono::high_resolution_clock::now();
    solutionInfo sol = distributed_CG(ld, h, tol, maxIters,
                                      rankLeft, rankRight, rankAbove, rankBelow, cart_comm);
    auto t1 = std::chrono::high_resolution_clock::now();
    double localTime = std::chrono::duration<double>(t1 - t0).count();
    
    double totalTime = 0.0;
    MPI_Reduce(&localTime, &totalTime, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    
    // Compute the L2 error.
    double l2Error = compute_l2_error_gather(ld, iStart, iEnd, jStart, jEnd,
                                               h, N, cart_comm, rank, size);
    
    // Print results on rank 0.
    if (rank == 0) {
        std::cout << "=========================================\n";
        std::cout << "Poisson 2D (5-pt) - 2D Domain Decomposition (Optimized with Custom Grid)\n";
        std::cout << "N = " << N << "  => interior " << (N - 1) << "x" << (N - 1) << "\n"
                  << "MPI ranks:     " << size << " (" << dims[0] << "x" << dims[1] << ")\n"
                  << "Iterations:    " << sol.iterations << "\n"
                  << std::fixed << std::setprecision(8)
                  << "L2 Error:      " << l2Error << "\n"
                  << "Time (max):    " << totalTime << " sec\n";
        std::cout << "Initial Res:   " << sol.initial_residuum
                  << ", Final Res: " << sol.final_residuum << "\n";
        std::cout << "=========================================\n";
    }
    
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
