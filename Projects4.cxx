#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>
#include <omp.h>

// Poisson problem parameters
const double tol = 1e-6;

// Exact solution u(x, y) = sin(pi x) * cos(pi y)
double exact_solution(double x, double y) {
    return std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Right-hand side function
double fRHS(double x, double y) {
    return 2.0 * M_PI * M_PI * std::sin(M_PI * x) * std::cos(M_PI * y);
}

// Dirichlet boundary condition
double boundaryCondition(double x, double y) {
    return exact_solution(x, y);
}

// Compute L2 norm
double computeL2Norm(const std::vector<double>& exact,
                      const std::vector<double>& approx,
                      size_t N)
{
    double norm = 0.0, local_sum = 0.0;
    for (size_t i = 0; i < N * N; ++i) {
        double diff = exact[i] - approx[i];
        local_sum += diff * diff;
    }
    MPI_Allreduce(&local_sum, &norm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(norm);
}

// Main function
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    double start_time = MPI_Wtime();

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Grid size (Nx × Ny)
    const int Nx = (argc > 1) ? std::atoi(argv[1]) : 300;
    const int Ny = (argc > 2) ? std::atoi(argv[2]) : 500;

    // Define 2D Process Topology
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int Px = dims[0], Py = dims[1];

    if (rank == 0) {
        std::cout << "2D Poisson Solver with Optimizations\n";
        std::cout << "Grid Size: " << Nx << " × " << Ny << "\n";
        std::cout << "MPI Processes: " << size << " (" << Px << " × " << Py << ")\n";
    }

    // Create 2D Cartesian Topology
    int periods[2] = {0, 0};  // No periodic boundaries
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    // Get Cartesian coordinates
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int row = coords[0], col = coords[1];

    // Find neighbors
    int top_neigh, bottom_neigh, left_neigh, right_neigh;
    MPI_Cart_shift(cart_comm, 0, 1, &top_neigh, &bottom_neigh);
    MPI_Cart_shift(cart_comm, 1, 1, &left_neigh, &right_neigh);

    // Compute subgrid dimensions (Load Balancing)
    int local_Nx_start = (row * Nx) / Px;
    int local_Nx_end = ((row + 1) * Nx) / Px;
    int local_Nx = local_Nx_end - local_Nx_start;

    int local_Ny_start = (col * Ny) / Py;
    int local_Ny_end = ((col + 1) * Ny) / Py;
    int local_Ny = local_Ny_end - local_Ny_start;

    // Allocate storage
    std::vector<double> u(local_Nx * local_Ny, 0.0);
    std::vector<double> rhs(local_Nx * local_Ny, 0.0);
    std::vector<double> halo_top(local_Ny, 0.0), halo_bottom(local_Ny, 0.0);
    std::vector<double> halo_left(local_Nx, 0.0), halo_right(local_Nx, 0.0);

    // Fill RHS
    double h = 1.0 / (Nx + 1);
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < local_Nx; ++i) {
        for (int j = 0; j < local_Ny; ++j) {
            double x = (col * (Ny / Py) + j + 1) * h;
            double y = (row * (Nx / Px) + i + 1) * h;
            rhs[i * local_Ny + j] = fRHS(x, y) * h * h;
        }
    }

    // Communication Buffers
    MPI_Request requests[8];
    int request_count = 0;

    // Halo Exchange - Non-Blocking Point-to-Point
    if (top_neigh != MPI_PROC_NULL) {
        MPI_Irecv(halo_top.data(), local_Ny, MPI_DOUBLE, top_neigh, 0, cart_comm, &requests[request_count++]);
        MPI_Isend(&u[0], local_Ny, MPI_DOUBLE, top_neigh, 1, cart_comm, &requests[request_count++]);
    }
    if (bottom_neigh != MPI_PROC_NULL) {
        MPI_Irecv(halo_bottom.data(), local_Ny, MPI_DOUBLE, bottom_neigh, 1, cart_comm, &requests[request_count++]);
        MPI_Isend(&u[(local_Nx - 1) * local_Ny], local_Ny, MPI_DOUBLE, bottom_neigh, 0, cart_comm, &requests[request_count++]);
    }

    // Left-Right Communication (Manual Packing)
    std::vector<double> send_left(local_Nx), recv_left(local_Nx);
    std::vector<double> send_right(local_Nx), recv_right(local_Nx);
    for (int i = 0; i < local_Nx; ++i) {
        send_left[i] = u[i * local_Ny];
        send_right[i] = u[i * local_Ny + local_Ny - 1];
    }
    if (left_neigh != MPI_PROC_NULL) {
        MPI_Irecv(recv_left.data(), local_Nx, MPI_DOUBLE, left_neigh, 2, cart_comm, &requests[request_count++]);
        MPI_Isend(send_left.data(), local_Nx, MPI_DOUBLE, left_neigh, 3, cart_comm, &requests[request_count++]);
    }
    if (right_neigh != MPI_PROC_NULL) {
        MPI_Irecv(recv_right.data(), local_Nx, MPI_DOUBLE, right_neigh, 3, cart_comm, &requests[request_count++]);
        MPI_Isend(send_right.data(), local_Nx, MPI_DOUBLE, right_neigh, 2, cart_comm, &requests[request_count++]);
    }

    MPI_Waitall(request_count, requests, MPI_STATUSES_IGNORE);

    // Matrix-Free SpMV with OpenMP
    std::vector<double> u_new = u;
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < local_Nx - 1; ++i) {
        for (int j = 1; j < local_Ny - 1; ++j) {
            u_new[i * local_Ny + j] = 0.25 * (u[(i - 1) * local_Ny + j] +
                                              u[(i + 1) * local_Ny + j] +
                                              u[i * local_Ny + (j - 1)] +
                                              u[i * local_Ny + (j + 1)]);
        }
    }

    double end_time = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Execution Time: " << end_time - start_time << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}
