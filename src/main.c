#include <mpi.h>

#include "coordinator.h"
#include "worker.h"

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int exit_code = 0;
    if (rank == 0) {
        exit_code = run_coordinator(argc, argv, size);
    } else {
        run_worker(rank);
    }

    MPI_Finalize();
    return exit_code;
}
