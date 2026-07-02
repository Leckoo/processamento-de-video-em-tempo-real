#include <mpi.h>

#include "coordinator.h"
#include "worker.h"

int main(int argc, char *argv[]) {
    // Inicializa o ambiente MPI para permitir a comunicação entre os processos.
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    // Obtém o identificador do processo atual e a quantidade total de processos.
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int exit_code = 0;

    // O processo de rank 0 atua como coordenador; os demais atuam como workers.
    if (rank == 0) {
        exit_code = run_coordinator(argc, argv, size);
    } else {
        run_worker(rank);
    }

    // Finaliza o ambiente MPI antes de encerrar o programa.
    MPI_Finalize();

    return exit_code;
}