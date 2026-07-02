#ifndef COORDINATOR_H
#define COORDINATOR_H

#include <mpi.h>

// Define os filtros disponíveis para processamento dos frames.
enum FilterType {
    FILTER_GAUSSIAN = 0,
    FILTER_SOBEL = 1,
    FILTER_SHARPEN = 2,
    FILTER_EMBOSS = 3
};

// Tags usadas pelo MPI para diferenciar o tipo de mensagem enviada.
enum MessageTag {
    TAG_TASK_META = 10,      // Metadados da tarefa enviada ao worker.
    TAG_TASK_DATA = 11,      // Dados brutos do frame enviado ao worker.
    TAG_RESULT_META = 12,    // Metadados do frame processado retornado.
    TAG_RESULT_DATA = 13,    // Dados brutos do frame processado.
    TAG_STOP = 14            // Sinal para encerrar o worker.
};

// Define as posições dos dados dentro do vetor de metadados enviado via MPI.
enum MetaField {
    META_FRAME_ID = 0,
    META_ROWS = 1,
    META_COLS = 2,
    META_CHANNELS = 3,
    META_FILTER = 4,
    META_BYTES = 5,
    META_COUNT = 6
};

#ifdef __cplusplus
extern "C" {
#endif

// Funções compartilhadas entre os arquivos do projeto.
int parse_filter(const char *name);
const char *filter_name(int filter);
int run_coordinator(int argc, char **argv, int world_size);

#ifdef __cplusplus
}
#endif

#endif