#include "worker.h"

#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "coordinator.h"

// Garante que um valor calculado fique dentro do intervalo válido de um pixel: 0 a 255.
static unsigned char clamp_to_byte(int value) {
    if (value < 0) {
        return 0;
    }
    if (value > 255) {
        return 255;
    }
    return (unsigned char)value;
}

// Calcula a posição de um pixel específico dentro do vetor linear da imagem.
static int pixel_index(int row, int col, int channel, int cols, int channels) {
    return ((row * cols) + col) * channels + channel;
}

// Copia as bordas da imagem original para a imagem de saída.
static void copy_border(const unsigned char *src,
                        unsigned char *dst,
                        int rows,
                        int cols,
                        int channels) {
    int row;
    int col;
    int ch;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (col = 0; col < cols; ++col) {
        for (ch = 0; ch < channels; ++ch) {
            dst[pixel_index(0, col, ch, cols, channels)] =
                src[pixel_index(0, col, ch, cols, channels)];
            dst[pixel_index(rows - 1, col, ch, cols, channels)] =
                src[pixel_index(rows - 1, col, ch, cols, channels)];
        }
    }

    for (row = 0; row < rows; ++row) {
        for (ch = 0; ch < channels; ++ch) {
            dst[pixel_index(row, 0, ch, cols, channels)] =
                src[pixel_index(row, 0, ch, cols, channels)];
            dst[pixel_index(row, cols - 1, ch, cols, channels)] =
                src[pixel_index(row, cols - 1, ch, cols, channels)];
        }
    }
}

// Aplica uma convolução 3x3 genérica, usada por filtros como gaussian, sharpen e emboss.
static void apply_3x3_kernel(const unsigned char *src,
                             unsigned char *dst,
                             int rows,
                             int cols,
                             int channels,
                             const int kernel[3][3],
                             int divisor,
                             int bias,
                             int bytes) {
    int row;

    memcpy(dst, src, (size_t)bytes);
    if (rows < 3 || cols < 3) {
        return;
    }

    // Paraleliza o processamento das linhas internas do frame com OpenMP.
    #pragma omp parallel for schedule(static)
    for (row = 1; row < rows - 1; ++row) {
        int col;
        for (col = 1; col < cols - 1; ++col) {
            int ch;
            for (ch = 0; ch < channels; ++ch) {
                int sum = 0;
                int kr;

                for (kr = -1; kr <= 1; ++kr) {
                    int kc;
                    for (kc = -1; kc <= 1; ++kc) {
                        int value = src[pixel_index(row + kr, col + kc, ch, cols, channels)];
                        sum += value * kernel[kr + 1][kc + 1];
                    }
                }

                if (divisor != 0) {
                    sum /= divisor;
                }
                dst[pixel_index(row, col, ch, cols, channels)] = clamp_to_byte(sum + bias);
            }
        }
    }

    copy_border(src, dst, rows, cols, channels);
}

// Aplica o filtro Gaussian, suavizando a imagem por meio de um kernel de desfoque.
static void apply_gaussian(const unsigned char *src,
                           unsigned char *dst,
                           int rows,
                           int cols,
                           int channels,
                           int bytes) {
    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };
    apply_3x3_kernel(src, dst, rows, cols, channels, kernel, 16, 0, bytes);
}

// Aplica o filtro Sharpen, aumentando o contraste entre pixels vizinhos para realçar detalhes.
static void apply_sharpen(const unsigned char *src,
                          unsigned char *dst,
                          int rows,
                          int cols,
                          int channels,
                          int bytes) {
    const int kernel[3][3] = {
        {0, -1, 0},
        {-1, 5, -1},
        {0, -1, 0}
    };
    apply_3x3_kernel(src, dst, rows, cols, channels, kernel, 1, 0, bytes);
}

// Aplica o filtro Emboss, criando um efeito de relevo na imagem.
static void apply_emboss(const unsigned char *src,
                         unsigned char *dst,
                         int rows,
                         int cols,
                         int channels,
                         int bytes) {
    const int kernel[3][3] = {
        {-2, -1, 0},
        {-1, 1, 1},
        {0, 1, 2}
    };
    apply_3x3_kernel(src, dst, rows, cols, channels, kernel, 1, 128, bytes);
}

// Aplica o filtro Sobel para detectar e destacar bordas usando gradientes horizontal e vertical.
static void apply_sobel(const unsigned char *src,
                        unsigned char *dst,
                        int rows,
                        int cols,
                        int channels,
                        int bytes) {
    int row;
    const int gx[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    const int gy[3][3] = {
        {-1, -2, -1},
        {0, 0, 0},
        {1, 2, 1}
    };

    memcpy(dst, src, (size_t)bytes);
    if (rows < 3 || cols < 3) {
        return;
    }

    // Paraleliza o cálculo das bordas nas linhas internas da imagem.
    #pragma omp parallel for schedule(static)
    for (row = 1; row < rows - 1; ++row) {
        int col;
        for (col = 1; col < cols - 1; ++col) {
            int gray_x = 0;
            int gray_y = 0;
            int kr;
            int magnitude;
            int ch;

            for (kr = -1; kr <= 1; ++kr) {
                int kc;
                for (kc = -1; kc <= 1; ++kc) {
                    int base = pixel_index(row + kr, col + kc, 0, cols, channels);
                    int blue = src[base];
                    int green = channels > 1 ? src[base + 1] : blue;
                    int red = channels > 2 ? src[base + 2] : blue;
                    int gray = (red * 299 + green * 587 + blue * 114) / 1000;
                    gray_x += gray * gx[kr + 1][kc + 1];
                    gray_y += gray * gy[kr + 1][kc + 1];
                }
            }

            magnitude = abs(gray_x) + abs(gray_y);
            if (magnitude > 255) {
                magnitude = 255;
            }

            for (ch = 0; ch < channels; ++ch) {
                dst[pixel_index(row, col, ch, cols, channels)] = (unsigned char)magnitude;
            }
        }
    }

    copy_border(src, dst, rows, cols, channels);
}

// Seleciona e aplica o filtro solicitado ao frame recebido pelo worker.
static void apply_filter(unsigned char *frame,
                         int rows,
                         int cols,
                         int channels,
                         int filter,
                         int bytes) {
    unsigned char *output = (unsigned char *)malloc((size_t)bytes);

    if (output == NULL) {
        fprintf(stderr, "Erro: memoria insuficiente para processar frame\n");
        return;
    }

    switch (filter) {
        case FILTER_GAUSSIAN:
            apply_gaussian(frame, output, rows, cols, channels, bytes);
            break;
        case FILTER_SOBEL:
            apply_sobel(frame, output, rows, cols, channels, bytes);
            break;
        case FILTER_SHARPEN:
            apply_sharpen(frame, output, rows, cols, channels, bytes);
            break;
        case FILTER_EMBOSS:
            apply_emboss(frame, output, rows, cols, channels, bytes);
            break;
        default:
            memcpy(output, frame, (size_t)bytes);
            break;
    }

    memcpy(frame, output, (size_t)bytes);
    free(output);
}

// Executa o loop principal do worker: recebe frames do coordenador, processa e devolve o resultado.
void run_worker(int rank) {
    printf("[worker %d] iniciado\n", rank);

    while (1) {
        int meta[META_COUNT] = {0};
        MPI_Status status;
        int frame_id;
        int rows;
        int cols;
        int channels;
        int filter;
        int bytes;
        int max_threads;
        unsigned char *frame;

        // Recebe os metadados enviados pelo coordenador.
        MPI_Recv(meta, META_COUNT, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

        if (status.MPI_TAG == TAG_STOP) {
            printf("[worker %d] finalizado\n", rank);
            break;
        }

        frame_id = meta[META_FRAME_ID];
        rows = meta[META_ROWS];
        cols = meta[META_COLS];
        channels = meta[META_CHANNELS];
        filter = meta[META_FILTER];
        bytes = meta[META_BYTES];

        frame = (unsigned char *)malloc((size_t)bytes);
        if (frame == NULL) {
            fprintf(stderr, "[worker %d] erro: memoria insuficiente para receber frame %d\n",
                    rank, frame_id);
            MPI_Abort(MPI_COMM_WORLD, 2);
        }

        MPI_Recv(frame, bytes, MPI_UNSIGNED_CHAR, 0, TAG_TASK_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        max_threads = omp_get_max_threads();
        printf("[worker %d] processando frame %d com filtro %s usando ate %d threads OpenMP\n",
               rank, frame_id, filter_name(filter), max_threads);

        apply_filter(frame, rows, cols, channels, filter, bytes);

        // Envia de volta ao coordenador os metadados e o frame já processado.
        MPI_Send(meta, META_COUNT, MPI_INT, 0, TAG_RESULT_META, MPI_COMM_WORLD);
        MPI_Send(frame, bytes, MPI_UNSIGNED_CHAR, 0, TAG_RESULT_DATA, MPI_COMM_WORLD);

        free(frame);
    }
}