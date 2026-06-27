# Processamento de Video em Tempo Real

Projeto hibrido com C, C++, MPI, OpenMP e OpenCV para processamento distribuido de frames.

## Arquitetura

- O processo MPI `rank 0` e o coordenador, implementado em C++ porque usa OpenCV.
- Os processos `rank >= 1` sao workers, implementados em C puro.
- O coordenador le frames com OpenCV, envia cada frame para um worker disponivel e recebe o frame processado via MPI.
- Quando um worker termina, o coordenador envia outro frame imediatamente.
- O worker aplica o filtro manualmente, percorrendo pixels com OpenMP.
- O coordenador grava os frames processados na ordem correta no video de saida.

## Compilacao

```bash
make
```

Dependencias esperadas:

- Open MPI
- OpenMP
- OpenCV 4

## Execucao

```bash
mpirun -np 4 ./video_processor entrada.mp4 saida.mp4 sobel
```

Formato:

```bash
./video_processor <entrada.mp4|avi> <saida.mp4|avi> <filtro> [--display]
```

Filtros disponiveis:

- `gaussian`
- `sobel`
- `sharpen`
- `emboss`

Exemplo com exibicao:

```bash
mpirun -np 4 ./video_processor examples_videos/input.mp4 output.mp4 sharpen --display
```

## Observacoes

OpenCV e usado apenas no coordenador, para leitura, escrita e exibicao de video. O restante do fluxo principal fica em C, e os filtros sao implementados manualmente, sem chamadas prontas de processamento de imagem do OpenCV.
