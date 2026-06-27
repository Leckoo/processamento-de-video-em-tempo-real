# Relatorio - Processamento de Video em Tempo Real

## Objetivo

O sistema implementa um processador distribuido de video em tempo real usando MPI para distribuir frames entre processos e OpenMP para paralelizar o processamento local dos pixels em cada worker. O projeto e hibrido: apenas o modulo coordenador usa C++ por causa da API do OpenCV, enquanto o worker e os filtros foram implementados em C.

## Arquitetura

O processo MPI de `rank 0` atua como coordenador. Ele abre o video de entrada com OpenCV, le os frames em sequencia e envia cada frame para um worker disponivel. Os processos de `rank >= 1` atuam como workers escritos em C.

Quando um worker termina o processamento de um frame, ele envia o resultado de volta ao coordenador. O coordenador recebe o frame processado, armazena temporariamente se necessario e grava os frames no arquivo de saida respeitando a ordem original.

Essa estrategia evita que workers fiquem parados: assim que um worker devolve um frame, o coordenador envia o proximo frame disponivel.

## Uso de MPI

MPI e usado para comunicacao entre coordenador e workers:

- envio de metadados do frame;
- envio dos bytes do frame;
- retorno dos metadados processados;
- retorno dos bytes processados;
- sinal de parada ao final do video.

Os frames podem retornar fora de ordem, pois workers diferentes podem terminar em tempos diferentes. O coordenador recompõe a sequencia usando o identificador numerico de cada frame.

## Uso de OpenMP

Cada worker aplica o filtro percorrendo diretamente os pixels do frame. A diretiva `#pragma omp parallel for` divide as linhas do frame entre multiplas threads OpenMP.

Os filtros foram implementados manualmente, sem usar funcoes prontas de processamento do OpenCV.

## Filtros Implementados

- `gaussian`: suavizacao com kernel 3x3.
- `sobel`: deteccao de bordas usando gradientes horizontal e vertical.
- `sharpen`: aumento de nitidez com kernel 3x3.
- `emboss`: efeito de relevo com kernel 3x3 e bias.

## Execucao

Compilacao:

```bash
make
```

Execucao:

```bash
mpirun -np 4 ./video_processor examples_videos/input.mp4 output.mp4 sobel
```

Tambem e possivel exibir os frames processados durante a execucao:

```bash
mpirun -np 4 ./video_processor examples_videos/input.mp4 output.mp4 sharpen --display
```

## Logs

O programa imprime logs indicando:

- inicio do coordenador;
- inicio dos workers;
- envio de frames;
- recebimento de frames processados;
- filtro aplicado;
- quantidade maxima de threads OpenMP usada pelo worker;
- finalizacao dos workers;
- caminho do video final.

## Conclusao

O sistema demonstra o uso conjunto de MPI e OpenMP. MPI distribui os frames entre processos, enquanto OpenMP paraleliza o processamento interno de cada frame. OpenCV fica restrito ao coordenador, para leitura, escrita e exibicao de video.
