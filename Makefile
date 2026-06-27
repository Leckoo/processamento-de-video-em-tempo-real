CC=mpicc
CXX=mpic++
CFLAGS=-fopenmp -Wall -Wextra -O2
CXXFLAGS=-std=c++17 -fopenmp -Wall -Wextra -O2 -DOMPI_SKIP_MPICXX
OPENCV_CFLAGS=$(shell pkg-config --cflags opencv4)
OPENCV_LIBS=$(shell pkg-config --libs opencv4)
OBJ=src/main.o src/coordinator.o src/worker.o
OUT=video_processor

all: $(OUT)

$(OUT): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $(OUT) $(OPENCV_LIBS)

src/main.o: src/main.c src/coordinator.h src/worker.h
	$(CC) $(CFLAGS) -c src/main.c -o src/main.o

src/worker.o: src/worker.c src/worker.h src/coordinator.h
	$(CC) $(CFLAGS) -c src/worker.c -o src/worker.o

src/coordinator.o: src/coordinator.cpp src/coordinator.h
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -c src/coordinator.cpp -o src/coordinator.o

run:
	mpirun -np 4 ./$(OUT) examples_videos/input.mp4 output.mp4 sobel

clean:
	rm -f $(OUT) $(OBJ)
