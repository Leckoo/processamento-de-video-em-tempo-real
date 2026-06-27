#include "coordinator.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

static bool has_display_flag(int argc, char **argv) {
    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--display") == 0) {
            return true;
        }
    }
    return false;
}

int parse_filter(const char *name) {
    if (name == nullptr) {
        return -1;
    }
    if (std::strcmp(name, "gaussian") == 0) {
        return FILTER_GAUSSIAN;
    }
    if (std::strcmp(name, "sobel") == 0) {
        return FILTER_SOBEL;
    }
    if (std::strcmp(name, "sharpen") == 0) {
        return FILTER_SHARPEN;
    }
    if (std::strcmp(name, "emboss") == 0) {
        return FILTER_EMBOSS;
    }
    return -1;
}

const char *filter_name(int filter) {
    switch (filter) {
        case FILTER_GAUSSIAN:
            return "gaussian";
        case FILTER_SOBEL:
            return "sobel";
        case FILTER_SHARPEN:
            return "sharpen";
        case FILTER_EMBOSS:
            return "emboss";
        default:
            return "desconhecido";
    }
}

static void print_usage(const char *program) {
    std::fprintf(stderr,
                 "Uso: mpirun -np 4 %s <entrada.mp4|avi> <saida.mp4|avi> <filtro> [--display]\n"
                 "Filtros: gaussian, sobel, sharpen, emboss\n",
                 program);
}

static void stop_worker(int worker) {
    int meta[META_COUNT] = {0};
    MPI_Send(meta, META_COUNT, MPI_INT, worker, TAG_STOP, MPI_COMM_WORLD);
    std::printf("[coordenador] sinal de parada enviado ao worker %d\n", worker);
}

static bool send_next_frame(cv::VideoCapture &capture,
                            int worker,
                            int &next_frame_id,
                            int filter) {
    cv::Mat frame;
    if (!capture.read(frame)) {
        stop_worker(worker);
        return false;
    }

    if (frame.empty()) {
        stop_worker(worker);
        return false;
    }

    if (frame.channels() != 3) {
        cv::Mat converted;
        if (frame.channels() == 1) {
            cv::cvtColor(frame, converted, cv::COLOR_GRAY2BGR);
        } else {
            cv::cvtColor(frame, converted, cv::COLOR_BGRA2BGR);
        }
        frame = converted;
    }

    if (!frame.isContinuous()) {
        frame = frame.clone();
    }

    int bytes = static_cast<int>(frame.total() * frame.elemSize());
    int meta[META_COUNT] = {
        next_frame_id,
        frame.rows,
        frame.cols,
        frame.channels(),
        filter,
        bytes
    };

    MPI_Send(meta, META_COUNT, MPI_INT, worker, TAG_TASK_META, MPI_COMM_WORLD);
    MPI_Send(frame.data, bytes, MPI_UNSIGNED_CHAR, worker, TAG_TASK_DATA, MPI_COMM_WORLD);

    std::printf("[coordenador] frame %d enviado ao worker %d (%dx%d, %d bytes)\n",
                next_frame_id, worker, frame.cols, frame.rows, bytes);

    ++next_frame_id;
    return true;
}

static int choose_fourcc(const std::string &output_path, double input_fourcc) {
    if (input_fourcc > 0.0) {
        return static_cast<int>(input_fourcc);
    }

    if (output_path.size() >= 4) {
        std::string ext = output_path.substr(output_path.size() - 4);
        if (ext == ".avi") {
            return cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        }
    }
    return cv::VideoWriter::fourcc('m', 'p', '4', 'v');
}

int run_coordinator(int argc, char **argv, int world_size) {
    if (argc < 4) {
        print_usage(argv[0]);
        for (int worker = 1; worker < world_size; ++worker) {
            stop_worker(worker);
        }
        return 1;
    }

    if (world_size < 2) {
        std::fprintf(stderr, "Erro: execute com pelo menos 2 processos MPI (1 coordenador + 1 worker).\n");
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];
    int filter = parse_filter(argv[3]);
    bool display = has_display_flag(argc, argv);

    if (filter < 0) {
        std::fprintf(stderr, "Filtro invalido: %s\n", argv[3]);
        print_usage(argv[0]);
        for (int worker = 1; worker < world_size; ++worker) {
            stop_worker(worker);
        }
        return 1;
    }

    cv::VideoCapture capture(input_path);
    if (!capture.isOpened()) {
        std::fprintf(stderr, "Erro: nao foi possivel abrir o video de entrada: %s\n", input_path.c_str());
        for (int worker = 1; worker < world_size; ++worker) {
            stop_worker(worker);
        }
        return 1;
    }

    int width = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = capture.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) {
        fps = 30.0;
    }

    int fourcc = choose_fourcc(output_path, capture.get(cv::CAP_PROP_FOURCC));
    cv::VideoWriter writer(output_path, fourcc, fps, cv::Size(width, height), true);
    if (!writer.isOpened()) {
        fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        writer.open(output_path, fourcc, fps, cv::Size(width, height), true);
    }
    if (!writer.isOpened()) {
        std::fprintf(stderr, "Erro: nao foi possivel criar o video de saida: %s\n", output_path.c_str());
        for (int worker = 1; worker < world_size; ++worker) {
            stop_worker(worker);
        }
        return 1;
    }

    std::printf("[coordenador] iniciado com %d workers\n", world_size - 1);
    std::printf("[coordenador] entrada=%s saida=%s filtro=%s fps=%.2f tamanho=%dx%d\n",
                input_path.c_str(), output_path.c_str(), filter_name(filter), fps, width, height);

    int next_frame_id = 0;
    int next_frame_to_write = 0;
    int active_tasks = 0;
    std::map<int, cv::Mat> pending_frames;

    for (int worker = 1; worker < world_size; ++worker) {
        if (send_next_frame(capture, worker, next_frame_id, filter)) {
            ++active_tasks;
        }
    }

    while (active_tasks > 0) {
        int meta[META_COUNT] = {0};
        MPI_Status status;
        MPI_Recv(meta, META_COUNT, MPI_INT, MPI_ANY_SOURCE, TAG_RESULT_META, MPI_COMM_WORLD, &status);

        int worker = status.MPI_SOURCE;
        int frame_id = meta[META_FRAME_ID];
        int rows = meta[META_ROWS];
        int cols = meta[META_COLS];
        int channels = meta[META_CHANNELS];
        int bytes = meta[META_BYTES];

        std::vector<unsigned char> buffer(bytes);
        MPI_Recv(buffer.data(), bytes, MPI_UNSIGNED_CHAR, worker, TAG_RESULT_DATA, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        cv::Mat frame(rows, cols, CV_8UC(channels), buffer.data());
        pending_frames[frame_id] = frame.clone();
        --active_tasks;

        std::printf("[coordenador] frame %d recebido do worker %d\n", frame_id, worker);

        while (pending_frames.count(next_frame_to_write) > 0) {
            cv::Mat ready = pending_frames[next_frame_to_write];
            writer.write(ready);
            if (display) {
                cv::imshow("Video processado", ready);
                if (cv::waitKey(1) == 27) {
                    display = false;
                }
            }
            pending_frames.erase(next_frame_to_write);
            ++next_frame_to_write;
        }

        if (send_next_frame(capture, worker, next_frame_id, filter)) {
            ++active_tasks;
        }
    }

    writer.release();
    capture.release();
    if (display) {
        cv::destroyAllWindows();
    }

    std::printf("[coordenador] processamento concluido: %d frames gravados em %s\n",
                next_frame_to_write, output_path.c_str());
    return 0;
}
