#ifndef COORDINATOR_H
#define COORDINATOR_H

#include <mpi.h>

enum FilterType {
    FILTER_GAUSSIAN = 0,
    FILTER_SOBEL = 1,
    FILTER_SHARPEN = 2,
    FILTER_EMBOSS = 3
};

enum MessageTag {
    TAG_TASK_META = 10,
    TAG_TASK_DATA = 11,
    TAG_RESULT_META = 12,
    TAG_RESULT_DATA = 13,
    TAG_STOP = 14
};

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

int parse_filter(const char *name);
const char *filter_name(int filter);
int run_coordinator(int argc, char **argv, int world_size);

#ifdef __cplusplus
}
#endif

#endif
