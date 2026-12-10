#ifndef DIST_BENCH_BRIDGE_H
#define DIST_BENCH_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double dist_bench_gsl_primitive(int prim_index, int count, uint64_t seed);
double dist_bench_gsl_dist(int dist_index, int count, uint64_t seed);
double dist_bench_boost_special_batch(
    int fn_index,
    const double *a,
    const double *b,
    const double *c,
    double *out,
    int count,
    int reps
);

#ifdef __cplusplus
}
#endif

#endif /* DIST_BENCH_BRIDGE_H */
