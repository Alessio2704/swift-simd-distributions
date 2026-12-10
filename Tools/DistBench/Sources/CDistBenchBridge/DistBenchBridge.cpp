#include "DistBenchBridge.h"

#include <boost/math/distributions/binomial.hpp>
#include <boost/math/distributions/negative_binomial.hpp>
#include <boost/math/distributions/poisson.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/erf.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <cmath>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_rng.h>
#include <limits>

namespace {

using bench_policy = boost::math::policies::policy<
    boost::math::policies::domain_error<boost::math::policies::ignore_error>,
    boost::math::policies::pole_error<boost::math::policies::ignore_error>,
    boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::underflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::denorm_error<boost::math::policies::ignore_error>,
    boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
    boost::math::policies::discrete_quantile<boost::math::policies::integer_round_up>>;

using boost_student_t = boost::math::students_t_distribution<double, bench_policy>;
using boost_poisson = boost::math::poisson_distribution<double, bench_policy>;
using boost_binomial = boost::math::binomial_distribution<double, bench_policy>;
using boost_neg_binomial = boost::math::negative_binomial_distribution<double, bench_policy>;

inline double gsl_triangular(gsl_rng *r, double a, double c, double b) {
    double u = gsl_rng_uniform(r);
    double fc = (c - a) / (b - a);
    if (u < fc) {
        return a + std::sqrt(u * (b - a) * (c - a));
    }
    return b - std::sqrt((1.0 - u) * (b - a) * (b - c));
}

inline double eval_boost_special(int fn_index, double a, double b, double c) {
    constexpr double kInvSqrt2 = 0.7071067811865475244;
    constexpr double kSqrt2 = 1.4142135623730950488;
    try {
        switch (fn_index) {
            case 0:  // normalCDF
                return 0.5 * boost::math::erfc(-a * kInvSqrt2, bench_policy());
            case 1:  // studentTCDF
                return boost::math::cdf(boost_student_t(b), a);
            case 2:  // regularizedLowerGamma
                return boost::math::gamma_p(b, a, bench_policy());
            case 3:  // regularizedIncompleteBeta
                return boost::math::ibeta(b, c, a, bench_policy());
            case 4:  // standardNormalInvCDF
                if (a <= 0.5) {
                    return -kSqrt2 * boost::math::erfc_inv(2.0 * a, bench_policy());
                }
                return kSqrt2 * boost::math::erfc_inv(2.0 * (1.0 - a), bench_policy());
            case 5:  // gammaInvCDF
                return boost::math::gamma_p_inv(b, a, bench_policy());
            case 6:  // betaInvCDF
                return boost::math::ibeta_inv(b, c, a, bench_policy());
            case 7:  // poissonInvCDF
                return boost::math::quantile(boost_poisson(b), a);
            case 8:  // binomialInvCDF
                return boost::math::quantile(boost_binomial(b, c), a);
            case 9:  // negBinomialInvCDF
                return boost::math::quantile(boost_neg_binomial(b, c), a);
            case 10:  // regularizedUpperGamma
                return boost::math::gamma_q(b, a, bench_policy());
            default:
                return std::numeric_limits<double>::quiet_NaN();
        }
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

}  // namespace

extern "C" {

double dist_bench_gsl_primitive(int prim_index, int count, uint64_t seed) {
    gsl_rng *r = gsl_rng_alloc(gsl_rng_taus2);
    gsl_rng_set(r, static_cast<unsigned long>(seed));
    double sum = 0.0;
    switch (prim_index) {
        case 0:  // uniform01
            for (int i = 0; i < count; ++i) sum += gsl_rng_uniform(r);
            break;
        case 1:  // standardNormal
            for (int i = 0; i < count; ++i) sum += gsl_ran_gaussian_ziggurat(r, 1.0);
            break;
        case 2:  // standardGamma (shape=3.0)
            for (int i = 0; i < count; ++i) sum += gsl_ran_gamma(r, 3.0, 1.0);
            break;
        case 3:  // poisson (rate=4.5)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_poisson(r, 4.5));
            break;
        case 4:  // binomial (trials=20, p=0.35)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_binomial(r, 0.35, 20));
            break;
        default:
            break;
    }
    gsl_rng_free(r);
    return sum;
}

double dist_bench_gsl_dist(int dist_index, int count, uint64_t seed) {
    gsl_rng *r = gsl_rng_alloc(gsl_rng_taus2);
    gsl_rng_set(r, static_cast<unsigned long>(seed));
    double sum = 0.0;
    switch (dist_index) {
        case 0:  // uniform(0, 10)
            for (int i = 0; i < count; ++i) sum += gsl_ran_flat(r, 0.0, 10.0);
            break;
        case 1:  // normal(3, 2)
            for (int i = 0; i < count; ++i) sum += 3.0 + gsl_ran_gaussian_ziggurat(r, 2.0);
            break;
        case 2:  // triangular(10, 14, 22)
            for (int i = 0; i < count; ++i) sum += gsl_triangular(r, 10.0, 14.0, 22.0);
            break;
        case 3:  // pert(2, 5, 14) -> 2 + 12 * Beta(2, 4)
            for (int i = 0; i < count; ++i) sum += 2.0 + 12.0 * gsl_ran_beta(r, 2.0, 4.0);
            break;
        case 4:  // logNormal(0.2, 0.4)
            for (int i = 0; i < count; ++i) sum += gsl_ran_lognormal(r, 0.2, 0.4);
            break;
        case 5:  // studentT(10, 0, 1)
            for (int i = 0; i < count; ++i) sum += gsl_ran_tdist(r, 10.0);
            break;
        case 6:  // beta(2, 5)
            for (int i = 0; i < count; ++i) sum += gsl_ran_beta(r, 2.0, 5.0);
            break;
        case 7:  // gamma(3, 2.5)
            for (int i = 0; i < count; ++i) sum += gsl_ran_gamma(r, 3.0, 2.5);
            break;
        case 8:  // exponential(rate=2.0 -> mean=0.5)
            for (int i = 0; i < count; ++i) sum += gsl_ran_exponential(r, 0.5);
            break;
        case 9: {  // dirichlet([2, 5, 3])
            const double alpha[3] = {2.0, 5.0, 3.0};
            double theta[3] = {0.0, 0.0, 0.0};
            for (int i = 0; i < count; ++i) {
                gsl_ran_dirichlet(r, 3, alpha, theta);
                sum += theta[0];
            }
            break;
        }
        case 10:  // bernoulli(0.35)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_bernoulli(r, 0.35));
            break;
        case 11: {  // categorical(weights=[1,3,6], values=[10,20,50])
            const double p[3] = {1.0, 3.0, 6.0};
            const double vals[3] = {10.0, 20.0, 50.0};
            gsl_ran_discrete_t *g = gsl_ran_discrete_preproc(3, p);
            for (int i = 0; i < count; ++i) sum += vals[gsl_ran_discrete(r, g)];
            gsl_ran_discrete_free(g);
            break;
        }
        case 12:  // discreteUniform(2, 7)
            for (int i = 0; i < count; ++i) sum += 2.0 + static_cast<double>(gsl_rng_uniform_int(r, 6));
            break;
        case 13:  // geometric(0.3) -> 0-based failures
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_geometric(r, 0.3) - 1);
            break;
        case 14:  // poisson(4.5)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_poisson(r, 4.5));
            break;
        case 15:  // negativeBinomial(5, 0.4)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_negative_binomial(r, 0.4, 5.0));
            break;
        case 16:  // binomial(20, 0.35)
            for (int i = 0; i < count; ++i) sum += static_cast<double>(gsl_ran_binomial(r, 0.35, 20));
            break;
        default:
            break;
    }
    gsl_rng_free(r);
    return sum;
}

double dist_bench_boost_special_batch(
    int fn_index,
    const double *a,
    const double *b,
    const double *c,
    double *out,
    int count,
    int reps
) {
    double acc = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        for (int i = 0; i < count; ++i) {
            double v = eval_boost_special(fn_index, a[i], b[i], c[i]);
            out[i] = v;
            acc += v;
        }
    }
    return acc;
}

}  // extern "C"
