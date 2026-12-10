#include "BoostMPFRBridge.h"

#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/erf.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/multiprecision/mpfr.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mpfr.h>

namespace {

using mp50 = boost::multiprecision::number<boost::multiprecision::mpfr_float_backend<50>>;

using ignore_policy = boost::math::policies::policy<
    boost::math::policies::domain_error<boost::math::policies::ignore_error>,
    boost::math::policies::pole_error<boost::math::policies::ignore_error>,
    boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::underflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::denorm_error<boost::math::policies::ignore_error>,
    boost::math::policies::evaluation_error<boost::math::policies::ignore_error>,
    boost::math::policies::digits10<50>>;

static const mp50 kHalf = mp50(1) / mp50(2);
static const mp50 kInvSqrt2 = mp50(1) / boost::multiprecision::sqrt(mp50(2));

inline double to_double(const mp50 &val) {
    return val.template convert_to<double>();
}

template <typename CdfFn>
double discrete_inv_cdf_search(double u_d, std::uint64_t max_k, CdfFn &&cdf_at) {
    const mp50 u(u_d);
    if (cdf_at(0) >= u) {
        return 0.0;
    }
    std::uint64_t lo = 0;
    std::uint64_t hi = 1;
    while (hi < max_k && cdf_at(hi) < u) {
        lo = hi + 1;
        if (hi > max_k / 2) {
            hi = max_k;
        } else {
            hi *= 2;
        }
    }
    if (hi > max_k) {
        hi = max_k;
    }
    while (lo < hi) {
        std::uint64_t mid = lo + (hi - lo) / 2;
        if (cdf_at(mid) >= u) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return static_cast<double>(lo);
}

inline mp50 poisson_cdf_mp(std::uint64_t k, const mp50 &rate) {
    return boost::math::gamma_q(mp50(k + 1), rate, ignore_policy());
}

inline mp50 binomial_cdf_mp(std::uint64_t k, std::uint64_t n, const mp50 &p) {
    if (k >= n) {
        return mp50(1);
    }
    const mp50 q = mp50(1) - p;
    return boost::math::ibeta(mp50(n - k), mp50(k + 1), q, ignore_policy());
}

inline mp50 neg_binomial_cdf_mp(std::uint64_t k, const mp50 &r, const mp50 &p) {
    return boost::math::ibeta(r, mp50(k + 1), p, ignore_policy());
}

}  // namespace

extern "C" {

const char *stat_mpfr_version(void) {
    return mpfr_get_version();
}

double stat_mpfr_normal_cdf(double x) {
    if (std::isnan(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == -std::numeric_limits<double>::infinity()) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        const mp50 arg = -mp50(x) * kInvSqrt2;
        const mp50 res = kHalf * boost::math::erfc(arg, ignore_policy());
        return to_double(res);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_std_normal_inv_cdf(double u) {
    if (std::isnan(u) || u < 0.0 || u > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (u == 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        const mp50 pu(u);
        const mp50 sqrt2 = boost::multiprecision::sqrt(mp50(2));
        if (pu <= kHalf) {
            return to_double(-sqrt2 * boost::math::erfc_inv(mp50(2) * pu, ignore_policy()));
        }
        return to_double(sqrt2 * boost::math::erfc_inv(mp50(2) * (mp50(1) - pu), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_student_t_cdf(double t, double df) {
    if (std::isnan(t) || !std::isfinite(df) || df <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (t == 0.0) {
        return 0.5;
    }
    if (t == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    if (t == -std::numeric_limits<double>::infinity()) {
        return 0.0;
    }
    try {
        const mp50 mt(t);
        const mp50 mdf(df);
        const mp50 w = mdf / (mdf + mt * mt);
        const mp50 half_tail = kHalf * boost::math::ibeta(kHalf * mdf, kHalf, w, ignore_policy());
        return to_double(mt > mp50(0) ? (mp50(1) - half_tail) : half_tail);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_reg_lower_gamma(double x, double shape) {
    if (std::isnan(x) || !std::isfinite(shape) || shape <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        return to_double(boost::math::gamma_p(mp50(shape), mp50(x), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_reg_incomplete_beta(double x, double alpha, double beta) {
    if (std::isnan(x) || !std::isfinite(alpha) || alpha <= 0.0 || !std::isfinite(beta) || beta <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    try {
        return to_double(boost::math::ibeta(mp50(alpha), mp50(beta), mp50(x), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_gamma_inv_cdf(double u, double shape) {
    if (!std::isfinite(u) || !std::isfinite(shape) || u < 0.0 || u > 1.0 || shape <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(boost::math::gamma_p_inv(mp50(shape), mp50(u), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_beta_inv_cdf(double u, double alpha, double beta) {
    if (!std::isfinite(u) || !std::isfinite(alpha) || !std::isfinite(beta) || u < 0.0 || u > 1.0 || alpha <= 0.0 ||
        beta <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return 1.0;
    }
    try {
        return to_double(boost::math::ibeta_inv(mp50(alpha), mp50(beta), mp50(u), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_poisson_cdf(double k, double rate) {
    if (!std::isfinite(k) || !std::isfinite(rate) || rate < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (rate == 0.0) {
        return 1.0;
    }
    try {
        const std::uint64_t ki = static_cast<std::uint64_t>(std::floor(k));
        return to_double(poisson_cdf_mp(ki, mp50(rate)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_binomial_cdf(double k, double trials, double probability) {
    if (!std::isfinite(k) || !std::isfinite(trials) || !std::isfinite(probability) || trials < 0.0 ||
        std::round(trials) != trials || probability < 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (k >= trials) {
        return 1.0;
    }
    if (probability == 0.0) {
        return 1.0;
    }
    if (probability == 1.0) {
        return 0.0;
    }
    try {
        const std::uint64_t ki = static_cast<std::uint64_t>(std::floor(k));
        const std::uint64_t ni = static_cast<std::uint64_t>(trials);
        return to_double(binomial_cdf_mp(ki, ni, mp50(probability)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_neg_binomial_cdf(double k, double successes, double probability) {
    if (!std::isfinite(k) || !std::isfinite(successes) || !std::isfinite(probability) || successes <= 0.0 ||
        probability <= 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (probability == 1.0) {
        return 1.0;
    }
    try {
        const std::uint64_t ki = static_cast<std::uint64_t>(std::floor(k));
        return to_double(neg_binomial_cdf_mp(ki, mp50(successes), mp50(probability)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_poisson_inv_cdf(double u, double rate) {
    if (!std::isfinite(u) || !std::isfinite(rate) || u < 0.0 || u > 1.0 || rate < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (rate == 0.0 || u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        const mp50 mrate(rate);
        return discrete_inv_cdf_search(u, (1ULL << 50), [&](std::uint64_t k) {
            return poisson_cdf_mp(k, mrate);
        });
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_binomial_inv_cdf(double u, double trials, double probability) {
    if (!std::isfinite(u) || !std::isfinite(trials) || !std::isfinite(probability) || u < 0.0 || u > 1.0 ||
        trials < 0.0 || std::round(trials) != trials || probability < 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (trials == 0.0 || probability == 0.0 || u == 0.0) {
        return 0.0;
    }
    if (probability == 1.0 || u == 1.0) {
        return trials;
    }
    try {
        const std::uint64_t n = static_cast<std::uint64_t>(trials);
        const mp50 mp(probability);
        return discrete_inv_cdf_search(u, n, [&](std::uint64_t k) {
            return binomial_cdf_mp(k, n, mp);
        });
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_neg_binomial_inv_cdf(double u, double successes, double probability) {
    if (!std::isfinite(u) || !std::isfinite(successes) || !std::isfinite(probability) || u < 0.0 || u > 1.0 ||
        successes <= 0.0 || probability <= 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (probability == 1.0 || u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        const mp50 mr(successes);
        const mp50 mp(probability);
        return discrete_inv_cdf_search(u, (1ULL << 50), [&](std::uint64_t k) {
            return neg_binomial_cdf_mp(k, mr, mp);
        });
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

}  // extern "C"
