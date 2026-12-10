#include "BoostMPFRBridge.h"

#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/erf.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/multiprecision/mpfr.hpp>
#include <algorithm>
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

inline mp50 std_normal_cdf_mp(const mp50 &x) {
    return kHalf * boost::math::erfc(-x * kInvSqrt2, ignore_policy());
}

inline mp50 std_normal_inv_mp(const mp50 &pu) {
    const mp50 sqrt2 = boost::multiprecision::sqrt(mp50(2));
    if (pu <= kHalf) {
        return -sqrt2 * boost::math::erfc_inv(mp50(2) * pu, ignore_policy());
    }
    return sqrt2 * boost::math::erfc_inv(mp50(2) * (mp50(1) - pu), ignore_policy());
}

inline mp50 clamp_unit_mp(const mp50 &val) {
    if (val < mp50(0)) {
        return mp50(0);
    }
    if (val > mp50(1)) {
        return mp50(1);
    }
    return val;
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
        return to_double(std_normal_cdf_mp(mp50(x)));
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
        return to_double(std_normal_inv_mp(mp50(u)));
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

double stat_mpfr_reg_upper_gamma(double x, double shape) {
    if (std::isnan(x) || !std::isfinite(shape) || shape <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 1.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 0.0;
    }
    try {
        return to_double(boost::math::gamma_q(mp50(shape), mp50(x), ignore_policy()));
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
    if (std::isnan(k) || !std::isfinite(rate) || rate < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (k == std::numeric_limits<double>::infinity() || rate == 0.0) {
        return 1.0;
    }
    try {
        const double fk = std::floor(k);
        if (fk >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
            return 1.0;
        }
        const std::uint64_t ki = static_cast<std::uint64_t>(fk);
        return to_double(poisson_cdf_mp(ki, mp50(rate)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_binomial_cdf(double k, double trials, double probability) {
    if (std::isnan(k) || !std::isfinite(trials) || !std::isfinite(probability) || trials < 0.0 ||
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
    if (std::isnan(k) || !std::isfinite(successes) || !std::isfinite(probability) || successes <= 0.0 ||
        probability <= 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 0.0) {
        return 0.0;
    }
    if (k == std::numeric_limits<double>::infinity() || probability == 1.0) {
        return 1.0;
    }
    try {
        const double fk = std::floor(k);
        if (fk >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
            return 1.0;
        }
        const std::uint64_t ki = static_cast<std::uint64_t>(fk);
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

double stat_mpfr_uniform_cdf(double x, double min, double max) {
    if (std::isnan(x) || !std::isfinite(min) || !std::isfinite(max) || min > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return x < min ? 0.0 : 1.0;
    }
    if (x <= min) {
        return 0.0;
    }
    if (x >= max) {
        return 1.0;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmax(max);
        return to_double(clamp_unit_mp((mp50(x) - mmin) / (mmax - mmin)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_uniform_inv_cdf(double u, double min, double max) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(min) || !std::isfinite(max) || min > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return min;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmax(max);
        return to_double(mmin + mp50(u) * (mmax - mmin));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_normal_dist_cdf(double x, double mean, double std) {
    if (std::isnan(x) || !std::isfinite(mean) || !std::isfinite(std) || std < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (std == 0.0) {
        return x < mean ? 0.0 : 1.0;
    }
    if (x == -std::numeric_limits<double>::infinity()) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        return to_double(std_normal_cdf_mp((mp50(x) - mp50(mean)) / mp50(std)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_normal_dist_inv_cdf(double u, double mean, double std) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(mean) || !std::isfinite(std) || std < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (std == 0.0) {
        return mean;
    }
    if (u == 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(mp50(mean) + std_normal_inv_mp(mp50(u)) * mp50(std));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_triangular_cdf(double x, double min, double mode, double max) {
    if (std::isnan(x) || !std::isfinite(min) || !std::isfinite(mode) || !std::isfinite(max) ||
        min > mode || mode > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return x < min ? 0.0 : 1.0;
    }
    if (x <= min) {
        return 0.0;
    }
    if (x >= max) {
        return 1.0;
    }
    try {
        const mp50 mx(x);
        const mp50 mmin(min);
        const mp50 mmode(mode);
        const mp50 mmax(max);
        const mp50 range = mmax - mmin;
        if (mx < mmode) {
            const mp50 dx = mx - mmin;
            return to_double((dx * dx) / (range * (mmode - mmin)));
        }
        const mp50 dx = mmax - mx;
        return to_double(mp50(1) - (dx * dx) / (range * (mmax - mmode)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_triangular_inv_cdf(double u, double min, double mode, double max) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(min) || !std::isfinite(mode) ||
        !std::isfinite(max) || min > mode || mode > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return min;
    }
    try {
        const mp50 mu(u);
        const mp50 mmin(min);
        const mp50 mmode(mode);
        const mp50 mmax(max);
        const mp50 range = mmax - mmin;
        const mp50 left_span = mmode - mmin;
        const mp50 right_span = mmax - mmode;
        const mp50 f = left_span / range;
        if (mu < f) {
            return to_double(mmin + boost::multiprecision::sqrt(mu * range * left_span));
        }
        return to_double(mmax - boost::multiprecision::sqrt((mp50(1) - mu) * range * right_span));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_pert_cdf(double x, double min, double mode, double max) {
    if (std::isnan(x) || !std::isfinite(min) || !std::isfinite(mode) || !std::isfinite(max) ||
        min > mode || mode > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return x < min ? 0.0 : 1.0;
    }
    if (x <= min) {
        return 0.0;
    }
    if (x >= max) {
        return 1.0;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmode(mode);
        const mp50 mmax(max);
        const mp50 scale = mmax - mmin;
        const mp50 alpha = mp50(1) + mp50(4) * ((mmode - mmin) / scale);
        const mp50 beta = mp50(1) + mp50(4) * ((mmax - mmode) / scale);
        const mp50 scaled_x = clamp_unit_mp((mp50(x) - mmin) / scale);
        return to_double(boost::math::ibeta(alpha, beta, scaled_x, ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_pert_inv_cdf(double u, double min, double mode, double max) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(min) || !std::isfinite(mode) ||
        !std::isfinite(max) || min > mode || mode > max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return min;
    }
    if (u == 0.0) {
        return min;
    }
    if (u == 1.0) {
        return max;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmode(mode);
        const mp50 mmax(max);
        const mp50 scale = mmax - mmin;
        const mp50 alpha = mp50(1) + mp50(4) * ((mmode - mmin) / scale);
        const mp50 beta = mp50(1) + mp50(4) * ((mmax - mmode) / scale);
        const mp50 b = boost::math::ibeta_inv(alpha, beta, mp50(u), ignore_policy());
        return to_double(mmin + b * scale);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_lognormal_cdf(double x, double mu, double sigma) {
    if (std::isnan(x) || !std::isfinite(mu) || !std::isfinite(sigma) || sigma < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        if (sigma == 0.0) {
            return mp50(x) < boost::multiprecision::exp(mp50(mu)) ? 0.0 : 1.0;
        }
        return to_double(std_normal_cdf_mp((boost::multiprecision::log(mp50(x)) - mp50(mu)) / mp50(sigma)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_lognormal_inv_cdf(double u, double mu, double sigma) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(mu) || !std::isfinite(sigma) || sigma < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma == 0.0) {
        return to_double(boost::multiprecision::exp(mp50(mu)));
    }
    if (u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(boost::multiprecision::exp(mp50(mu) + std_normal_inv_mp(mp50(u)) * mp50(sigma)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_student_t_dist_cdf(double x, double df, double loc, double scale) {
    if (std::isnan(x) || !std::isfinite(df) || df <= 0.0 || !std::isfinite(loc) || !std::isfinite(scale) ||
        scale < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (scale == 0.0) {
        return x < loc ? 0.0 : 1.0;
    }
    if (x == -std::numeric_limits<double>::infinity()) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        const mp50 mt = (mp50(x) - mp50(loc)) / mp50(scale);
        if (mt == mp50(0)) {
            return 0.5;
        }
        const mp50 mdf(df);
        const mp50 w = mdf / (mdf + mt * mt);
        const mp50 half_tail = kHalf * boost::math::ibeta(kHalf * mdf, kHalf, w, ignore_policy());
        return to_double(mt > mp50(0) ? (mp50(1) - half_tail) : half_tail);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_student_t_dist_inv_cdf(double u, double df, double loc, double scale) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(df) || df <= 0.0 || !std::isfinite(loc) ||
        !std::isfinite(scale) || scale < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (scale == 0.0) {
        return loc;
    }
    if (u == 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    if (u == 0.5) {
        return loc;
    }
    try {
        const mp50 mu(u);
        const mp50 mdf(df);
        const mp50 half_df = kHalf * mdf;
        const mp50 d = mu - kHalf;
        const mp50 abs_d = d < mp50(0) ? -d : d;
        mp50 mag;
        if (abs_d < mp50(0.25)) {
            const mp50 q = mp50(2) * abs_d;
            const mp50 z = boost::math::ibeta_inv(kHalf, half_df, q, ignore_policy());
            mag = boost::multiprecision::sqrt(mdf * (z / (mp50(1) - z)));
        } else {
            const mp50 two_tail = mp50(2) * (mu < kHalf ? mu : (mp50(1) - mu));
            const mp50 w = boost::math::ibeta_inv(half_df, kHalf, two_tail, ignore_policy());
            mag = boost::multiprecision::sqrt(mdf * ((mp50(1) - w) / w));
        }
        const mp50 t = mu >= kHalf ? mag : -mag;
        return to_double(mp50(loc) + mp50(scale) * t);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_gamma_dist_cdf(double x, double shape, double scale) {
    if (std::isnan(x) || !std::isfinite(shape) || shape <= 0.0 || !std::isfinite(scale) || scale <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        return to_double(boost::math::gamma_p(mp50(shape), mp50(x) / mp50(scale), ignore_policy()));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_gamma_dist_inv_cdf(double u, double shape, double scale) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(shape) || shape <= 0.0 ||
        !std::isfinite(scale) || scale <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(boost::math::gamma_p_inv(mp50(shape), mp50(u), ignore_policy()) * mp50(scale));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_exponential_cdf(double x, double rate) {
    if (std::isnan(x) || !std::isfinite(rate) || rate <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity()) {
        return 1.0;
    }
    try {
        return to_double(-boost::multiprecision::expm1(-mp50(rate) * mp50(x)));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_exponential_inv_cdf(double u, double rate) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(rate) || rate <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(-boost::multiprecision::log1p(-mp50(u)) / mp50(rate));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_bernoulli_cdf(double x, double probability) {
    if (std::isnan(x) || !std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    return to_double(mp50(1) - mp50(probability));
}

double stat_mpfr_bernoulli_inv_cdf(double u, double probability) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(probability) || probability < 0.0 ||
        probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (probability == 0.0) {
        return 0.0;
    }
    if (probability == 1.0) {
        return 1.0;
    }
    return mp50(u) >= (mp50(1) - mp50(probability)) ? 1.0 : 0.0;
}

double stat_mpfr_categorical_cdf(double x, const double *weights, const double *values, int count) {
    if (std::isnan(x) || weights == nullptr || values == nullptr || count <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        mp50 total(0);
        mp50 acc(0);
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(weights[i]) || weights[i] < 0.0 || !std::isfinite(values[i])) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const mp50 mw(weights[i]);
            total += mw;
            if (values[i] <= x) {
                acc += mw;
            }
        }
        if (total <= mp50(0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return to_double(clamp_unit_mp(acc / total));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_categorical_inv_cdf(double u, const double *weights, const double *values, int count) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || weights == nullptr || values == nullptr || count <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        mp50 total(0);
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(weights[i]) || weights[i] < 0.0 || !std::isfinite(values[i])) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            total += mp50(weights[i]);
        }
        if (total <= mp50(0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (count == 1) {
            return values[0];
        }
        const mp50 target = mp50(u) * total;
        double chosen = values[0];
        mp50 running(weights[0]);
        for (int i = 1; i < count; ++i) {
            if (target >= running) {
                chosen = values[i];
            }
            running += mp50(weights[i]);
        }
        return chosen;
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_discrete_uniform_cdf(double x, double min, double max) {
    if (std::isnan(x) || !std::isfinite(min) || !std::isfinite(max) || min > max ||
        std::floor(min) != min || std::floor(max) != max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < min) {
        return 0.0;
    }
    if (x >= max) {
        return 1.0;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmax(max);
        const mp50 span = mmax - mmin + mp50(1);
        const mp50 count = mp50(std::floor(x)) - mmin + mp50(1);
        return to_double(clamp_unit_mp(count / span));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_discrete_uniform_inv_cdf(double u, double min, double max) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(min) || !std::isfinite(max) || min > max ||
        std::floor(min) != min || std::floor(max) != max) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (min == max) {
        return min;
    }
    try {
        const mp50 mmin(min);
        const mp50 mmax(max);
        const mp50 span = mmax - mmin + mp50(1);
        const mp50 k = mmin + boost::multiprecision::floor(mp50(u) * span);
        return to_double(k > mmax ? mmax : k);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_geometric_cdf(double x, double probability) {
    if (std::isnan(x) || !std::isfinite(probability) || probability <= 0.0 || probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < 0.0) {
        return 0.0;
    }
    if (x == std::numeric_limits<double>::infinity() || probability == 1.0) {
        return 1.0;
    }
    try {
        const mp50 k = mp50(std::floor(x));
        const mp50 log1m_p = boost::multiprecision::log1p(-mp50(probability));
        return to_double(-boost::multiprecision::expm1((k + mp50(1)) * log1m_p));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

double stat_mpfr_geometric_inv_cdf(double u, double probability) {
    if (!std::isfinite(u) || u < 0.0 || u > 1.0 || !std::isfinite(probability) || probability <= 0.0 ||
        probability > 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (probability == 1.0 || u == 0.0) {
        return 0.0;
    }
    if (u == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return to_double(boost::multiprecision::floor(
            boost::multiprecision::log1p(-mp50(u)) / boost::multiprecision::log1p(-mp50(probability))));
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

}  // extern "C"
