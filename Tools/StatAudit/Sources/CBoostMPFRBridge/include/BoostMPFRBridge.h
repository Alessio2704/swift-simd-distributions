#ifndef BOOST_MPFR_BRIDGE_H
#define BOOST_MPFR_BRIDGE_H

#ifdef __cplusplus
extern "C" {
#endif

const char *stat_mpfr_version(void);

double stat_mpfr_normal_cdf(double x);
double stat_mpfr_std_normal_inv_cdf(double u);
double stat_mpfr_student_t_cdf(double t, double df);
double stat_mpfr_reg_lower_gamma(double x, double shape);
double stat_mpfr_reg_incomplete_beta(double x, double alpha, double beta);

double stat_mpfr_gamma_inv_cdf(double u, double shape);
double stat_mpfr_beta_inv_cdf(double u, double alpha, double beta);

double stat_mpfr_poisson_cdf(double k, double rate);
double stat_mpfr_binomial_cdf(double k, double trials, double probability);
double stat_mpfr_neg_binomial_cdf(double k, double successes, double probability);

double stat_mpfr_poisson_inv_cdf(double u, double rate);
double stat_mpfr_binomial_inv_cdf(double u, double trials, double probability);
double stat_mpfr_neg_binomial_inv_cdf(double u, double successes, double probability);

#ifdef __cplusplus
}
#endif

#endif /* BOOST_MPFR_BRIDGE_H */
