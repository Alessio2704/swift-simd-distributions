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
double stat_mpfr_reg_upper_gamma(double x, double shape);
double stat_mpfr_reg_incomplete_beta(double x, double alpha, double beta);

double stat_mpfr_gamma_inv_cdf(double u, double shape);
double stat_mpfr_beta_inv_cdf(double u, double alpha, double beta);

double stat_mpfr_poisson_cdf(double k, double rate);
double stat_mpfr_binomial_cdf(double k, double trials, double probability);
double stat_mpfr_neg_binomial_cdf(double k, double successes, double probability);

double stat_mpfr_poisson_inv_cdf(double u, double rate);
double stat_mpfr_binomial_inv_cdf(double u, double trials, double probability);
double stat_mpfr_neg_binomial_inv_cdf(double u, double successes, double probability);

double stat_mpfr_uniform_cdf(double x, double min, double max);
double stat_mpfr_uniform_inv_cdf(double u, double min, double max);
double stat_mpfr_normal_dist_cdf(double x, double mean, double std);
double stat_mpfr_normal_dist_inv_cdf(double u, double mean, double std);
double stat_mpfr_triangular_cdf(double x, double min, double mode, double max);
double stat_mpfr_triangular_inv_cdf(double u, double min, double mode, double max);
double stat_mpfr_pert_cdf(double x, double min, double mode, double max);
double stat_mpfr_pert_inv_cdf(double u, double min, double mode, double max);
double stat_mpfr_lognormal_cdf(double x, double mu, double sigma);
double stat_mpfr_lognormal_inv_cdf(double u, double mu, double sigma);
double stat_mpfr_student_t_dist_cdf(double x, double df, double loc, double scale);
double stat_mpfr_student_t_dist_inv_cdf(double u, double df, double loc, double scale);
double stat_mpfr_gamma_dist_cdf(double x, double shape, double scale);
double stat_mpfr_gamma_dist_inv_cdf(double u, double shape, double scale);
double stat_mpfr_exponential_cdf(double x, double rate);
double stat_mpfr_exponential_inv_cdf(double u, double rate);

double stat_mpfr_bernoulli_cdf(double x, double probability);
double stat_mpfr_bernoulli_inv_cdf(double u, double probability);
double stat_mpfr_categorical_cdf(double x, const double *weights, const double *values, int count);
double stat_mpfr_categorical_inv_cdf(double u, const double *weights, const double *values, int count);
double stat_mpfr_discrete_uniform_cdf(double x, double min, double max);
double stat_mpfr_discrete_uniform_inv_cdf(double u, double min, double max);
double stat_mpfr_geometric_cdf(double x, double probability);
double stat_mpfr_geometric_inv_cdf(double u, double probability);

#ifdef __cplusplus
}
#endif

#endif /* BOOST_MPFR_BRIDGE_H */
