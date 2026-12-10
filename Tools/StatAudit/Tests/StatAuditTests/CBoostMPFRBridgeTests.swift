import CBoostMPFRBridge
import Testing

@Suite("CBoostMPFRBridge Identity & Boundary Tests")
struct CBoostMPFRBridgeTests {
    @Test("Bridge reports non-empty MPFR version and satisfies exact closed-form identities")
    func verifyBridgeIdentities() {
        let ver = String(cString: stat_mpfr_version())
        #expect(!ver.isEmpty)

        #expect(stat_mpfr_normal_cdf(0.0) == 0.5)
        #expect(stat_mpfr_normal_cdf(-.infinity) == 0.0)
        #expect(stat_mpfr_normal_cdf(.infinity) == 1.0)
        #expect(stat_mpfr_normal_cdf(.nan).isNaN)

        #expect(stat_mpfr_std_normal_inv_cdf(0.5) == 0.0)
        #expect(stat_mpfr_std_normal_inv_cdf(0.0) == -.infinity)
        #expect(stat_mpfr_std_normal_inv_cdf(1.0) == .infinity)
        #expect(stat_mpfr_std_normal_inv_cdf(-0.1).isNaN)

        #expect(stat_mpfr_student_t_cdf(0.0, 1.0) == 0.5)
        #expect(stat_mpfr_student_t_cdf(1.0, 1.0) == 0.75)
        #expect(stat_mpfr_student_t_cdf(1.0, 0.0).isNaN)

        #expect(stat_mpfr_reg_lower_gamma(0.0, 2.0) == 0.0)
        #expect(stat_mpfr_reg_lower_gamma(.infinity, 2.0) == 1.0)
        #expect(stat_mpfr_reg_lower_gamma(1.0, 0.0).isNaN)

        #expect(stat_mpfr_reg_incomplete_beta(0.5, 1.0, 1.0) == 0.5)
        #expect(stat_mpfr_reg_incomplete_beta(0.0, 2.0, 3.0) == 0.0)
        #expect(stat_mpfr_reg_incomplete_beta(1.0, 2.0, 3.0) == 1.0)

        #expect(stat_mpfr_gamma_inv_cdf(0.0, 2.0) == 0.0)
        #expect(stat_mpfr_gamma_inv_cdf(1.0, 2.0) == .infinity)
        #expect(stat_mpfr_beta_inv_cdf(0.37, 1.0, 1.0) == 0.37)

        #expect(stat_mpfr_poisson_inv_cdf(0.5, 0.1) == 0.0)
        #expect(stat_mpfr_poisson_inv_cdf(0.99, 4.5) == 10.0)
        #expect(stat_mpfr_binomial_inv_cdf(0.5, 20.0, 0.35) == 7.0)
        #expect(stat_mpfr_neg_binomial_inv_cdf(0.9, 5.0, 0.4) == 13.0)
        #expect(stat_mpfr_poisson_cdf(4.0, 4.5) > 0.5)
        #expect(stat_mpfr_binomial_cdf(7.0, 20.0, 0.35) > 0.5)
        #expect(stat_mpfr_neg_binomial_cdf(13.0, 5.0, 0.4) >= 0.9)
    }
}
