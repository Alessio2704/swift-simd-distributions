import CBoostMPFRBridge
public import SwiftSIMDDistributions

// MARK: - Boost.Math + GNU MPFR Audit Profiles

public enum StatAuditProfiles {
    public static func unaryProfile(for fn: SpecialFunctionID) -> StatUnaryAuditProfile {
        switch fn {
        case .normalCDF:
            return StatUnaryAuditProfile(
                maxULP: 16,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_normal_cdf($0) },
                sampleGenerator: { StatDomainSamplers.normalCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([-37.0], label: "deep_left_tail_37"),
                    StatAnchorVector([-12.0], label: "deep_left_tail_12"),
                    StatAnchorVector([-6.0], label: "sigma_neg6"),
                    StatAnchorVector([-3.0], label: "sigma_neg3"),
                    StatAnchorVector([-1.959963984540054], label: "p025"),
                    StatAnchorVector([-1.0], label: "sigma_neg1"),
                    StatAnchorVector([-0.0], label: "neg_zero"),
                    StatAnchorVector([0.0], label: "zero"),
                    StatAnchorVector([1.0], label: "sigma_pos1"),
                    StatAnchorVector([1.959963984540054], label: "p975"),
                    StatAnchorVector([5.0], label: "sigma_pos5"),
                    StatAnchorVector([8.0], label: "sigma_pos8"),
                    StatAnchorVector([12.0], label: "deep_right_tail_12"),
                    StatAnchorVector([37.0], label: "deep_right_tail_37"),
                    StatAnchorVector([-.infinity], label: "neg_inf"),
                    StatAnchorVector([.infinity], label: "pos_inf"),
                    StatAnchorVector([.nan], label: "nan")
                ]
            )

        case .standardNormalInvCDF:
            return StatUnaryAuditProfile(
                maxULP: 16,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_std_normal_inv_cdf($0) },
                sampleGenerator: { StatDomainSamplers.standardNormalInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([1.0e-15], label: "extreme_low_1e_15"),
                    StatAnchorVector([1.0e-10], label: "tail_low_1e_10"),
                    StatAnchorVector([1.0e-6], label: "tail_low_1e_6"),
                    StatAnchorVector([0.02424], label: "acklam_low_switch"),
                    StatAnchorVector([0.025], label: "p025"),
                    StatAnchorVector([0.25], label: "q1"),
                    StatAnchorVector([0.5], label: "median"),
                    StatAnchorVector([0.75], label: "q3"),
                    StatAnchorVector([0.975], label: "p975"),
                    StatAnchorVector([0.97576], label: "acklam_high_switch"),
                    StatAnchorVector([0.999999], label: "tail_high_1e_6"),
                    StatAnchorVector([0.9999999999], label: "tail_high_1e_10"),
                    StatAnchorVector([0.0], label: "zero_neg_inf"),
                    StatAnchorVector([1.0], label: "one_pos_inf"),
                    StatAnchorVector([-0.1], label: "oob_neg"),
                    StatAnchorVector([1.1], label: "oob_gt1"),
                    StatAnchorVector([.nan], label: "nan")
                ]
            )

        case .studentTCDF, .regularizedLowerGamma, .regularizedUpperGamma, .regularizedIncompleteBeta,
            .gammaInvCDF, .betaInvCDF, .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(fn) is not unary")
        }
    }

    public static func binaryProfile(for fn: SpecialFunctionID) -> StatBinaryAuditProfile {
        switch fn {
        case .studentTCDF:
            return StatBinaryAuditProfile(
                maxULP: 100_000,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_student_t_cdf($0, $1) },
                sampleGenerator: { StatDomainSamplers.studentTCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.0, 1.0], label: "cauchy_zero"),
                    StatAnchorVector([1.0, 1.0], label: "cauchy_one"),
                    StatAnchorVector([-2.5, 3.0], label: "t3_neg2_5"),
                    StatAnchorVector([2.2281388519649385, 10.0], label: "t10_p975"),
                    StatAnchorVector([5.0, 2.0], label: "t2_pos5"),
                    StatAnchorVector([-100.0, 1.0], label: "cauchy_far_left"),
                    StatAnchorVector([10.0, 1000.0], label: "large_df_tail"),
                    StatAnchorVector([-.infinity, 3.0], label: "neg_inf"),
                    StatAnchorVector([.infinity, 3.0], label: "pos_inf"),
                    StatAnchorVector([1.0, 0.0], label: "invalid_df_zero"),
                    StatAnchorVector([.nan, 3.0], label: "nan_t")
                ]
            )

        case .regularizedLowerGamma:
            return gammaBinaryProfile(isUpper: false)

        case .regularizedUpperGamma:
            return gammaBinaryProfile(isUpper: true)

        case .gammaInvCDF:
            return StatBinaryAuditProfile(
                maxULP: 2000,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_gamma_inv_cdf($0, $1) },
                sampleGenerator: { StatDomainSamplers.gammaInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([1.0e-6, 0.2], label: "sub1_extreme_low"),
                    StatAnchorVector([0.001, 0.2], label: "sub1_low"),
                    StatAnchorVector([0.5, 0.5], label: "chi2_1_median"),
                    StatAnchorVector([0.95, 3.0], label: "shape3_p95"),
                    StatAnchorVector([0.999, 10.0], label: "shape10_p999"),
                    StatAnchorVector([0.5, 1.0], label: "exp_median"),
                    StatAnchorVector([0.25, 250.0], label: "large_shape_q1"),
                    StatAnchorVector([0.0, 2.0], label: "u_zero"),
                    StatAnchorVector([1.0, 2.0], label: "u_one"),
                    StatAnchorVector([-0.1, 2.0], label: "u_neg"),
                    StatAnchorVector([0.5, 0.0], label: "invalid_shape_zero")
                ]
            )

        case .poissonInvCDF:
            return StatBinaryAuditProfile(
                maxULP: 0,
                nearZeroAbsTol: 0.0,
                isDiscreteExact: true,
                referenceEvaluator: { stat_mpfr_poisson_inv_cdf($0, $1) },
                discreteCDFAt: { k, rate in stat_mpfr_poisson_cdf(Double(k), rate) },
                sampleGenerator: { StatDomainSamplers.poissonInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.5, 0.1], label: "small_rate"),
                    StatAnchorVector([0.99, 4.5], label: "moderate_p99"),
                    StatAnchorVector([0.5, 500.0], label: "large_rate_median"),
                    StatAnchorVector([0.999, 500.0], label: "large_rate_p999"),
                    StatAnchorVector([0.1, 30.0], label: "ptrs_threshold"),
                    StatAnchorVector([0.0, 4.5], label: "u_zero"),
                    StatAnchorVector([1.0, 4.5], label: "u_one"),
                    StatAnchorVector([0.5, 0.0], label: "rate_zero"),
                    StatAnchorVector([0.5, -1.0], label: "invalid_rate_neg")
                ]
            )

        case .normalCDF, .standardNormalInvCDF, .regularizedIncompleteBeta,
            .betaInvCDF, .binomialInvCDF, .negBinomialInvCDF:
            preconditionFailure("\(fn) is not binary")
        }
    }

    private static func gammaBinaryProfile(isUpper: Bool) -> StatBinaryAuditProfile {
        StatBinaryAuditProfile(
            maxULP: 5000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { isUpper ? stat_mpfr_reg_upper_gamma($0, $1) : stat_mpfr_reg_lower_gamma($0, $1) },
            sampleGenerator: { StatDomainSamplers.regularizedLowerGammaSamples(count: $0) },
            goldenAnchors: [
                StatAnchorVector([0.001, 0.2], label: "sub1_small_x"),
                StatAnchorVector([0.5, 0.5], label: "half_half"),
                StatAnchorVector([3.0, 3.0], label: "center_3_3"),
                StatAnchorVector([10.0, 2.5], label: "cf_branch"),
                StatAnchorVector([500.0, 500.0], label: "large_500_500"),
                StatAnchorVector([100.0, 0.5], label: "sub1_deep_tail"),
                StatAnchorVector([0.0, 2.0], label: "x_zero"),
                StatAnchorVector([-1.0, 2.0], label: "x_neg"),
                StatAnchorVector([.infinity, 2.0], label: "x_inf"),
                StatAnchorVector([1.0, 0.0], label: "invalid_shape_zero"),
                StatAnchorVector([.nan, 2.0], label: "nan_x")
            ]
        )
    }
}

extension StatAuditProfiles {
    public static func ternaryProfile(for fn: SpecialFunctionID) -> StatTernaryAuditProfile {
        switch fn {
        case .regularizedIncompleteBeta:
            return StatTernaryAuditProfile(
                maxULP: 4000,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_reg_incomplete_beta($0, $1, $2) },
                sampleGenerator: { StatDomainSamplers.regularizedIncompleteBetaSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.01, 0.3, 0.3], label: "u_shape_low"),
                    StatAnchorVector([0.5, 0.3, 0.3], label: "symmetric_mid"),
                    StatAnchorVector([0.2, 0.4, 3.0], label: "skew_j"),
                    StatAnchorVector([0.3, 2.0, 5.0], label: "interior_2_5"),
                    StatAnchorVector([0.9, 5.0, 2.0], label: "reflect_5_2"),
                    StatAnchorVector([0.5, 100.0, 100.0], label: "concentrated_100"),
                    StatAnchorVector([0.0, 2.0, 3.0], label: "x_zero"),
                    StatAnchorVector([1.0, 2.0, 3.0], label: "x_one"),
                    StatAnchorVector([-0.1, 2.0, 3.0], label: "x_neg"),
                    StatAnchorVector([0.5, 0.0, 3.0], label: "invalid_alpha_zero")
                ]
            )

        case .betaInvCDF:
            return StatTernaryAuditProfile(
                maxULP: 2000,
                nearZeroAbsTol: 1.0e-300,
                referenceEvaluator: { stat_mpfr_beta_inv_cdf($0, $1, $2) },
                sampleGenerator: { StatDomainSamplers.betaInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.001, 0.3, 0.3], label: "u_shape_low"),
                    StatAnchorVector([0.999, 0.3, 0.3], label: "u_shape_high"),
                    StatAnchorVector([0.999, 0.4, 3.0], label: "skew_high"),
                    StatAnchorVector([0.37, 2.0, 5.0], label: "interior_2_5"),
                    StatAnchorVector([1.0e-6, 2.0, 5.0], label: "deep_low_tail"),
                    StatAnchorVector([0.37, 1.0, 1.0], label: "uniform_exact"),
                    StatAnchorVector([0.5, 50.0, 80.0], label: "concentrated"),
                    StatAnchorVector([0.0, 2.0, 3.0], label: "u_zero"),
                    StatAnchorVector([1.0, 2.0, 3.0], label: "u_one"),
                    StatAnchorVector([-0.1, 2.0, 3.0], label: "u_neg"),
                    StatAnchorVector([0.5, 0.0, 3.0], label: "invalid_alpha_zero")
                ]
            )

        case .binomialInvCDF:
            return StatTernaryAuditProfile(
                maxULP: 0,
                nearZeroAbsTol: 0.0,
                isDiscreteExact: true,
                referenceEvaluator: { stat_mpfr_binomial_inv_cdf($0, $1, $2) },
                discreteCDFAt: { k, n, p in stat_mpfr_binomial_cdf(Double(k), n, p) },
                sampleGenerator: { StatDomainSamplers.binomialInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.5, 20.0, 0.35], label: "n20_median"),
                    StatAnchorVector([0.99, 1000.0, 0.001], label: "rare_poisson_regime"),
                    StatAnchorVector([0.5, 1000.0, 0.5], label: "n1000_sym"),
                    StatAnchorVector([0.01, 50.0, 0.99], label: "high_p_low_tail"),
                    StatAnchorVector([0.0, 20.0, 0.35], label: "u_zero"),
                    StatAnchorVector([1.0, 20.0, 0.35], label: "u_one"),
                    StatAnchorVector([0.5, 0.0, 0.5], label: "n_zero"),
                    StatAnchorVector([0.5, 20.0, 1.0], label: "p_one"),
                    StatAnchorVector([0.5, 10.5, 0.5], label: "invalid_non_int_trials")
                ]
            )

        case .negBinomialInvCDF:
            return StatTernaryAuditProfile(
                maxULP: 0,
                nearZeroAbsTol: 0.0,
                isDiscreteExact: true,
                referenceEvaluator: { stat_mpfr_neg_binomial_inv_cdf($0, $1, $2) },
                discreteCDFAt: { k, r, p in stat_mpfr_neg_binomial_cdf(Double(k), r, p) },
                sampleGenerator: { StatDomainSamplers.negBinomialInvCDFSamples(count: $0) },
                goldenAnchors: [
                    StatAnchorVector([0.5, 0.5, 0.2], label: "sub1_r"),
                    StatAnchorVector([0.9, 5.0, 0.4], label: "moderate_p90"),
                    StatAnchorVector([0.99, 50.0, 0.95], label: "large_r_high_p"),
                    StatAnchorVector([0.25, 10.0, 0.15], label: "heavy_right_tail"),
                    StatAnchorVector([0.0, 5.0, 0.4], label: "u_zero"),
                    StatAnchorVector([1.0, 5.0, 0.4], label: "u_one"),
                    StatAnchorVector([0.5, 5.0, 1.0], label: "p_one"),
                    StatAnchorVector([0.5, 0.0, 0.4], label: "invalid_r_zero")
                ]
            )

        case .normalCDF, .standardNormalInvCDF, .studentTCDF, .regularizedLowerGamma, .regularizedUpperGamma,
            .gammaInvCDF, .poissonInvCDF:
            preconditionFailure("\(fn) is not ternary")
        }
    }
}
