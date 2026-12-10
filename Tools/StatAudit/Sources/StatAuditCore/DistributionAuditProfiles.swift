import CBoostMPFRBridge
import SwiftSIMDDistributions

// MARK: - Derived Distribution Boost.Math + GNU MPFR Audit Profiles

public enum DistributionAuditProfiles {
    public static func profile(for key: DistributionAuditKey) -> DistributionAuditProfile {
        switch key.distribution {
        case .uniform:
            return key.kind == .cdf ? uniformCDFProfile(key) : uniformInvCDFProfile(key)

        case .normal:
            return key.kind == .cdf ? normalCDFProfile(key) : normalInvCDFProfile(key)

        case .triangular:
            return key.kind == .cdf ? triangularCDFProfile(key) : triangularInvCDFProfile(key)

        case .pert:
            return key.kind == .cdf ? pertCDFProfile(key) : pertInvCDFProfile(key)

        case .logNormal:
            return key.kind == .cdf ? logNormalCDFProfile(key) : logNormalInvCDFProfile(key)

        case .studentT:
            return key.kind == .cdf ? studentTCDFProfile(key) : studentTInvCDFProfile(key)

        case .beta:
            return key.kind == .cdf ? betaCDFProfile(key) : betaInvCDFProfile(key)

        case .gamma:
            return key.kind == .cdf ? gammaCDFProfile(key) : gammaInvCDFProfile(key)

        case .exponential:
            return key.kind == .cdf ? exponentialCDFProfile(key) : exponentialInvCDFProfile(key)

        case .bernoulli:
            return key.kind == .cdf ? bernoulliCDFProfile(key) : bernoulliInvCDFProfile(key)

        case .categorical:
            return key.kind == .cdf ? categoricalCDFProfile(key) : categoricalInvCDFProfile(key)

        case .discreteUniform:
            return key.kind == .cdf ? discreteUniformCDFProfile(key) : discreteUniformInvCDFProfile(key)

        case .geometric:
            return key.kind == .cdf ? geometricCDFProfile(key) : geometricInvCDFProfile(key)

        case .poisson:
            return key.kind == .cdf ? poissonCDFProfile(key) : poissonInvCDFProfile(key)

        case .negativeBinomial:
            return key.kind == .cdf ? negativeBinomialCDFProfile(key) : negativeBinomialInvCDFProfile(key)

        case .binomial:
            return key.kind == .cdf ? binomialCDFProfile(key) : binomialInvCDFProfile(key)

        case .dirichlet:
            preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }

    private static func v2(_ pts: [DistributionSamplePoint], _ idx: Int) -> SIMD2<Double> {
        SIMD2(pts[0].args[idx], pts[1].args[idx])
    }

    private static func v4(_ pts: [DistributionSamplePoint], _ idx: Int) -> SIMD4<Double> {
        SIMD4(pts[0].args[idx], pts[1].args[idx], pts[2].args[idx], pts[3].args[idx])
    }

    private static func v8(_ pts: [DistributionSamplePoint], _ idx: Int) -> SIMD8<Double> {
        SIMD8((0..<8).map { pts[$0].args[idx] })
    }

    private static func checkDiscreteStep(
        actual: Double,
        expected: Double,
        u: Double,
        cdfAt: (Int) -> Double
    ) -> Bool {
        guard actual.isFinite, expected.isFinite, actual != expected, Swift.abs(actual - expected) == 1.0 else {
            return false
        }
        let kLo = Int(Swift.min(actual, expected))
        return Swift.abs(cdfAt(kLo) - u) <= 1.0e-11
    }
}

// MARK: - Continuous Profiles (Uniform, Normal, Triangular, PERT, LogNormal)

extension DistributionAuditProfiles {
    private static func uniformCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_uniform_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .uniform, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.uniformCDF($0.args[0], min: $0.args[1], max: $0.args[2]) },
            eval2: { SIMDDistributions.uniformCDF(v2($0, 0), min: v2($0, 1), max: v2($0, 2)) },
            eval4: { SIMDDistributions.uniformCDF(v4($0, 0), min: v4($0, 1), max: v4($0, 2)) },
            eval8: { SIMDDistributions.uniformCDF(v8($0, 0), min: v8($0, 1), max: v8($0, 2)) }
        )
    }

    private static func uniformInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_uniform_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .uniform, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.uniformInvCDF(u: $0.args[0], min: $0.args[1], max: $0.args[2]) },
            eval2: { SIMDDistributions.uniformInvCDF(u: v2($0, 0), min: v2($0, 1), max: v2($0, 2)) },
            eval4: { SIMDDistributions.uniformInvCDF(u: v4($0, 0), min: v4($0, 1), max: v4($0, 2)) },
            eval8: { SIMDDistributions.uniformInvCDF(u: v8($0, 0), min: v8($0, 1), max: v8($0, 2)) }
        )
    }

    private static func normalCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 2000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_normal_dist_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .normal, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.normalCDF($0.args[0], mean: $0.args[1], std: $0.args[2]) },
            eval2: { SIMDDistributions.normalCDF(v2($0, 0), mean: v2($0, 1), std: v2($0, 2)) },
            eval4: { SIMDDistributions.normalCDF(v4($0, 0), mean: v4($0, 1), std: v4($0, 2)) },
            eval8: { SIMDDistributions.normalCDF(v8($0, 0), mean: v8($0, 1), std: v8($0, 2)) }
        )
    }

    private static func normalInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 50_000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_normal_dist_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .normal, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.normalInvCDF(u: $0.args[0], mean: $0.args[1], std: $0.args[2]) },
            eval2: { SIMDDistributions.normalInvCDF(u: v2($0, 0), mean: v2($0, 1), std: v2($0, 2)) },
            eval4: { SIMDDistributions.normalInvCDF(u: v4($0, 0), mean: v4($0, 1), std: v4($0, 2)) },
            eval8: { SIMDDistributions.normalInvCDF(u: v8($0, 0), mean: v8($0, 1), std: v8($0, 2)) }
        )
    }

    private static func triangularCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_triangular_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .triangular, kind: .cdf, count: $0) },
            eval1: { pt in
                SIMDDistributions.triangularCDF(pt.args[0], min: pt.args[1], mode: pt.args[2], max: pt.args[3])
            },
            eval2: { SIMDDistributions.triangularCDF(v2($0, 0), min: v2($0, 1), mode: v2($0, 2), max: v2($0, 3)) },
            eval4: { SIMDDistributions.triangularCDF(v4($0, 0), min: v4($0, 1), mode: v4($0, 2), max: v4($0, 3)) },
            eval8: { SIMDDistributions.triangularCDF(v8($0, 0), min: v8($0, 1), mode: v8($0, 2), max: v8($0, 3)) }
        )
    }

    private static func triangularInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 15_000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_triangular_inv_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .triangular, kind: .invCDF, count: $0) },
            eval1: { pt in
                SIMDDistributions.triangularInvCDF(u: pt.args[0], min: pt.args[1], mode: pt.args[2], max: pt.args[3])
            },
            eval2: { pts in
                SIMDDistributions.triangularInvCDF(u: v2(pts, 0), min: v2(pts, 1), mode: v2(pts, 2), max: v2(pts, 3))
            },
            eval4: { pts in
                SIMDDistributions.triangularInvCDF(u: v4(pts, 0), min: v4(pts, 1), mode: v4(pts, 2), max: v4(pts, 3))
            },
            eval8: { SIMDDistributions.triangularInvCDF(u: v8($0, 0), min: v8($0, 1), mode: v8($0, 2), max: v8($0, 3)) }
        )
    }

    private static func pertCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_pert_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .pert, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.pertCDF($0.args[0], min: $0.args[1], mode: $0.args[2], max: $0.args[3]) },
            eval2: { SIMDDistributions.pertCDF(v2($0, 0), min: v2($0, 1), mode: v2($0, 2), max: v2($0, 3)) },
            eval4: { SIMDDistributions.pertCDF(v4($0, 0), min: v4($0, 1), mode: v4($0, 2), max: v4($0, 3)) },
            eval8: { SIMDDistributions.pertCDF(v8($0, 0), min: v8($0, 1), mode: v8($0, 2), max: v8($0, 3)) }
        )
    }

    private static func pertInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 40_000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_pert_inv_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .pert, kind: .invCDF, count: $0) },
            eval1: { pt in
                SIMDDistributions.pertInvCDF(u: pt.args[0], min: pt.args[1], mode: pt.args[2], max: pt.args[3])
            },
            eval2: { SIMDDistributions.pertInvCDF(u: v2($0, 0), min: v2($0, 1), mode: v2($0, 2), max: v2($0, 3)) },
            eval4: { SIMDDistributions.pertInvCDF(u: v4($0, 0), min: v4($0, 1), mode: v4($0, 2), max: v4($0, 3)) },
            eval8: { SIMDDistributions.pertInvCDF(u: v8($0, 0), min: v8($0, 1), mode: v8($0, 2), max: v8($0, 3)) }
        )
    }

    private static func logNormalCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 5000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_lognormal_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .logNormal, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.logNormalCDF($0.args[0], mu: $0.args[1], sigma: $0.args[2]) },
            eval2: { SIMDDistributions.logNormalCDF(v2($0, 0), mu: v2($0, 1), sigma: v2($0, 2)) },
            eval4: { SIMDDistributions.logNormalCDF(v4($0, 0), mu: v4($0, 1), sigma: v4($0, 2)) },
            eval8: { SIMDDistributions.logNormalCDF(v8($0, 0), mu: v8($0, 1), sigma: v8($0, 2)) }
        )
    }

    private static func logNormalInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 32,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_lognormal_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .logNormal, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.logNormalInvCDF(u: $0.args[0], mu: $0.args[1], sigma: $0.args[2]) },
            eval2: { SIMDDistributions.logNormalInvCDF(u: v2($0, 0), mu: v2($0, 1), sigma: v2($0, 2)) },
            eval4: { SIMDDistributions.logNormalInvCDF(u: v4($0, 0), mu: v4($0, 1), sigma: v4($0, 2)) },
            eval8: { SIMDDistributions.logNormalInvCDF(u: v8($0, 0), mu: v8($0, 1), sigma: v8($0, 2)) }
        )
    }
}

// MARK: - Continuous Profiles (StudentT, Beta, Gamma, Exponential)

extension DistributionAuditProfiles {
    private static func studentTCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 100_000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_student_t_dist_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .studentT, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.studentTCDF($0.args[0], df: $0.args[1], loc: $0.args[2], scale: $0.args[3]) },
            eval2: { SIMDDistributions.studentTCDF(v2($0, 0), df: v2($0, 1), loc: v2($0, 2), scale: v2($0, 3)) },
            eval4: { SIMDDistributions.studentTCDF(v4($0, 0), df: v4($0, 1), loc: v4($0, 2), scale: v4($0, 3)) },
            eval8: { SIMDDistributions.studentTCDF(v8($0, 0), df: v8($0, 1), loc: v8($0, 2), scale: v8($0, 3)) }
        )
    }

    private static func studentTInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 50_000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_student_t_dist_inv_cdf($0.args[0], $0.args[1], $0.args[2], $0.args[3]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .studentT, kind: .invCDF, count: $0) },
            eval1: { pt in
                SIMDDistributions.studentTInvCDF(u: pt.args[0], df: pt.args[1], loc: pt.args[2], scale: pt.args[3])
            },
            eval2: { SIMDDistributions.studentTInvCDF(u: v2($0, 0), df: v2($0, 1), loc: v2($0, 2), scale: v2($0, 3)) },
            eval4: { SIMDDistributions.studentTInvCDF(u: v4($0, 0), df: v4($0, 1), loc: v4($0, 2), scale: v4($0, 3)) },
            eval8: { SIMDDistributions.studentTInvCDF(u: v8($0, 0), df: v8($0, 1), loc: v8($0, 2), scale: v8($0, 3)) }
        )
    }

    private static func betaCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_reg_incomplete_beta($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .beta, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.betaCDF($0.args[0], alpha: $0.args[1], beta: $0.args[2]) },
            eval2: { SIMDDistributions.betaCDF(v2($0, 0), alpha: v2($0, 1), beta: v2($0, 2)) },
            eval4: { SIMDDistributions.betaCDF(v4($0, 0), alpha: v4($0, 1), beta: v4($0, 2)) },
            eval8: { SIMDDistributions.betaCDF(v8($0, 0), alpha: v8($0, 1), beta: v8($0, 2)) }
        )
    }

    private static func betaInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 2000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_beta_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .beta, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.betaInvCDF(u: $0.args[0], alpha: $0.args[1], beta: $0.args[2]) },
            eval2: { SIMDDistributions.betaInvCDF(u: v2($0, 0), alpha: v2($0, 1), beta: v2($0, 2)) },
            eval4: { SIMDDistributions.betaInvCDF(u: v4($0, 0), alpha: v4($0, 1), beta: v4($0, 2)) },
            eval8: { SIMDDistributions.betaInvCDF(u: v8($0, 0), alpha: v8($0, 1), beta: v8($0, 2)) }
        )
    }

    private static func gammaCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 5000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_gamma_dist_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .gamma, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.gammaCDF($0.args[0], shape: $0.args[1], scale: $0.args[2]) },
            eval2: { SIMDDistributions.gammaCDF(v2($0, 0), shape: v2($0, 1), scale: v2($0, 2)) },
            eval4: { SIMDDistributions.gammaCDF(v4($0, 0), shape: v4($0, 1), scale: v4($0, 2)) },
            eval8: { SIMDDistributions.gammaCDF(v8($0, 0), shape: v8($0, 1), scale: v8($0, 2)) }
        )
    }

    private static func gammaInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 2000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_gamma_dist_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .gamma, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.gammaInvCDF(u: $0.args[0], shape: $0.args[1], scale: $0.args[2]) },
            eval2: { SIMDDistributions.gammaInvCDF(u: v2($0, 0), shape: v2($0, 1), scale: v2($0, 2)) },
            eval4: { SIMDDistributions.gammaInvCDF(u: v4($0, 0), shape: v4($0, 1), scale: v4($0, 2)) },
            eval8: { SIMDDistributions.gammaInvCDF(u: v8($0, 0), shape: v8($0, 1), scale: v8($0, 2)) }
        )
    }

    private static func exponentialCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_exponential_cdf($0.args[0], $0.args[1]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .exponential, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.exponentialCDF($0.args[0], rate: $0.args[1]) },
            eval2: { SIMDDistributions.exponentialCDF(v2($0, 0), rate: v2($0, 1)) },
            eval4: { SIMDDistributions.exponentialCDF(v4($0, 0), rate: v4($0, 1)) },
            eval8: { SIMDDistributions.exponentialCDF(v8($0, 0), rate: v8($0, 1)) }
        )
    }

    private static func exponentialInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_exponential_inv_cdf($0.args[0], $0.args[1]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .exponential, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.exponentialInvCDF(u: $0.args[0], rate: $0.args[1]) },
            eval2: { SIMDDistributions.exponentialInvCDF(u: v2($0, 0), rate: v2($0, 1)) },
            eval4: { SIMDDistributions.exponentialInvCDF(u: v4($0, 0), rate: v4($0, 1)) },
            eval8: { SIMDDistributions.exponentialInvCDF(u: v8($0, 0), rate: v8($0, 1)) }
        )
    }
}

// MARK: - Discrete Profiles

extension DistributionAuditProfiles {
    private static func bernoulliCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_bernoulli_cdf($0.args[0], $0.args[1]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .bernoulli, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.bernoulliCDF($0.args[0], probability: $0.args[1]) },
            eval2: { SIMDDistributions.bernoulliCDF(v2($0, 0), probability: v2($0, 1)) },
            eval4: { SIMDDistributions.bernoulliCDF(v4($0, 0), probability: v4($0, 1)) },
            eval8: { SIMDDistributions.bernoulliCDF(v8($0, 0), probability: v8($0, 1)) }
        )
    }

    private static func bernoulliInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_bernoulli_inv_cdf($0.args[0], $0.args[1]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { _ in 1.0 - pt.args[1] }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .bernoulli, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.bernoulliInvCDF(u: $0.args[0], probability: $0.args[1]) },
            eval2: { SIMDDistributions.bernoulliInvCDF(u: v2($0, 0), probability: v2($0, 1)) },
            eval4: { SIMDDistributions.bernoulliInvCDF(u: v4($0, 0), probability: v4($0, 1)) },
            eval8: { SIMDDistributions.bernoulliInvCDF(u: v8($0, 0), probability: v8($0, 1)) }
        )
    }

    private static func categoricalCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { pt in
                pt.weights.withUnsafeBufferPointer { wPtr in
                    pt.values.withUnsafeBufferPointer { vPtr in
                        stat_mpfr_categorical_cdf(
                            pt.args[0], wPtr.baseAddress, vPtr.baseAddress, Int32(pt.weights.count))
                    }
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .categorical, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.categoricalCDF($0.args[0], weights: $0.weights, values: $0.values) },
            eval2: { pts in
                let w = (0..<3).map { i in SIMD2(pts[0].weights[i], pts[1].weights[i]) }
                let v = (0..<3).map { i in SIMD2(pts[0].values[i], pts[1].values[i]) }
                return SIMDDistributions.categoricalCDF(v2(pts, 0), weights: w, values: v)
            },
            eval4: { pts in
                let w = (0..<3).map { i in
                    SIMD4(pts[0].weights[i], pts[1].weights[i], pts[2].weights[i], pts[3].weights[i])
                }
                let v = (0..<3).map { i in SIMD4(pts[0].values[i], pts[1].values[i], pts[2].values[i], pts[3].values[i])
                }
                return SIMDDistributions.categoricalCDF(v4(pts, 0), weights: w, values: v)
            },
            eval8: { pts in
                let w = (0..<3).map { i in SIMD8((0..<8).map { pts[$0].weights[i] }) }
                let v = (0..<3).map { i in SIMD8((0..<8).map { pts[$0].values[i] }) }
                return SIMDDistributions.categoricalCDF(v8(pts, 0), weights: w, values: v)
            }
        )
    }

    private static func categoricalInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { pt in
                pt.weights.withUnsafeBufferPointer { wPtr in
                    pt.values.withUnsafeBufferPointer { vPtr in
                        stat_mpfr_categorical_inv_cdf(
                            pt.args[0], wPtr.baseAddress, vPtr.baseAddress, Int32(pt.weights.count))
                    }
                }
            },
            discreteBoundaryCheck: { pt, actual, expected in
                guard actual.isFinite, expected.isFinite, actual != expected else { return false }
                let total = pt.weights.reduce(0.0, +)
                let target = pt.args[0] * total
                var running = 0.0
                for w in pt.weights.dropLast() {
                    running += w
                    if Swift.abs(target - running) <= 1.0e-11 * total { return true }
                }
                return false
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .categorical, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.categoricalInvCDF(u: $0.args[0], weights: $0.weights, values: $0.values) },
            eval2: { pts in
                let w = (0..<3).map { i in SIMD2(pts[0].weights[i], pts[1].weights[i]) }
                let v = (0..<3).map { i in SIMD2(pts[0].values[i], pts[1].values[i]) }
                return SIMDDistributions.categoricalInvCDF(u: v2(pts, 0), weights: w, values: v)
            },
            eval4: { pts in
                let w = (0..<3).map { i in
                    SIMD4(pts[0].weights[i], pts[1].weights[i], pts[2].weights[i], pts[3].weights[i])
                }
                let v = (0..<3).map { i in SIMD4(pts[0].values[i], pts[1].values[i], pts[2].values[i], pts[3].values[i])
                }
                return SIMDDistributions.categoricalInvCDF(u: v4(pts, 0), weights: w, values: v)
            },
            eval8: { pts in
                let w = (0..<3).map { i in SIMD8((0..<8).map { pts[$0].weights[i] }) }
                let v = (0..<3).map { i in SIMD8((0..<8).map { pts[$0].values[i] }) }
                return SIMDDistributions.categoricalInvCDF(u: v8(pts, 0), weights: w, values: v)
            }
        )
    }

    private static func discreteUniformCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 16,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_discrete_uniform_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .discreteUniform, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.discreteUniformCDF($0.args[0], min: $0.args[1], max: $0.args[2]) },
            eval2: { SIMDDistributions.discreteUniformCDF(v2($0, 0), min: v2($0, 1), max: v2($0, 2)) },
            eval4: { SIMDDistributions.discreteUniformCDF(v4($0, 0), min: v4($0, 1), max: v4($0, 2)) },
            eval8: { SIMDDistributions.discreteUniformCDF(v8($0, 0), min: v8($0, 1), max: v8($0, 2)) }
        )
    }

    private static func discreteUniformInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_discrete_uniform_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { k in
                    stat_mpfr_discrete_uniform_cdf(Double(k), pt.args[1], pt.args[2])
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .discreteUniform, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.discreteUniformInvCDF(u: $0.args[0], min: $0.args[1], max: $0.args[2]) },
            eval2: { SIMDDistributions.discreteUniformInvCDF(u: v2($0, 0), min: v2($0, 1), max: v2($0, 2)) },
            eval4: { SIMDDistributions.discreteUniformInvCDF(u: v4($0, 0), min: v4($0, 1), max: v4($0, 2)) },
            eval8: { SIMDDistributions.discreteUniformInvCDF(u: v8($0, 0), min: v8($0, 1), max: v8($0, 2)) }
        )
    }

    private static func geometricCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 32,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_geometric_cdf($0.args[0], $0.args[1]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .geometric, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.geometricCDF($0.args[0], probability: $0.args[1]) },
            eval2: { SIMDDistributions.geometricCDF(v2($0, 0), probability: v2($0, 1)) },
            eval4: { SIMDDistributions.geometricCDF(v4($0, 0), probability: v4($0, 1)) },
            eval8: { SIMDDistributions.geometricCDF(v8($0, 0), probability: v8($0, 1)) }
        )
    }

    private static func geometricInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_geometric_inv_cdf($0.args[0], $0.args[1]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { k in
                    stat_mpfr_geometric_cdf(Double(k), pt.args[1])
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .geometric, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.geometricInvCDF(u: $0.args[0], probability: $0.args[1]) },
            eval2: { SIMDDistributions.geometricInvCDF(u: v2($0, 0), probability: v2($0, 1)) },
            eval4: { SIMDDistributions.geometricInvCDF(u: v4($0, 0), probability: v4($0, 1)) },
            eval8: { SIMDDistributions.geometricInvCDF(u: v8($0, 0), probability: v8($0, 1)) }
        )
    }

    private static func poissonCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 5000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_poisson_cdf($0.args[0], $0.args[1]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .poisson, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.poissonCDF($0.args[0], rate: $0.args[1]) },
            eval2: { SIMDDistributions.poissonCDF(v2($0, 0), rate: v2($0, 1)) },
            eval4: { SIMDDistributions.poissonCDF(v4($0, 0), rate: v4($0, 1)) },
            eval8: { SIMDDistributions.poissonCDF(v8($0, 0), rate: v8($0, 1)) }
        )
    }

    private static func poissonInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_poisson_inv_cdf($0.args[0], $0.args[1]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { k in
                    stat_mpfr_poisson_cdf(Double(k), pt.args[1])
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .poisson, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.poissonInvCDF(u: $0.args[0], rate: $0.args[1]) },
            eval2: { SIMDDistributions.poissonInvCDF(u: v2($0, 0), rate: v2($0, 1)) },
            eval4: { SIMDDistributions.poissonInvCDF(u: v4($0, 0), rate: v4($0, 1)) },
            eval8: { SIMDDistributions.poissonInvCDF(u: v8($0, 0), rate: v8($0, 1)) }
        )
    }

    private static func negativeBinomialCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_neg_binomial_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .negativeBinomial, kind: .cdf, count: $0) },
            eval1: { pt in
                SIMDDistributions.negativeBinomialCDF(pt.args[0], successes: pt.args[1], probability: pt.args[2])
            },
            eval2: { SIMDDistributions.negativeBinomialCDF(v2($0, 0), successes: v2($0, 1), probability: v2($0, 2)) },
            eval4: { SIMDDistributions.negativeBinomialCDF(v4($0, 0), successes: v4($0, 1), probability: v4($0, 2)) },
            eval8: { SIMDDistributions.negativeBinomialCDF(v8($0, 0), successes: v8($0, 1), probability: v8($0, 2)) }
        )
    }

    private static func negativeBinomialInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_neg_binomial_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { k in
                    stat_mpfr_neg_binomial_cdf(Double(k), pt.args[1], pt.args[2])
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .negativeBinomial, kind: .invCDF, count: $0) },
            eval1: { pt in
                SIMDDistributions.negBinomialInvCDF(u: pt.args[0], successes: pt.args[1], probability: pt.args[2])
            },
            eval2: { SIMDDistributions.negBinomialInvCDF(u: v2($0, 0), successes: v2($0, 1), probability: v2($0, 2)) },
            eval4: { SIMDDistributions.negBinomialInvCDF(u: v4($0, 0), successes: v4($0, 1), probability: v4($0, 2)) },
            eval8: { SIMDDistributions.negBinomialInvCDF(u: v8($0, 0), successes: v8($0, 1), probability: v8($0, 2)) }
        )
    }

    private static func binomialCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 4000,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { stat_mpfr_binomial_cdf($0.args[0], $0.args[1], $0.args[2]) },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .binomial, kind: .cdf, count: $0) },
            eval1: { SIMDDistributions.binomialCDF($0.args[0], trials: $0.args[1], probability: $0.args[2]) },
            eval2: { SIMDDistributions.binomialCDF(v2($0, 0), trials: v2($0, 1), probability: v2($0, 2)) },
            eval4: { SIMDDistributions.binomialCDF(v4($0, 0), trials: v4($0, 1), probability: v4($0, 2)) },
            eval8: { SIMDDistributions.binomialCDF(v8($0, 0), trials: v8($0, 1), probability: v8($0, 2)) }
        )
    }

    private static func binomialInvCDFProfile(_ key: DistributionAuditKey) -> DistributionAuditProfile {
        DistributionAuditProfile(
            key: key,
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { stat_mpfr_binomial_inv_cdf($0.args[0], $0.args[1], $0.args[2]) },
            discreteBoundaryCheck: { pt, actual, expected in
                checkDiscreteStep(actual: actual, expected: expected, u: pt.args[0]) { k in
                    stat_mpfr_binomial_cdf(Double(k), pt.args[1], pt.args[2])
                }
            },
            sampleGenerator: { DistributionDomainSamplers.samples(for: .binomial, kind: .invCDF, count: $0) },
            eval1: { SIMDDistributions.binomialInvCDF(u: $0.args[0], trials: $0.args[1], probability: $0.args[2]) },
            eval2: { SIMDDistributions.binomialInvCDF(u: v2($0, 0), trials: v2($0, 1), probability: v2($0, 2)) },
            eval4: { SIMDDistributions.binomialInvCDF(u: v4($0, 0), trials: v4($0, 1), probability: v4($0, 2)) },
            eval8: { SIMDDistributions.binomialInvCDF(u: v8($0, 0), trials: v8($0, 1), probability: v8($0, 2)) }
        )
    }
}
