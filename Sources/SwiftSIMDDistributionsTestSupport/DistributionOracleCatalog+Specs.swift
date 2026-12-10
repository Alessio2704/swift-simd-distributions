import SwiftSIMDDistributions
import SwiftSIMDMath

// MARK: - Concrete Specs for All 16 Scalar Distributions

extension DistributionOracleCatalog {
    static let uniformSpec = DistributionOracleSpec(
        id: .uniform,
        exactMean: 5.0,
        exactStdDev: (100.0 / 12.0).squareRoot(),
        exactSkewness: 0.0,
        exactExcessKurtosis: -1.2,
        minSupport: 0.0,
        maxSupport: 10.0,
        discreteSupport: nil,
        truncationTwoSided: (2.0, 7.0),
        truncationTail: (8.5, 9.9),
        sampleSIMD2: { SIMDDistributions.uniform(min: .zero, max: SIMD2(repeating: 10.0), using: &$0) },
        sampleSIMD4: { SIMDDistributions.uniform(min: .zero, max: SIMD4(repeating: 10.0), using: &$0) },
        sampleSIMD8: { SIMDDistributions.uniform(min: .zero, max: SIMD8(repeating: 10.0), using: &$0) },
        sampleInvalidSIMD8: { rng in
            SIMDDistributions.uniform(min: SIMD8(repeating: 5.0), max: SIMD8(repeating: 2.0), using: &rng)
        },
        sampleDegenerateSIMD8: { rng in
            (SIMDDistributions.uniform(min: SIMD8(repeating: 4.0), max: SIMD8(repeating: 4.0), using: &rng), 4.0)
        },
        cdfSIMD2: { SIMDDistributions.uniformCDF($0, min: .zero, max: SIMD2(repeating: 10.0)) },
        cdfSIMD4: { SIMDDistributions.uniformCDF($0, min: .zero, max: SIMD4(repeating: 10.0)) },
        cdfSIMD8: { SIMDDistributions.uniformCDF($0, min: .zero, max: SIMD8(repeating: 10.0)) },
        invCDFSIMD2: { SIMDDistributions.uniformInvCDF(u: $0, min: .zero, max: SIMD2(repeating: 10.0)) },
        invCDFSIMD4: { SIMDDistributions.uniformInvCDF(u: $0, min: .zero, max: SIMD4(repeating: 10.0)) },
        invCDFSIMD8: { SIMDDistributions.uniformInvCDF(u: $0, min: .zero, max: SIMD8(repeating: 10.0)) },
        pmf: nil,
        testValues: [-1.0, 0.0, 2.5, 5.0, 9.5, 10.0, 12.0, .nan]
    )

    static let normalSpec = DistributionOracleSpec(
        id: .normal,
        exactMean: 3.0,
        exactStdDev: 2.0,
        exactSkewness: 0.0,
        exactExcessKurtosis: 0.0,
        minSupport: nil,
        maxSupport: nil,
        discreteSupport: nil,
        truncationTwoSided: (1.0, 6.0),
        truncationTail: (7.0, 11.0),  // z in [2.0, 4.0] tail slice!
        sampleSIMD2: { SIMDDistributions.normal(mean: SIMD2(repeating: 3.0), std: SIMD2(repeating: 2.0), using: &$0) },
        sampleSIMD4: { SIMDDistributions.normal(mean: SIMD4(repeating: 3.0), std: SIMD4(repeating: 2.0), using: &$0) },
        sampleSIMD8: { SIMDDistributions.normal(mean: SIMD8(repeating: 3.0), std: SIMD8(repeating: 2.0), using: &$0) },
        sampleInvalidSIMD8: { rng in
            SIMDDistributions.normal(mean: SIMD8(repeating: 3.0), std: SIMD8(repeating: -1.0), using: &rng)
        },
        sampleDegenerateSIMD8: { rng in
            (SIMDDistributions.normal(mean: SIMD8(repeating: 3.0), std: .zero, using: &rng), 3.0)
        },
        cdfSIMD2: { SIMDDistributions.normalCDF($0, mean: SIMD2(repeating: 3.0), std: SIMD2(repeating: 2.0)) },
        cdfSIMD4: { SIMDDistributions.normalCDF($0, mean: SIMD4(repeating: 3.0), std: SIMD4(repeating: 2.0)) },
        cdfSIMD8: { SIMDDistributions.normalCDF($0, mean: SIMD8(repeating: 3.0), std: SIMD8(repeating: 2.0)) },
        invCDFSIMD2: { SIMDDistributions.normalInvCDF(u: $0, mean: SIMD2(repeating: 3.0), std: SIMD2(repeating: 2.0)) },
        invCDFSIMD4: { SIMDDistributions.normalInvCDF(u: $0, mean: SIMD4(repeating: 3.0), std: SIMD4(repeating: 2.0)) },
        invCDFSIMD8: { SIMDDistributions.normalInvCDF(u: $0, mean: SIMD8(repeating: 3.0), std: SIMD8(repeating: 2.0)) },
        pmf: nil,
        testValues: [-4.0, 0.0, 3.0, 5.0, 8.0, -.infinity, .infinity, .nan]
    )

    static let triangularSpec: DistributionOracleSpec = {
        let (a, c, b) = (10.0, 14.0, 22.0)
        let variance = (a * a + c * c + b * b - a * c - a * b - c * b) / 18.0
        let skewNum = 2.0.squareRoot() * (a + b - 2.0 * c) * (2.0 * a - b - c) * (a - 2.0 * b + c)
        let skewDen = 5.0 * StatQualityMetrics.pow(a * a + b * b + c * c - a * b - a * c - b * c, 1.5)
        return DistributionOracleSpec(
            id: .triangular,
            exactMean: (a + c + b) / 3.0,
            exactStdDev: variance.squareRoot(),
            exactSkewness: skewNum / skewDen,
            exactExcessKurtosis: -0.6,
            minSupport: a,
            maxSupport: b,
            discreteSupport: nil,
            truncationTwoSided: (12.0, 18.0),
            truncationTail: (19.0, 21.5),
            sampleSIMD2: { rng in
                SIMDDistributions.triangular(
                    min: SIMD2(repeating: 10.0), mode: SIMD2(repeating: 14.0), max: SIMD2(repeating: 22.0), using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.triangular(
                    min: SIMD4(repeating: 10.0), mode: SIMD4(repeating: 14.0), max: SIMD4(repeating: 22.0), using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.triangular(
                    min: SIMD8(repeating: 10.0), mode: SIMD8(repeating: 14.0), max: SIMD8(repeating: 22.0), using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.triangular(
                    min: SIMD8(repeating: 15.0), mode: SIMD8(repeating: 14.0), max: SIMD8(repeating: 22.0), using: &rng)
            },
            sampleDegenerateSIMD8: { rng in
                (
                    SIMDDistributions.triangular(
                        min: SIMD8(repeating: 12.0), mode: SIMD8(repeating: 12.0), max: SIMD8(repeating: 12.0),
                        using: &rng),
                    12.0
                )
            },
            cdfSIMD2: { val in
                SIMDDistributions.triangularCDF(
                    val, min: SIMD2(repeating: 10.0), mode: SIMD2(repeating: 14.0), max: SIMD2(repeating: 22.0))
            },
            cdfSIMD4: { val in
                SIMDDistributions.triangularCDF(
                    val, min: SIMD4(repeating: 10.0), mode: SIMD4(repeating: 14.0), max: SIMD4(repeating: 22.0))
            },
            cdfSIMD8: { val in
                SIMDDistributions.triangularCDF(
                    val, min: SIMD8(repeating: 10.0), mode: SIMD8(repeating: 14.0), max: SIMD8(repeating: 22.0))
            },
            invCDFSIMD2: { val in
                SIMDDistributions.triangularInvCDF(
                    u: val, min: SIMD2(repeating: 10.0), mode: SIMD2(repeating: 14.0), max: SIMD2(repeating: 22.0))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.triangularInvCDF(
                    u: val, min: SIMD4(repeating: 10.0), mode: SIMD4(repeating: 14.0), max: SIMD4(repeating: 22.0))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.triangularInvCDF(
                    u: val, min: SIMD8(repeating: 10.0), mode: SIMD8(repeating: 14.0), max: SIMD8(repeating: 22.0))
            },
            pmf: nil,
            testValues: [9.0, 10.0, 12.0, 14.0, 18.0, 22.0, 25.0, .nan]
        )
    }()

    static let pertSpec: DistributionOracleSpec = {
        let m = betaMoments(alpha: 2.0, beta: 4.0)
        return DistributionOracleSpec(
            id: .pert,
            exactMean: 2.0 + 12.0 * m.mean,
            exactStdDev: 12.0 * m.variance.squareRoot(),
            exactSkewness: m.skewness,
            exactExcessKurtosis: m.excessKurtosis,
            minSupport: 2.0,
            maxSupport: 14.0,
            discreteSupport: nil,
            truncationTwoSided: (4.0, 9.0),
            truncationTail: (10.0, 13.0),
            sampleSIMD2: { rng in
                SIMDDistributions.pert(
                    min: SIMD2(repeating: 2.0), mode: SIMD2(repeating: 5.0), max: SIMD2(repeating: 14.0), using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.pert(
                    min: SIMD4(repeating: 2.0), mode: SIMD4(repeating: 5.0), max: SIMD4(repeating: 14.0), using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.pert(
                    min: SIMD8(repeating: 2.0), mode: SIMD8(repeating: 5.0), max: SIMD8(repeating: 14.0), using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.pert(
                    min: SIMD8(repeating: 2.0), mode: SIMD8(repeating: 15.0), max: SIMD8(repeating: 14.0), using: &rng)
            },
            sampleDegenerateSIMD8: { rng in
                (
                    SIMDDistributions.pert(
                        min: SIMD8(repeating: 5.0), mode: SIMD8(repeating: 5.0), max: SIMD8(repeating: 5.0), using: &rng
                    ),
                    5.0
                )
            },
            cdfSIMD2: { val in
                SIMDDistributions.pertCDF(
                    val, min: SIMD2(repeating: 2.0), mode: SIMD2(repeating: 5.0), max: SIMD2(repeating: 14.0))
            },
            cdfSIMD4: { val in
                SIMDDistributions.pertCDF(
                    val, min: SIMD4(repeating: 2.0), mode: SIMD4(repeating: 5.0), max: SIMD4(repeating: 14.0))
            },
            cdfSIMD8: { val in
                SIMDDistributions.pertCDF(
                    val, min: SIMD8(repeating: 2.0), mode: SIMD8(repeating: 5.0), max: SIMD8(repeating: 14.0))
            },
            invCDFSIMD2: { val in
                SIMDDistributions.pertInvCDF(
                    u: val, min: SIMD2(repeating: 2.0), mode: SIMD2(repeating: 5.0), max: SIMD2(repeating: 14.0))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.pertInvCDF(
                    u: val, min: SIMD4(repeating: 2.0), mode: SIMD4(repeating: 5.0), max: SIMD4(repeating: 14.0))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.pertInvCDF(
                    u: val, min: SIMD8(repeating: 2.0), mode: SIMD8(repeating: 5.0), max: SIMD8(repeating: 14.0))
            },
            pmf: nil,
            testValues: [1.0, 2.0, 4.0, 5.0, 9.0, 14.0, 16.0, .nan]
        )
    }()

    static let logNormalSpec: DistributionOracleSpec = {
        let (mu, sigma) = (0.2, 0.4)
        let s2 = sigma * sigma
        let es2 = StatQualityMetrics.exp(s2)
        let mean = StatQualityMetrics.exp(mu + 0.5 * s2)
        let variance = (es2 - 1.0) * StatQualityMetrics.exp(2.0 * mu + s2)
        let skew = (es2 + 2.0) * (es2 - 1.0).squareRoot()
        let kurt =
            StatQualityMetrics.exp(4.0 * s2) + 2.0 * StatQualityMetrics.exp(3.0 * s2) + 3.0
            * StatQualityMetrics.exp(2.0 * s2) - 6.0
        return DistributionOracleSpec(
            id: .logNormal,
            exactMean: mean,
            exactStdDev: variance.squareRoot(),
            exactSkewness: skew,
            exactExcessKurtosis: kurt,
            minSupport: 0.0,
            maxSupport: nil,
            discreteSupport: nil,
            truncationTwoSided: (0.8, 2.0),
            truncationTail: (2.5, 5.0),
            sampleSIMD2: { rng in
                SIMDDistributions.logNormal(mu: SIMD2(repeating: 0.2), sigma: SIMD2(repeating: 0.4), using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.logNormal(mu: SIMD4(repeating: 0.2), sigma: SIMD4(repeating: 0.4), using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.logNormal(mu: SIMD8(repeating: 0.2), sigma: SIMD8(repeating: 0.4), using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.logNormal(mu: SIMD8(repeating: 0.2), sigma: SIMD8(repeating: -0.4), using: &rng)
            },
            sampleDegenerateSIMD8: { rng in
                (SIMDDistributions.logNormal(mu: .zero, sigma: .zero, using: &rng), 1.0)
            },
            cdfSIMD2: { SIMDDistributions.logNormalCDF($0, mu: SIMD2(repeating: 0.2), sigma: SIMD2(repeating: 0.4)) },
            cdfSIMD4: { SIMDDistributions.logNormalCDF($0, mu: SIMD4(repeating: 0.2), sigma: SIMD4(repeating: 0.4)) },
            cdfSIMD8: { SIMDDistributions.logNormalCDF($0, mu: SIMD8(repeating: 0.2), sigma: SIMD8(repeating: 0.4)) },
            invCDFSIMD2: { val in
                SIMDDistributions.logNormalInvCDF(u: val, mu: SIMD2(repeating: 0.2), sigma: SIMD2(repeating: 0.4))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.logNormalInvCDF(u: val, mu: SIMD4(repeating: 0.2), sigma: SIMD4(repeating: 0.4))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.logNormalInvCDF(u: val, mu: SIMD8(repeating: 0.2), sigma: SIMD8(repeating: 0.4))
            },
            pmf: nil,
            testValues: [-0.5, 0.0, 0.5, 1.0, 1.5, 3.0, 10.0, .nan]
        )
    }()

    static let studentTSpec = DistributionOracleSpec(
        id: .studentT,
        exactMean: 0.0,
        exactStdDev: (10.0 / 8.0).squareRoot(),
        exactSkewness: 0.0,
        exactExcessKurtosis: 1.0,
        minSupport: nil,
        maxSupport: nil,
        discreteSupport: nil,
        truncationTwoSided: (-1.5, 2.0),
        truncationTail: (2.2, 5.0),
        sampleSIMD2: { SIMDDistributions.studentT(df: SIMD2(repeating: 10.0), using: &$0) },
        sampleSIMD4: { SIMDDistributions.studentT(df: SIMD4(repeating: 10.0), using: &$0) },
        sampleSIMD8: { SIMDDistributions.studentT(df: SIMD8(repeating: 10.0), using: &$0) },
        sampleInvalidSIMD8: { SIMDDistributions.studentT(df: SIMD8(repeating: 0.0), using: &$0) },
        sampleDegenerateSIMD8: { rng in
            (
                SIMDDistributions.studentT(
                    df: SIMD8(repeating: 5.0), loc: SIMD8(repeating: 2.0), scale: .zero, using: &rng),
                2.0
            )
        },
        cdfSIMD2: { SIMDDistributions.studentTCDF($0, df: SIMD2(repeating: 10.0)) },
        cdfSIMD4: { SIMDDistributions.studentTCDF($0, df: SIMD4(repeating: 10.0)) },
        cdfSIMD8: { SIMDDistributions.studentTCDF($0, df: SIMD8(repeating: 10.0)) },
        invCDFSIMD2: { SIMDDistributions.studentTInvCDF(u: $0, df: SIMD2(repeating: 10.0)) },
        invCDFSIMD4: { SIMDDistributions.studentTInvCDF(u: $0, df: SIMD4(repeating: 10.0)) },
        invCDFSIMD8: { SIMDDistributions.studentTInvCDF(u: $0, df: SIMD8(repeating: 10.0)) },
        pmf: nil,
        testValues: [-5.0, -1.5, 0.0, 1.5, 5.0, -.infinity, .infinity, .nan]
    )

    static let betaSpec: DistributionOracleSpec = {
        let m = betaMoments(alpha: 2.0, beta: 5.0)
        return DistributionOracleSpec(
            id: .beta,
            exactMean: m.mean,
            exactStdDev: m.variance.squareRoot(),
            exactSkewness: m.skewness,
            exactExcessKurtosis: m.excessKurtosis,
            minSupport: 0.0,
            maxSupport: 1.0,
            discreteSupport: nil,
            truncationTwoSided: (0.1, 0.5),
            truncationTail: (0.55, 0.9),
            sampleSIMD2: { rng in
                SIMDDistributions.beta(alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0), using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.beta(alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0), using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.beta(alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0), using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.beta(alpha: SIMD8(repeating: -1.0), beta: SIMD8(repeating: 5.0), using: &rng)
            },
            sampleDegenerateSIMD8: nil,
            cdfSIMD2: { SIMDDistributions.betaCDF($0, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0)) },
            cdfSIMD4: { SIMDDistributions.betaCDF($0, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0)) },
            cdfSIMD8: { SIMDDistributions.betaCDF($0, alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0)) },
            invCDFSIMD2: { val in
                SIMDDistributions.betaInvCDF(u: val, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.betaInvCDF(u: val, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.betaInvCDF(u: val, alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0))
            },
            pmf: nil,
            testValues: [-0.2, 0.0, 0.15, 0.3, 0.6, 0.9, 1.0, .nan]
        )
    }()

    static let gammaSpec = DistributionOracleSpec(
        id: .gamma,
        exactMean: 7.5,
        exactStdDev: 18.75.squareRoot(),
        exactSkewness: 2.0 / 3.0.squareRoot(),
        exactExcessKurtosis: 2.0,
        minSupport: 0.0,
        maxSupport: nil,
        discreteSupport: nil,
        truncationTwoSided: (3.0, 12.0),
        truncationTail: (15.0, 30.0),
        sampleSIMD2: { rng in
            SIMDDistributions.gamma(shape: SIMD2(repeating: 3.0), scale: SIMD2(repeating: 2.5), using: &rng)
        },
        sampleSIMD4: { rng in
            SIMDDistributions.gamma(shape: SIMD4(repeating: 3.0), scale: SIMD4(repeating: 2.5), using: &rng)
        },
        sampleSIMD8: { rng in
            SIMDDistributions.gamma(shape: SIMD8(repeating: 3.0), scale: SIMD8(repeating: 2.5), using: &rng)
        },
        sampleInvalidSIMD8: { rng in
            SIMDDistributions.gamma(shape: SIMD8(repeating: 0.0), scale: SIMD8(repeating: 2.5), using: &rng)
        },
        sampleDegenerateSIMD8: nil,
        cdfSIMD2: { SIMDDistributions.gammaCDF($0, shape: SIMD2(repeating: 3.0), scale: SIMD2(repeating: 2.5)) },
        cdfSIMD4: { SIMDDistributions.gammaCDF($0, shape: SIMD4(repeating: 3.0), scale: SIMD4(repeating: 2.5)) },
        cdfSIMD8: { SIMDDistributions.gammaCDF($0, shape: SIMD8(repeating: 3.0), scale: SIMD8(repeating: 2.5)) },
        invCDFSIMD2: { val in
            SIMDDistributions.gammaInvCDF(u: val, shape: SIMD2(repeating: 3.0), scale: SIMD2(repeating: 2.5))
        },
        invCDFSIMD4: { val in
            SIMDDistributions.gammaInvCDF(u: val, shape: SIMD4(repeating: 3.0), scale: SIMD4(repeating: 2.5))
        },
        invCDFSIMD8: { val in
            SIMDDistributions.gammaInvCDF(u: val, shape: SIMD8(repeating: 3.0), scale: SIMD8(repeating: 2.5))
        },
        pmf: nil,
        testValues: [-1.0, 0.0, 2.5, 7.5, 15.0, 30.0, .infinity, .nan]
    )

    static let exponentialSpec = DistributionOracleSpec(
        id: .exponential,
        exactMean: 0.5,
        exactStdDev: 0.5,
        exactSkewness: 2.0,
        exactExcessKurtosis: 6.0,
        minSupport: 0.0,
        maxSupport: nil,
        discreteSupport: nil,
        truncationTwoSided: (0.1, 1.2),
        truncationTail: (1.5, 4.0),
        sampleSIMD2: { SIMDDistributions.exponential(rate: SIMD2(repeating: 2.0), using: &$0) },
        sampleSIMD4: { SIMDDistributions.exponential(rate: SIMD4(repeating: 2.0), using: &$0) },
        sampleSIMD8: { SIMDDistributions.exponential(rate: SIMD8(repeating: 2.0), using: &$0) },
        sampleInvalidSIMD8: { SIMDDistributions.exponential(rate: SIMD8(repeating: -2.0), using: &$0) },
        sampleDegenerateSIMD8: nil,
        cdfSIMD2: { SIMDDistributions.exponentialCDF($0, rate: SIMD2(repeating: 2.0)) },
        cdfSIMD4: { SIMDDistributions.exponentialCDF($0, rate: SIMD4(repeating: 2.0)) },
        cdfSIMD8: { SIMDDistributions.exponentialCDF($0, rate: SIMD8(repeating: 2.0)) },
        invCDFSIMD2: { SIMDDistributions.exponentialInvCDF(u: $0, rate: SIMD2(repeating: 2.0)) },
        invCDFSIMD4: { SIMDDistributions.exponentialInvCDF(u: $0, rate: SIMD4(repeating: 2.0)) },
        invCDFSIMD8: { SIMDDistributions.exponentialInvCDF(u: $0, rate: SIMD8(repeating: 2.0)) },
        pmf: nil,
        testValues: [-0.5, 0.0, 0.25, 0.5, 1.5, 5.0, .infinity, .nan]
    )

    static let bernoulliSpec: DistributionOracleSpec = {
        let p = 0.35
        let q = 1.0 - p
        let v = p * q
        return DistributionOracleSpec(
            id: .bernoulli,
            exactMean: p,
            exactStdDev: v.squareRoot(),
            exactSkewness: (q - p) / v.squareRoot(),
            exactExcessKurtosis: (1.0 - 6.0 * v) / v,
            minSupport: 0.0,
            maxSupport: 1.0,
            discreteSupport: 0...1,
            truncationTwoSided: (0.0, 1.0),
            truncationTail: (1.0, 1.0),
            sampleSIMD2: { SIMDDistributions.bernoulli(probability: SIMD2(repeating: 0.35), using: &$0) },
            sampleSIMD4: { SIMDDistributions.bernoulli(probability: SIMD4(repeating: 0.35), using: &$0) },
            sampleSIMD8: { SIMDDistributions.bernoulli(probability: SIMD8(repeating: 0.35), using: &$0) },
            sampleInvalidSIMD8: { SIMDDistributions.bernoulli(probability: SIMD8(repeating: 1.5), using: &$0) },
            sampleDegenerateSIMD8: { rng in
                (SIMDDistributions.bernoulli(probability: SIMD8(repeating: 1.0), using: &rng), 1.0)
            },
            cdfSIMD2: { SIMDDistributions.bernoulliCDF($0, probability: SIMD2(repeating: 0.35)) },
            cdfSIMD4: { SIMDDistributions.bernoulliCDF($0, probability: SIMD4(repeating: 0.35)) },
            cdfSIMD8: { SIMDDistributions.bernoulliCDF($0, probability: SIMD8(repeating: 0.35)) },
            invCDFSIMD2: { SIMDDistributions.bernoulliInvCDF(u: $0, probability: SIMD2(repeating: 0.35)) },
            invCDFSIMD4: { SIMDDistributions.bernoulliInvCDF(u: $0, probability: SIMD4(repeating: 0.35)) },
            invCDFSIMD8: { SIMDDistributions.bernoulliInvCDF(u: $0, probability: SIMD8(repeating: 0.35)) },
            pmf: { k in k == 0 ? 0.65 : (k == 1 ? 0.35 : 0.0) },
            testValues: [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, -1.0, .nan]
        )
    }()

    static let categoricalSpec: DistributionOracleSpec = {
        let w = [1.0, 3.0, 6.0]
        let v = [10.0, 20.0, 50.0]
        let probs = [0.1, 0.3, 0.6]
        let mean = 37.0
        var m2 = 0.0
        var m3 = 0.0
        var m4 = 0.0
        for (p, val) in zip(probs, v) {
            let d = val - mean
            m2 += p * d * d
            m3 += p * d * d * d
            m4 += p * d * d * d * d
        }
        return DistributionOracleSpec(
            id: .categorical,
            exactMean: mean,
            exactStdDev: m2.squareRoot(),
            exactSkewness: m3 / (m2 * m2.squareRoot()),
            exactExcessKurtosis: m4 / (m2 * m2) - 3.0,
            minSupport: 10.0,
            maxSupport: 50.0,
            discreteSupport: 10...50,
            truncationTwoSided: (15.0, 50.0),
            truncationTail: (20.0, 50.0),
            sampleSIMD2: { rng in
                SIMDDistributions.categorical(
                    weights: w.map { SIMD2(repeating: $0) }, values: v.map { SIMD2(repeating: $0) }, using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.categorical(
                    weights: w.map { SIMD4(repeating: $0) }, values: v.map { SIMD4(repeating: $0) }, using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.categorical(
                    weights: w.map { SIMD8(repeating: $0) }, values: v.map { SIMD8(repeating: $0) }, using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.categorical(
                    weights: [SIMD8(repeating: -1.0), SIMD8(repeating: 2.0)],
                    values: [SIMD8(repeating: 1.0), SIMD8(repeating: 2.0)],
                    using: &rng)
            },
            sampleDegenerateSIMD8: { rng in
                (
                    SIMDDistributions.categorical(
                        weights: [SIMD8(repeating: 3.0)], values: [SIMD8(repeating: 42.0)], using: &rng),
                    42.0
                )
            },
            cdfSIMD2: { val in
                SIMDDistributions.categoricalCDF(
                    val, weights: w.map { SIMD2(repeating: $0) }, values: v.map { SIMD2(repeating: $0) })
            },
            cdfSIMD4: { val in
                SIMDDistributions.categoricalCDF(
                    val, weights: w.map { SIMD4(repeating: $0) }, values: v.map { SIMD4(repeating: $0) })
            },
            cdfSIMD8: { val in
                SIMDDistributions.categoricalCDF(
                    val, weights: w.map { SIMD8(repeating: $0) }, values: v.map { SIMD8(repeating: $0) })
            },
            invCDFSIMD2: { val in
                SIMDDistributions.categoricalInvCDF(
                    u: val, weights: w.map { SIMD2(repeating: $0) }, values: v.map { SIMD2(repeating: $0) })
            },
            invCDFSIMD4: { val in
                SIMDDistributions.categoricalInvCDF(
                    u: val, weights: w.map { SIMD4(repeating: $0) }, values: v.map { SIMD4(repeating: $0) })
            },
            invCDFSIMD8: { val in
                SIMDDistributions.categoricalInvCDF(
                    u: val, weights: w.map { SIMD8(repeating: $0) }, values: v.map { SIMD8(repeating: $0) })
            },
            pmf: { k in k == 10 ? 0.1 : (k == 20 ? 0.3 : (k == 50 ? 0.6 : 0.0)) },
            testValues: [5.0, 10.0, 15.0, 20.0, 35.0, 50.0, 60.0, .nan]
        )
    }()

    static let discreteUniformSpec = DistributionOracleSpec(
        id: .discreteUniform,
        exactMean: 4.5,
        exactStdDev: (35.0 / 12.0).squareRoot(),
        exactSkewness: 0.0,
        exactExcessKurtosis: -1.2 * 37.0 / 35.0,
        minSupport: 2.0,
        maxSupport: 7.0,
        discreteSupport: 2...7,
        truncationTwoSided: (3.0, 6.0),
        truncationTail: (6.0, 7.0),
        sampleSIMD2: { rng in
            SIMDDistributions.discreteUniform(min: SIMD2(repeating: 2.0), max: SIMD2(repeating: 7.0), using: &rng)
        },
        sampleSIMD4: { rng in
            SIMDDistributions.discreteUniform(min: SIMD4(repeating: 2.0), max: SIMD4(repeating: 7.0), using: &rng)
        },
        sampleSIMD8: { rng in
            SIMDDistributions.discreteUniform(min: SIMD8(repeating: 2.0), max: SIMD8(repeating: 7.0), using: &rng)
        },
        sampleInvalidSIMD8: { rng in
            SIMDDistributions.discreteUniform(min: SIMD8(repeating: 2.5), max: SIMD8(repeating: 7.0), using: &rng)
        },
        sampleDegenerateSIMD8: { rng in
            (
                SIMDDistributions.discreteUniform(
                    min: SIMD8(repeating: 4.0), max: SIMD8(repeating: 4.0), using: &rng),
                4.0
            )
        },
        cdfSIMD2: { val in
            SIMDDistributions.discreteUniformCDF(val, min: SIMD2(repeating: 2.0), max: SIMD2(repeating: 7.0))
        },
        cdfSIMD4: { val in
            SIMDDistributions.discreteUniformCDF(val, min: SIMD4(repeating: 2.0), max: SIMD4(repeating: 7.0))
        },
        cdfSIMD8: { val in
            SIMDDistributions.discreteUniformCDF(val, min: SIMD8(repeating: 2.0), max: SIMD8(repeating: 7.0))
        },
        invCDFSIMD2: { val in
            SIMDDistributions.discreteUniformInvCDF(u: val, min: SIMD2(repeating: 2.0), max: SIMD2(repeating: 7.0))
        },
        invCDFSIMD4: { val in
            SIMDDistributions.discreteUniformInvCDF(u: val, min: SIMD4(repeating: 2.0), max: SIMD4(repeating: 7.0))
        },
        invCDFSIMD8: { val in
            SIMDDistributions.discreteUniformInvCDF(u: val, min: SIMD8(repeating: 2.0), max: SIMD8(repeating: 7.0))
        },
        pmf: { k in (2...7).contains(k) ? (1.0 / 6.0) : 0.0 },
        testValues: [1.0, 2.0, 3.5, 5.0, 7.0, 8.0, 0.0, .nan]
    )

    static let geometricSpec: DistributionOracleSpec = {
        let p = 0.3
        let q = 1.0 - p
        let v = q / (p * p)
        return DistributionOracleSpec(
            id: .geometric,
            exactMean: q / p,
            exactStdDev: v.squareRoot(),
            exactSkewness: (2.0 - p) / q.squareRoot(),
            exactExcessKurtosis: 6.0 + (p * p) / q,
            minSupport: 0.0,
            maxSupport: nil,
            discreteSupport: 0...40,
            truncationTwoSided: (1.0, 5.0),
            truncationTail: (6.0, 15.0),
            sampleSIMD2: { SIMDDistributions.geometric(probability: SIMD2(repeating: 0.3), using: &$0) },
            sampleSIMD4: { SIMDDistributions.geometric(probability: SIMD4(repeating: 0.3), using: &$0) },
            sampleSIMD8: { SIMDDistributions.geometric(probability: SIMD8(repeating: 0.3), using: &$0) },
            sampleInvalidSIMD8: { SIMDDistributions.geometric(probability: SIMD8(repeating: 0.0), using: &$0) },
            sampleDegenerateSIMD8: { rng in
                (SIMDDistributions.geometric(probability: SIMD8(repeating: 1.0), using: &rng), 0.0)
            },
            cdfSIMD2: { SIMDDistributions.geometricCDF($0, probability: SIMD2(repeating: 0.3)) },
            cdfSIMD4: { SIMDDistributions.geometricCDF($0, probability: SIMD4(repeating: 0.3)) },
            cdfSIMD8: { SIMDDistributions.geometricCDF($0, probability: SIMD8(repeating: 0.3)) },
            invCDFSIMD2: { SIMDDistributions.geometricInvCDF(u: $0, probability: SIMD2(repeating: 0.3)) },
            invCDFSIMD4: { SIMDDistributions.geometricInvCDF(u: $0, probability: SIMD4(repeating: 0.3)) },
            invCDFSIMD8: { SIMDDistributions.geometricInvCDF(u: $0, probability: SIMD8(repeating: 0.3)) },
            pmf: { k in k < 0 ? 0.0 : StatQualityMetrics.pow(0.7, Double(k)) * 0.3 },
            testValues: [-1.0, 0.0, 1.0, 2.5, 5.0, 10.0, 20.0, .nan]
        )
    }()

    static let poissonSpec: DistributionOracleSpec = {
        let lam = 4.5
        return DistributionOracleSpec(
            id: .poisson,
            exactMean: lam,
            exactStdDev: lam.squareRoot(),
            exactSkewness: 1.0 / lam.squareRoot(),
            exactExcessKurtosis: 1.0 / lam,
            minSupport: 0.0,
            maxSupport: nil,
            discreteSupport: 0...25,
            truncationTwoSided: (2.0, 8.0),
            truncationTail: (9.0, 16.0),
            sampleSIMD2: { SIMDDistributions.poisson2(rate: 4.5, using: &$0) },
            sampleSIMD4: { SIMDDistributions.poisson4(rate: 4.5, using: &$0) },
            sampleSIMD8: { SIMDDistributions.poisson8(rate: 4.5, using: &$0) },
            sampleInvalidSIMD8: { SIMDDistributions.poisson8(rate: -1.0, using: &$0) },
            sampleDegenerateSIMD8: { (SIMDDistributions.poisson8(rate: 0.0, using: &$0), 0.0) },
            cdfSIMD2: { SIMDDistributions.poissonCDF($0, rate: SIMD2(repeating: 4.5)) },
            cdfSIMD4: { SIMDDistributions.poissonCDF($0, rate: SIMD4(repeating: 4.5)) },
            cdfSIMD8: { SIMDDistributions.poissonCDF($0, rate: SIMD8(repeating: 4.5)) },
            invCDFSIMD2: { SIMDDistributions.poissonInvCDF(u: $0, rate: SIMD2(repeating: 4.5)) },
            invCDFSIMD4: { SIMDDistributions.poissonInvCDF(u: $0, rate: SIMD4(repeating: 4.5)) },
            invCDFSIMD8: { SIMDDistributions.poissonInvCDF(u: $0, rate: SIMD8(repeating: 4.5)) },
            pmf: { k in
                guard k >= 0 else { return 0.0 }
                return StatQualityMetrics.exp(
                    -lam + Double(k) * StatQualityMetrics.log(lam) - StatQualityMetrics.logGamma(Double(k) + 1.0))
            },
            testValues: [-1.0, 0.0, 2.0, 4.0, 7.0, 12.0, 20.0, .nan]
        )
    }()

    static let negBinomialSpec: DistributionOracleSpec = {
        let (r, p) = (5.0, 0.4)
        let q = 1.0 - p
        let mean = r * q / p
        let v = r * q / (p * p)
        return DistributionOracleSpec(
            id: .negativeBinomial,
            exactMean: mean,
            exactStdDev: v.squareRoot(),
            exactSkewness: (2.0 - p) / (r * q).squareRoot(),
            exactExcessKurtosis: 6.0 / r + (p * p) / (r * q),
            minSupport: 0.0,
            maxSupport: nil,
            discreteSupport: 0...40,
            truncationTwoSided: (3.0, 12.0),
            truncationTail: (14.0, 25.0),
            sampleSIMD2: { rng in
                SIMDDistributions.negativeBinomial(
                    successes: SIMD2(repeating: 5.0), probability: SIMD2(repeating: 0.4), using: &rng)
            },
            sampleSIMD4: { rng in
                SIMDDistributions.negativeBinomial(
                    successes: SIMD4(repeating: 5.0), probability: SIMD4(repeating: 0.4), using: &rng)
            },
            sampleSIMD8: { rng in
                SIMDDistributions.negativeBinomial(
                    successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.4), using: &rng)
            },
            sampleInvalidSIMD8: { rng in
                SIMDDistributions.negativeBinomial(
                    successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.0), using: &rng)
            },
            sampleDegenerateSIMD8: { rng in
                (
                    SIMDDistributions.negativeBinomial(
                        successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 1.0), using: &rng),
                    0.0
                )
            },
            cdfSIMD2: { val in
                SIMDDistributions.negativeBinomialCDF(
                    val, successes: SIMD2(repeating: 5.0), probability: SIMD2(repeating: 0.4))
            },
            cdfSIMD4: { val in
                SIMDDistributions.negativeBinomialCDF(
                    val, successes: SIMD4(repeating: 5.0), probability: SIMD4(repeating: 0.4))
            },
            cdfSIMD8: { val in
                SIMDDistributions.negativeBinomialCDF(
                    val, successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.4))
            },
            invCDFSIMD2: { val in
                SIMDDistributions.negBinomialInvCDF(
                    u: val, successes: SIMD2(repeating: 5.0), probability: SIMD2(repeating: 0.4))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.negBinomialInvCDF(
                    u: val, successes: SIMD4(repeating: 5.0), probability: SIMD4(repeating: 0.4))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.negBinomialInvCDF(
                    u: val, successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.4))
            },
            pmf: { k in
                guard k >= 0 else { return 0.0 }
                let dk = Double(k)
                let logC =
                    StatQualityMetrics.logGamma(dk + r) - StatQualityMetrics.logGamma(dk + 1.0)
                    - StatQualityMetrics.logGamma(r)
                return StatQualityMetrics.exp(logC + r * StatQualityMetrics.log(p) + dk * StatQualityMetrics.log(q))
            },
            testValues: [-1.0, 0.0, 3.0, 7.0, 12.0, 20.0, 35.0, .nan]
        )
    }()

    static let binomialSpec: DistributionOracleSpec = {
        let (n, p) = (20.0, 0.35)
        let q = 1.0 - p
        let v = n * p * q
        return DistributionOracleSpec(
            id: .binomial,
            exactMean: n * p,
            exactStdDev: v.squareRoot(),
            exactSkewness: (q - p) / v.squareRoot(),
            exactExcessKurtosis: (1.0 - 6.0 * p * q) / v,
            minSupport: 0.0,
            maxSupport: n,
            discreteSupport: 0...20,
            truncationTwoSided: (4.0, 10.0),
            truncationTail: (11.0, 16.0),
            sampleSIMD2: { SIMDDistributions.binomial2(trials: 20.0, probability: 0.35, using: &$0) },
            sampleSIMD4: { SIMDDistributions.binomial4(trials: 20.0, probability: 0.35, using: &$0) },
            sampleSIMD8: { SIMDDistributions.binomial8(trials: 20.0, probability: 0.35, using: &$0) },
            sampleInvalidSIMD8: { SIMDDistributions.binomial8(trials: 20.5, probability: 0.35, using: &$0) },
            sampleDegenerateSIMD8: { (SIMDDistributions.binomial8(trials: 20.0, probability: 1.0, using: &$0), 20.0) },
            cdfSIMD2: { val in
                SIMDDistributions.binomialCDF(val, trials: SIMD2(repeating: 20.0), probability: SIMD2(repeating: 0.35))
            },
            cdfSIMD4: { val in
                SIMDDistributions.binomialCDF(val, trials: SIMD4(repeating: 20.0), probability: SIMD4(repeating: 0.35))
            },
            cdfSIMD8: { val in
                SIMDDistributions.binomialCDF(val, trials: SIMD8(repeating: 20.0), probability: SIMD8(repeating: 0.35))
            },
            invCDFSIMD2: { val in
                SIMDDistributions.binomialInvCDF(
                    u: val, trials: SIMD2(repeating: 20.0), probability: SIMD2(repeating: 0.35))
            },
            invCDFSIMD4: { val in
                SIMDDistributions.binomialInvCDF(
                    u: val, trials: SIMD4(repeating: 20.0), probability: SIMD4(repeating: 0.35))
            },
            invCDFSIMD8: { val in
                SIMDDistributions.binomialInvCDF(
                    u: val, trials: SIMD8(repeating: 20.0), probability: SIMD8(repeating: 0.35))
            },
            pmf: { k in
                guard k >= 0, k <= 20 else { return 0.0 }
                let dk = Double(k)
                let logC =
                    StatQualityMetrics.logGamma(n + 1.0) - StatQualityMetrics.logGamma(dk + 1.0)
                    - StatQualityMetrics.logGamma(n - dk + 1.0)
                return StatQualityMetrics.exp(
                    logC + dk * StatQualityMetrics.log(p) + (n - dk) * StatQualityMetrics.log(q))
            },
            testValues: [-1.0, 0.0, 4.0, 7.0, 11.0, 19.0, 20.0, .nan]
        )
    }()

    private struct BetaMoments {
        let mean: Double
        let variance: Double
        let skewness: Double
        let excessKurtosis: Double
    }

    private static func betaMoments(
        alpha a: Double,
        beta b: Double
    ) -> BetaMoments {
        let sum = a + b
        let mean = a / sum
        let variance = (a * b) / (sum * sum * (sum + 1.0))
        let skewness = (2.0 * (b - a) * (sum + 1.0).squareRoot()) / ((sum + 2.0) * (a * b).squareRoot())
        let kNum = 6.0 * ((a - b) * (a - b) * (sum + 1.0) - a * b * (sum + 2.0))
        let kDen = a * b * (sum + 2.0) * (sum + 3.0)
        return BetaMoments(mean: mean, variance: variance, skewness: skewness, excessKurtosis: kNum / kDen)
    }
}
