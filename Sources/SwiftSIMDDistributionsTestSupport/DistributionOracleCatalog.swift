public import SwiftSIMDDistributions

// MARK: - Single-Source-of-Truth Distribution Oracle Spec

public struct DistributionOracleSpec: Sendable {
    public let id: DistributionID
    public let exactMean: Double
    public let exactStdDev: Double
    public let exactSkewness: Double
    public let exactExcessKurtosis: Double
    public let minSupport: Double?
    public let maxSupport: Double?
    public let discreteSupport: ClosedRange<Int>?
    public let truncationTwoSided: (Double, Double)
    public let truncationTail: (Double, Double)

    public let sampleSIMD2: @Sendable (inout DualXoshiro256StarStar) -> SIMD2<Double>
    public let sampleSIMD4: @Sendable (inout DualXoshiro256StarStar) -> SIMD4<Double>
    public let sampleSIMD8: @Sendable (inout DualXoshiro256StarStar) -> SIMD8<Double>
    public let sampleInvalidSIMD8: @Sendable (inout DualXoshiro256StarStar) -> SIMD8<Double>
    public let sampleDegenerateSIMD8:
        (@Sendable (inout DualXoshiro256StarStar) -> (actual: SIMD8<Double>, expected: Double))?

    public let cdfSIMD2: @Sendable (SIMD2<Double>) -> SIMD2<Double>
    public let cdfSIMD4: @Sendable (SIMD4<Double>) -> SIMD4<Double>
    public let cdfSIMD8: @Sendable (SIMD8<Double>) -> SIMD8<Double>
    public let invCDFSIMD2: @Sendable (SIMD2<Double>) -> SIMD2<Double>
    public let invCDFSIMD4: @Sendable (SIMD4<Double>) -> SIMD4<Double>
    public let invCDFSIMD8: @Sendable (SIMD8<Double>) -> SIMD8<Double>

    public let pmf: (@Sendable (Int) -> Double)?
    public let testValues: [Double]

    public func cdfScalar(_ x: Double) -> Double {
        cdfSIMD2(SIMD2<Double>(repeating: x))[0]
    }

    public func invCDFScalar(_ u: Double) -> Double {
        invCDFSIMD2(SIMD2<Double>(repeating: u))[0]
    }
}

// MARK: - Exhaustive Oracle Catalog (Zero default Branches)

public enum DistributionOracleCatalog: Sendable {
    public static let dirichletAlphas: [Double] = [2.0, 5.0, 3.0]

    public static func spec(for id: DistributionID) -> DistributionOracleSpec {
        switch id {
        case .uniform: uniformSpec
        case .normal: normalSpec
        case .triangular: triangularSpec
        case .pert: pertSpec
        case .logNormal: logNormalSpec
        case .studentT: studentTSpec
        case .beta: betaSpec
        case .gamma: gammaSpec
        case .exponential: exponentialSpec
        case .bernoulli: bernoulliSpec
        case .categorical: categoricalSpec
        case .discreteUniform: discreteUniformSpec
        case .geometric: geometricSpec
        case .poisson: poissonSpec
        case .negativeBinomial: negBinomialSpec
        case .binomial: binomialSpec

        case .dirichlet:
            preconditionFailure("Dirichlet is multivariate; use dirichletAlphas")
        }
    }

    public static func scalarDistribution<B: DistributionBackend>(
        id: DistributionID,
        using _: B.Type
    ) -> ScalarDistribution<B.Value> {
        switch id {
        case .uniform:
            .uniform(min: B.constant(0.0), max: B.constant(10.0))

        case .normal:
            .normal(mean: B.constant(3.0), std: B.constant(2.0))

        case .triangular:
            .triangular(min: B.constant(10.0), mode: B.constant(14.0), max: B.constant(22.0))

        case .pert:
            .pert(min: B.constant(2.0), mode: B.constant(5.0), max: B.constant(14.0))

        case .logNormal:
            .logNormal(mu: B.constant(0.2), sigma: B.constant(0.4))

        case .studentT:
            .studentT(df: B.constant(10.0), loc: B.constant(0.0), scale: B.constant(1.0))

        case .beta:
            .beta(alpha: B.constant(2.0), beta: B.constant(5.0))

        case .gamma:
            .gamma(shape: B.constant(3.0), scale: B.constant(2.5))

        case .exponential:
            .exponential(rate: B.constant(2.0))

        case .bernoulli:
            .bernoulli(probability: B.constant(0.35))

        case .categorical:
            .categorical(
                weights: [B.constant(1.0), B.constant(3.0), B.constant(6.0)],
                values: [B.constant(10.0), B.constant(20.0), B.constant(50.0)])

        case .discreteUniform:
            .discreteUniform(min: B.constant(2.0), max: B.constant(7.0))

        case .geometric:
            .geometric(probability: B.constant(0.3))

        case .poisson:
            .poisson(rate: B.constant(4.5))

        case .negativeBinomial:
            .negativeBinomial(successes: B.constant(5.0), probability: B.constant(0.4))

        case .binomial:
            .binomial(trials: B.constant(20.0), probability: B.constant(0.35))

        case .dirichlet:
            preconditionFailure("Dirichlet is multivariate; use dirichletAlphas")
        }
    }

    public static func sampleGeneric<B: DistributionBackend>(
        id: DistributionID,
        using backend: inout B
    ) -> B.Value {
        if id == .dirichlet {
            return DistributionRecipes.dirichletSample(
                alphas: dirichletAlphas.map { B.constant($0) }, using: &backend)[0]
        }
        return scalarDistribution(id: id, using: B.self).sample(using: &backend)
    }

    public static func invCDFGeneric<B: DistributionBackend>(
        id: DistributionID,
        u: B.Value,
        using _: B.Type
    ) -> B.Value {
        scalarDistribution(id: id, using: B.self).invCDF(u: u, using: B.self)
    }

    public static func invalidScalarDistribution<B: DistributionBackend>(
        id: DistributionID,
        using _: B.Type
    ) -> ScalarDistribution<B.Value> {
        switch id {
        case .uniform:
            .uniform(min: B.constant(5.0), max: B.constant(2.0))

        case .normal:
            .normal(mean: B.constant(0.0), std: B.constant(-1.0))

        case .triangular:
            .triangular(min: B.constant(10.0), mode: B.constant(5.0), max: B.constant(15.0))

        case .pert:
            .pert(min: B.constant(10.0), mode: B.constant(5.0), max: B.constant(15.0))

        case .logNormal:
            .logNormal(mu: B.constant(0.0), sigma: B.constant(-0.5))

        case .studentT:
            .studentT(df: B.constant(-2.0), loc: B.constant(0.0), scale: B.constant(1.0))

        case .beta:
            .beta(alpha: B.constant(-1.0), beta: B.constant(2.0))

        case .gamma:
            .gamma(shape: B.constant(-1.0), scale: B.constant(2.0))

        case .exponential:
            .exponential(rate: B.constant(-1.0))

        case .bernoulli:
            .bernoulli(probability: B.constant(1.5))

        case .categorical:
            .categorical(
                weights: [B.constant(-1.0), B.constant(2.0)],
                values: [B.constant(1.0), B.constant(2.0)])

        case .discreteUniform:
            .discreteUniform(min: B.constant(5.0), max: B.constant(2.0))

        case .geometric:
            .geometric(probability: B.constant(0.0))

        case .poisson:
            .poisson(rate: B.constant(-2.0))

        case .negativeBinomial:
            .negativeBinomial(successes: B.constant(-1.0), probability: B.constant(0.5))

        case .binomial:
            .binomial(trials: B.constant(10.0), probability: B.constant(1.5))

        case .dirichlet:
            preconditionFailure("Dirichlet is multivariate; not a scalar distribution")
        }
    }

    public static func copulaSpec(for kind: CopulaKind, studentTDF: Double = 5.0) -> CopulaSpec {
        switch kind {
        case .gaussian: .gaussian
        case .studentT: .studentT(df: studentTDF)
        }
    }

    public static func invCDF8(id: DistributionID, u: SIMD8<Double>) -> SIMD8<Double> {
        scalarDistribution(id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
            .invCDF(u: u, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func sample8(_ dist: ScalarDistribution<SIMD8<Double>>, rng: inout DualXoshiro256StarStar) -> SIMD8<
        Double
    > {
        var backend = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        let res = dist.sample(using: &backend)
        rng = backend.rng
        return res
    }

    public static func cdf8(_ dist: ScalarDistribution<SIMD8<Double>>, x: SIMD8<Double>) -> SIMD8<Double> {
        dist.cdf(x, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func truncatedInvCDF8(
        id: DistributionID,
        u: SIMD8<Double>,
        min: SIMD8<Double>?,
        max: SIMD8<Double>?
    ) -> SIMD8<Double> {
        scalarDistribution(id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
            .truncatedInvCDF(u: u, min: min, max: max, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    public static func truncatedCDF2(
        id: DistributionID,
        x: SIMD2<Double>,
        min: SIMD2<Double>?,
        max: SIMD2<Double>?
    ) -> SIMD2<Double> {
        scalarDistribution(id: id, using: SIMDDistributionBackend<SIMD2<Double>>.self)
            .truncatedCDF(x, min: min, max: max, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    public static func truncatedSample8(
        id: DistributionID,
        min: SIMD8<Double>?,
        max: SIMD8<Double>?,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var backend = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        let res = scalarDistribution(id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
            .truncatedSample(min: min, max: max, using: &backend)
        rng = backend.rng
        return res
    }

    public static func bivariateUniforms8(
        rho: Double,
        kind: CorrelationKind,
        copula: CopulaSpec,
        rng: inout DualXoshiro256StarStar
    ) -> (SIMD8<Double>, SIMD8<Double>) {
        var backend = SIMDDistributionBackend<SIMD8<Double>>(rng: rng)
        let res = CopulaRecipes.bivariateUniforms(rho: rho, kind: kind, copula: copula, using: &backend)
        rng = backend.rng
        return res
    }
}
