import SwiftSIMDDistributions
import SwiftSIMDMath

// MARK: - Single-Source-of-Truth Distribution Test Spec

struct DistributionTestSpec: Sendable {
    let id: DistributionID
    let exactMean: Double
    let exactStdDev: Double
    let exactSkewness: Double
    let exactExcessKurtosis: Double
    let minSupport: Double?
    let maxSupport: Double?
    let discreteSupport: ClosedRange<Int>?
    let truncationTwoSided: (Double, Double)
    let truncationTail: (Double, Double)

    let sampleSIMD2: @Sendable (inout DualXoshiro256StarStar) -> SIMD2<Double>
    let sampleSIMD4: @Sendable (inout DualXoshiro256StarStar) -> SIMD4<Double>
    let sampleSIMD8: @Sendable (inout DualXoshiro256StarStar) -> SIMD8<Double>
    let sampleInvalidSIMD8: @Sendable (inout DualXoshiro256StarStar) -> SIMD8<Double>
    let sampleDegenerateSIMD8: (@Sendable (inout DualXoshiro256StarStar) -> (actual: SIMD8<Double>, expected: Double))?

    let cdfSIMD2: @Sendable (SIMD2<Double>) -> SIMD2<Double>
    let cdfSIMD4: @Sendable (SIMD4<Double>) -> SIMD4<Double>
    let cdfSIMD8: @Sendable (SIMD8<Double>) -> SIMD8<Double>
    let invCDFSIMD2: @Sendable (SIMD2<Double>) -> SIMD2<Double>
    let invCDFSIMD4: @Sendable (SIMD4<Double>) -> SIMD4<Double>
    let invCDFSIMD8: @Sendable (SIMD8<Double>) -> SIMD8<Double>

    let pmf: (@Sendable (Int) -> Double)?
    let testValues: [Double]

    func cdfScalar(_ x: Double) -> Double {
        cdfSIMD2(SIMD2<Double>(repeating: x))[0]
    }

    func invCDFScalar(_ u: Double) -> Double {
        invCDFSIMD2(SIMD2<Double>(repeating: u))[0]
    }
}

// MARK: - Exhaustive Test Catalog (Zero `default:` Branches)

enum DistributionTestCatalog {
    static func spec(for id: DistributionID) -> DistributionTestSpec {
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

    static let dirichletAlphas: [Double] = [2.0, 5.0, 3.0]

    static func scalarDistribution<B: DistributionBackend>(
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

    static func sampleGeneric<B: DistributionBackend>(
        id: DistributionID,
        using backend: inout B
    ) -> B.Value {
        if id == .dirichlet {
            return DistributionRecipes.dirichletSample(
                alphas: dirichletAlphas.map { B.constant($0) }, using: &backend)[0]
        }
        return scalarDistribution(id: id, using: B.self).sample(using: &backend)
    }

    static func invCDFGeneric<B: DistributionBackend>(
        id: DistributionID,
        u: B.Value,
        using _: B.Type
    ) -> B.Value {
        scalarDistribution(id: id, using: B.self).invCDF(u: u, using: B.self)
    }

    static func invalidScalarDistribution<B: DistributionBackend>(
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

    static func copulaSpec(for kind: CopulaKind, studentTDF: Double = 5.0) -> CopulaSpec {
        switch kind {
        case .gaussian: .gaussian
        case .studentT: .studentT(df: studentTDF)
        }
    }
}
