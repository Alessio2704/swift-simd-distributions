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

    static func sampleGeneric<B: DistributionBackend>(
        id: DistributionID,
        using backend: inout B
    ) -> B.Value {
        switch id {
        case .uniform:
            DistributionRecipes.uniformSample(min: B.constant(0.0), max: B.constant(10.0), using: &backend)

        case .normal:
            DistributionRecipes.normalSample(mean: B.constant(3.0), std: B.constant(2.0), using: &backend)

        case .triangular:
            DistributionRecipes.triangularSample(
                min: B.constant(10.0), mode: B.constant(14.0), max: B.constant(22.0), using: &backend)

        case .pert:
            DistributionRecipes.pertSample(
                min: B.constant(2.0), mode: B.constant(5.0), max: B.constant(14.0), using: &backend)

        case .logNormal:
            DistributionRecipes.logNormalSample(mu: B.constant(0.2), sigma: B.constant(0.4), using: &backend)

        case .studentT:
            DistributionRecipes.studentTSample(
                df: B.constant(10.0), loc: B.constant(0.0), scale: B.constant(1.0), using: &backend)

        case .beta:
            DistributionRecipes.betaSample(alpha: B.constant(2.0), beta: B.constant(5.0), using: &backend)

        case .gamma:
            DistributionRecipes.gammaSample(shape: B.constant(3.0), scale: B.constant(2.5), using: &backend)

        case .exponential:
            DistributionRecipes.exponentialSample(rate: B.constant(2.0), using: &backend)

        case .bernoulli:
            DistributionRecipes.bernoulliSample(probability: B.constant(0.35), using: &backend)

        case .categorical:
            DistributionRecipes.categoricalSample(
                weights: [B.constant(1.0), B.constant(3.0), B.constant(6.0)],
                values: [B.constant(10.0), B.constant(20.0), B.constant(50.0)],
                using: &backend)

        case .discreteUniform:
            DistributionRecipes.discreteUniformSample(min: B.constant(2.0), max: B.constant(7.0), using: &backend)

        case .geometric:
            DistributionRecipes.geometricSample(probability: B.constant(0.3), using: &backend)

        case .poisson:
            DistributionRecipes.poissonSample(rate: B.constant(4.5), using: &backend)

        case .negativeBinomial:
            DistributionRecipes.negativeBinomialSample(
                successes: B.constant(5.0), probability: B.constant(0.4), using: &backend)

        case .binomial:
            DistributionRecipes.binomialSample(
                trials: B.constant(20.0), probability: B.constant(0.35), using: &backend)

        case .dirichlet:
            DistributionRecipes.dirichletSample(
                alphas: dirichletAlphas.map { B.constant($0) }, using: &backend)[0]
        }
    }

    static func cdfGeneric<B: DistributionBackend>(
        id: DistributionID,
        x: B.Value,
        using _: B.Type
    ) -> B.Value {
        switch id {
        case .uniform:
            DistributionRecipes.uniformCDF(x, min: B.constant(0.0), max: B.constant(10.0), using: B.self)

        case .normal:
            DistributionRecipes.normalCDF(x, mean: B.constant(3.0), std: B.constant(2.0), using: B.self)

        case .triangular:
            DistributionRecipes.triangularCDF(
                x, min: B.constant(10.0), mode: B.constant(14.0), max: B.constant(22.0), using: B.self)

        case .pert:
            DistributionRecipes.pertCDF(
                x, min: B.constant(2.0), mode: B.constant(5.0), max: B.constant(14.0), using: B.self)

        case .logNormal:
            DistributionRecipes.logNormalCDF(x, mu: B.constant(0.2), sigma: B.constant(0.4), using: B.self)

        case .studentT:
            DistributionRecipes.studentTCDF(
                x, df: B.constant(10.0), loc: B.constant(0.0), scale: B.constant(1.0), using: B.self)

        case .beta:
            DistributionRecipes.betaCDF(x, alpha: B.constant(2.0), beta: B.constant(5.0), using: B.self)

        case .gamma:
            DistributionRecipes.gammaCDF(x, shape: B.constant(3.0), scale: B.constant(2.5), using: B.self)

        case .exponential:
            DistributionRecipes.exponentialCDF(x, rate: B.constant(2.0), using: B.self)

        case .bernoulli:
            DistributionRecipes.bernoulliCDF(x, probability: B.constant(0.35), using: B.self)

        case .categorical:
            DistributionRecipes.categoricalCDF(
                x,
                weights: [B.constant(1.0), B.constant(3.0), B.constant(6.0)],
                values: [B.constant(10.0), B.constant(20.0), B.constant(50.0)],
                using: B.self)

        case .discreteUniform:
            DistributionRecipes.discreteUniformCDF(x, min: B.constant(2.0), max: B.constant(7.0), using: B.self)

        case .geometric:
            DistributionRecipes.geometricCDF(x, probability: B.constant(0.3), using: B.self)

        case .poisson:
            DistributionRecipes.poissonCDF(x, rate: B.constant(4.5), using: B.self)

        case .negativeBinomial:
            DistributionRecipes.negativeBinomialCDF(
                x, successes: B.constant(5.0), probability: B.constant(0.4), using: B.self)

        case .binomial:
            DistributionRecipes.binomialCDF(x, trials: B.constant(20.0), probability: B.constant(0.35), using: B.self)

        case .dirichlet:
            preconditionFailure("Dirichlet does not have a scalar CDF")
        }
    }

    static func invCDFGeneric<B: DistributionBackend>(
        id: DistributionID,
        u: B.Value,
        using _: B.Type
    ) -> B.Value {
        switch id {
        case .uniform:
            DistributionRecipes.uniformInvCDF(u: u, min: B.constant(0.0), max: B.constant(10.0), using: B.self)

        case .normal:
            DistributionRecipes.normalInvCDF(u: u, mean: B.constant(3.0), std: B.constant(2.0), using: B.self)

        case .triangular:
            DistributionRecipes.triangularInvCDF(
                u: u, min: B.constant(10.0), mode: B.constant(14.0), max: B.constant(22.0), using: B.self)

        case .pert:
            DistributionRecipes.pertInvCDF(
                u: u, min: B.constant(2.0), mode: B.constant(5.0), max: B.constant(14.0), using: B.self)

        case .logNormal:
            DistributionRecipes.logNormalInvCDF(u: u, mu: B.constant(0.2), sigma: B.constant(0.4), using: B.self)

        case .studentT:
            DistributionRecipes.studentTInvCDF(
                u: u, df: B.constant(10.0), loc: B.constant(0.0), scale: B.constant(1.0), using: B.self)

        case .beta:
            DistributionRecipes.betaInvCDF(u: u, alpha: B.constant(2.0), beta: B.constant(5.0), using: B.self)

        case .gamma:
            DistributionRecipes.gammaInvCDF(u: u, shape: B.constant(3.0), scale: B.constant(2.5), using: B.self)

        case .exponential:
            DistributionRecipes.exponentialInvCDF(u: u, rate: B.constant(2.0), using: B.self)

        case .bernoulli:
            DistributionRecipes.bernoulliInvCDF(u: u, probability: B.constant(0.35), using: B.self)

        case .categorical:
            DistributionRecipes.categoricalInvCDF(
                u: u,
                weights: [B.constant(1.0), B.constant(3.0), B.constant(6.0)],
                values: [B.constant(10.0), B.constant(20.0), B.constant(50.0)],
                using: B.self)

        case .discreteUniform:
            DistributionRecipes.discreteUniformInvCDF(u: u, min: B.constant(2.0), max: B.constant(7.0), using: B.self)

        case .geometric:
            DistributionRecipes.geometricInvCDF(u: u, probability: B.constant(0.3), using: B.self)

        case .poisson:
            DistributionRecipes.poissonInvCDF(u: u, rate: B.constant(4.5), using: B.self)

        case .negativeBinomial:
            DistributionRecipes.negativeBinomialInvCDF(
                u: u, successes: B.constant(5.0), probability: B.constant(0.4), using: B.self)

        case .binomial:
            DistributionRecipes.binomialInvCDF(
                u: u, trials: B.constant(20.0), probability: B.constant(0.35), using: B.self)

        case .dirichlet:
            preconditionFailure("Dirichlet does not have a scalar inverse CDF")
        }
    }
}
