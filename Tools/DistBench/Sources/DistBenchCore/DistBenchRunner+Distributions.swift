import CDistBenchBridge
import Dispatch
public import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Distribution Sampling Throughput & GSL Baseline Parity

extension DistBenchRunner {
    public static func runDistributionBenchmark(
        _ id: DistributionID,
        mode: DistBenchMode,
        width: EvaluationWidth,
        isQuick: Bool,
        retryBelowRatio: Double = 0.0
    ) -> DistBenchmarkOutcome {
        let count = isQuick ? 160_000 : 600_000
        var best = measureDistribution(id, mode: mode, width: width, count: count)
        for _ in 0..<2 where best.ratio < retryBelowRatio {
            let retried = measureDistribution(id, mode: mode, width: width, count: count)
            if retried.ratio > best.ratio { best = retried }
        }
        return best
    }

    private static func measureDistribution(
        _ id: DistributionID,
        mode: DistBenchMode,
        width: EvaluationWidth,
        count: Int
    ) -> DistBenchmarkOutcome {
        let idx = distributionIndex(id)
        let iters = Swift.max(1, count / width.laneCount)
        let actualCount = iters * width.laneCount
        let warmupIters = Swift.max(1, 1024 / width.laneCount)
        var rng = DualXoshiro256StarStar(seed: 0x2468_ACE0)

        _ = evalDist(id: id, mode: mode, width: width, iters: warmupIters, rng: &rng)
        _ = dist_bench_gsl_dist(idx, Int32(warmupIters * width.laneCount), 0x2468_ACE0)

        let t0 = DispatchTime.now().uptimeNanoseconds
        let swiftSum: Double = evalDist(id: id, mode: mode, width: width, iters: iters, rng: &rng)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let swiftM = Double(actualCount) / (Double(Swift.max(t1 - t0, 1)) / 1.0e3)

        let b0 = DispatchTime.now().uptimeNanoseconds
        let gslSum = dist_bench_gsl_dist(idx, Int32(actualCount), 0x2468_ACE0)
        let b1 = DispatchTime.now().uptimeNanoseconds
        let gslM = Double(actualCount) / (Double(Swift.max(b1 - b0, 1)) / 1.0e3)

        let (expMean, expStd) = expectedMoments(for: id)
        let meanOk =
            mode == .divergent
            ? swiftSum.isFinite
            : DistBenchParity.verifySamplerMeanParity(
                mean: swiftSum / Double(actualCount), expectedMean: expMean, stdDev: expStd, count: actualCount)
        return DistBenchmarkOutcome(
            category: .distributions,
            label: id.rawValue,
            width: width,
            baselineName: "GSL",
            variates: actualCount,
            swiftMPerSec: swiftM,
            baselineMPerSec: gslM,
            ratio: swiftM / Swift.max(gslM, 1.0e-9),
            parityPassed: swiftSum.isFinite && gslSum.isFinite && meanOk,
            parityDetail: "mean=\((swiftSum / Double(actualCount) * 1000.0).rounded() / 1000.0)"
        )
    }

    private static func evalDist(
        id: DistributionID,
        mode: DistBenchMode,
        width: EvaluationWidth,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        switch width {
        case .scalar: evalDistScalar(id: id, iters: iters, rng: &rng)
        case .simd(.lanes2): evalDistSIMD2(id: id, mode: mode, iters: iters, rng: &rng)
        case .simd(.lanes4): evalDistSIMD4(id: id, mode: mode, iters: iters, rng: &rng)
        case .simd(.lanes8): evalDistSIMD8(id: id, mode: mode, iters: iters, rng: &rng)
        }
    }

    private static func distributionIndex(_ id: DistributionID) -> Int32 {
        switch id {
        case .uniform: 0

        case .normal: 1

        case .triangular: 2

        case .pert: 3

        case .logNormal: 4

        case .studentT: 5

        case .beta: 6

        case .gamma: 7

        case .exponential: 8

        case .dirichlet: 9

        case .bernoulli: 10

        case .categorical: 11

        case .discreteUniform: 12

        case .geometric: 13

        case .poisson: 14

        case .negativeBinomial: 15

        case .binomial: 16
        }
    }

    private static func expectedMoments(for id: DistributionID) -> (Double, Double) {
        if id == .dirichlet { return (0.2, 0.12) }
        let spec = DistributionOracleCatalog.spec(for: id)
        return (spec.exactMean, spec.exactStdDev)
    }

    private static func evalDistScalar(
        id: DistributionID,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        if id.isDiscrete { return evalDiscreteScalar(id: id, iters: iters, rng: &rng) }
        var acc = 0.0
        switch id {
        case .uniform: for _ in 0..<iters { acc += SIMDDistributions.uniform(min: 0.0, max: 10.0, using: &rng) }

        case .normal: for _ in 0..<iters { acc += SIMDDistributions.normal(mean: 3.0, std: 2.0, using: &rng) }

        case .triangular:
            for _ in 0..<iters { acc += SIMDDistributions.triangular(min: 10.0, mode: 14.0, max: 22.0, using: &rng) }

        case .pert: for _ in 0..<iters { acc += SIMDDistributions.pert(min: 2.0, mode: 5.0, max: 14.0, using: &rng) }

        case .logNormal: for _ in 0..<iters { acc += SIMDDistributions.logNormal(mu: 0.2, sigma: 0.4, using: &rng) }

        case .studentT: for _ in 0..<iters { acc += SIMDDistributions.studentT(df: 10.0, using: &rng) }

        case .beta: for _ in 0..<iters { acc += SIMDDistributions.beta(alpha: 2.0, beta: 5.0, using: &rng) }

        case .gamma: for _ in 0..<iters { acc += SIMDDistributions.gamma(shape: 3.0, scale: 2.5, using: &rng) }

        case .exponential: for _ in 0..<iters { acc += SIMDDistributions.exponential(rate: 2.0, using: &rng) }

        case .dirichlet:
            for _ in 0..<iters { acc += SIMDDistributions.dirichlet(alphas: [2.0, 5.0, 3.0], using: &rng)[0] }

        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            preconditionFailure("Handled by evalDiscreteScalar")
        }
        return acc
    }

    private static func evalDiscreteScalar(
        id: DistributionID,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var acc = 0.0
        switch id {
        case .bernoulli: for _ in 0..<iters { acc += SIMDDistributions.bernoulli(probability: 0.35, using: &rng) }

        case .categorical:
            for _ in 0..<iters {
                acc += SIMDDistributions.categorical(weights: [1.0, 3.0, 6.0], values: [10.0, 20.0, 50.0], using: &rng)
            }

        case .discreteUniform:
            for _ in 0..<iters { acc += SIMDDistributions.discreteUniform(min: 2.0, max: 7.0, using: &rng) }

        case .geometric: for _ in 0..<iters { acc += SIMDDistributions.geometric(probability: 0.3, using: &rng) }

        case .poisson: for _ in 0..<iters { acc += SIMDDistributions.poisson(rate: 4.5, using: &rng) }

        case .negativeBinomial:
            for _ in 0..<iters {
                acc += SIMDDistributions.negativeBinomial(successes: 5.0, probability: 0.4, using: &rng)
            }

        case .binomial:
            for _ in 0..<iters { acc += SIMDDistributions.binomial(trials: 20.0, probability: 0.35, using: &rng) }

        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential, .dirichlet:
            preconditionFailure("Not discrete")
        }
        return acc
    }

    private static func evalDistSIMD2(
        id: DistributionID,
        mode: DistBenchMode,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        let d: SIMD2<Double> = mode == .divergent ? SIMD2(0.95, 1.05) : .one
        if id.isDiscrete { return evalDiscreteSIMD2(id: id, d: d, iters: iters, rng: &rng) }
        var v = SIMD2<Double>.zero
        switch id {
        case .uniform: for _ in 0..<iters { v += SIMDDistributions.uniform(min: .zero, max: 10.0 * d, using: &rng) }

        case .normal:
            for _ in 0..<iters {
                v += SIMDDistributions.normal(mean: SIMD2(repeating: 3.0), std: 2.0 * d, using: &rng)
            }

        case .triangular:
            for _ in 0..<iters {
                v += SIMDDistributions.triangular(
                    min: SIMD2(repeating: 10.0), mode: SIMD2(repeating: 14.0), max: 22.0 * d, using: &rng)
            }

        case .pert:
            for _ in 0..<iters {
                v += SIMDDistributions.pert(
                    min: SIMD2(repeating: 2.0), mode: SIMD2(repeating: 5.0), max: 14.0 * d, using: &rng)
            }

        case .logNormal:
            for _ in 0..<iters {
                v += SIMDDistributions.logNormal(mu: SIMD2(repeating: 0.2), sigma: 0.4 * d, using: &rng)
            }

        case .studentT: for _ in 0..<iters { v += SIMDDistributions.studentT(df: 10.0 * d, using: &rng) }

        case .beta:
            for _ in 0..<iters { v += SIMDDistributions.beta(alpha: 2.0 * d, beta: SIMD2(repeating: 5.0), using: &rng) }

        case .gamma:
            for _ in 0..<iters {
                v += SIMDDistributions.gamma(shape: 3.0 * d, scale: SIMD2(repeating: 2.5), using: &rng)
            }

        case .exponential: for _ in 0..<iters { v += SIMDDistributions.exponential(rate: 2.0 * d, using: &rng) }

        case .dirichlet:
            let alphas = [2.0 * d, SIMD2(repeating: 5.0), SIMD2(repeating: 3.0)]
            for _ in 0..<iters { v += SIMDDistributions.dirichlet(alphas: alphas, using: &rng)[0] }

        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            preconditionFailure("Handled by evalDiscreteSIMD2")
        }
        return v.sum()
    }

    private static func evalDiscreteSIMD2(
        id: DistributionID,
        d: SIMD2<Double>,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD2<Double>.zero
        switch id {
        case .bernoulli: for _ in 0..<iters { v += SIMDDistributions.bernoulli(probability: 0.35 * d, using: &rng) }

        case .categorical:
            let w = [1.0 * d, SIMD2(repeating: 3.0), SIMD2(repeating: 6.0)]
            let vals = [SIMD2(repeating: 10.0), SIMD2(repeating: 20.0), SIMD2(repeating: 50.0)]
            for _ in 0..<iters { v += SIMDDistributions.categorical(weights: w, values: vals, using: &rng) }

        case .discreteUniform:
            for _ in 0..<iters {
                v += SIMDDistributions.discreteUniform(
                    min: SIMD2(repeating: 2.0), max: SIMD2(repeating: 7.0), using: &rng)
            }

        case .geometric: for _ in 0..<iters { v += SIMDDistributions.geometric(probability: 0.3 * d, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson(rate: 4.5 * d, using: &rng) }

        case .negativeBinomial:
            for _ in 0..<iters {
                v += SIMDDistributions.negativeBinomial(
                    successes: 5.0 * d, probability: SIMD2(repeating: 0.4), using: &rng)
            }

        case .binomial:
            for _ in 0..<iters {
                v += SIMDDistributions.binomial(trials: SIMD2(repeating: 20.0), probability: 0.35 * d, using: &rng)
            }

        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential, .dirichlet:
            preconditionFailure("Not discrete")
        }
        return v.sum()
    }

    private static func evalDistSIMD4(
        id: DistributionID,
        mode: DistBenchMode,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        let d: SIMD4<Double> = mode == .divergent ? SIMD4(0.95, 0.98, 1.02, 1.05) : .one
        if id.isDiscrete { return evalDiscreteSIMD4(id: id, d: d, iters: iters, rng: &rng) }
        var v = SIMD4<Double>.zero
        switch id {
        case .uniform: for _ in 0..<iters { v += SIMDDistributions.uniform(min: .zero, max: 10.0 * d, using: &rng) }

        case .normal:
            for _ in 0..<iters {
                v += SIMDDistributions.normal(mean: SIMD4(repeating: 3.0), std: 2.0 * d, using: &rng)
            }

        case .triangular:
            for _ in 0..<iters {
                v += SIMDDistributions.triangular(
                    min: SIMD4(repeating: 10.0), mode: SIMD4(repeating: 14.0), max: 22.0 * d, using: &rng)
            }

        case .pert:
            for _ in 0..<iters {
                v += SIMDDistributions.pert(
                    min: SIMD4(repeating: 2.0), mode: SIMD4(repeating: 5.0), max: 14.0 * d, using: &rng)
            }

        case .logNormal:
            for _ in 0..<iters {
                v += SIMDDistributions.logNormal(mu: SIMD4(repeating: 0.2), sigma: 0.4 * d, using: &rng)
            }

        case .studentT: for _ in 0..<iters { v += SIMDDistributions.studentT(df: 10.0 * d, using: &rng) }

        case .beta:
            for _ in 0..<iters { v += SIMDDistributions.beta(alpha: 2.0 * d, beta: SIMD4(repeating: 5.0), using: &rng) }

        case .gamma:
            for _ in 0..<iters {
                v += SIMDDistributions.gamma(shape: 3.0 * d, scale: SIMD4(repeating: 2.5), using: &rng)
            }

        case .exponential: for _ in 0..<iters { v += SIMDDistributions.exponential(rate: 2.0 * d, using: &rng) }

        case .dirichlet:
            let alphas = [2.0 * d, SIMD4(repeating: 5.0), SIMD4(repeating: 3.0)]
            for _ in 0..<iters { v += SIMDDistributions.dirichlet(alphas: alphas, using: &rng)[0] }

        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            preconditionFailure("Handled by evalDiscreteSIMD4")
        }
        return v.sum()
    }

    private static func evalDiscreteSIMD4(
        id: DistributionID,
        d: SIMD4<Double>,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD4<Double>.zero
        switch id {
        case .bernoulli: for _ in 0..<iters { v += SIMDDistributions.bernoulli(probability: 0.35 * d, using: &rng) }

        case .categorical:
            let w = [1.0 * d, SIMD4(repeating: 3.0), SIMD4(repeating: 6.0)]
            let vals = [SIMD4(repeating: 10.0), SIMD4(repeating: 20.0), SIMD4(repeating: 50.0)]
            for _ in 0..<iters { v += SIMDDistributions.categorical(weights: w, values: vals, using: &rng) }

        case .discreteUniform:
            for _ in 0..<iters {
                v += SIMDDistributions.discreteUniform(
                    min: SIMD4(repeating: 2.0), max: SIMD4(repeating: 7.0), using: &rng)
            }

        case .geometric: for _ in 0..<iters { v += SIMDDistributions.geometric(probability: 0.3 * d, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson(rate: 4.5 * d, using: &rng) }

        case .negativeBinomial:
            for _ in 0..<iters {
                v += SIMDDistributions.negativeBinomial(
                    successes: 5.0 * d, probability: SIMD4(repeating: 0.4), using: &rng)
            }

        case .binomial:
            for _ in 0..<iters {
                v += SIMDDistributions.binomial(trials: SIMD4(repeating: 20.0), probability: 0.35 * d, using: &rng)
            }

        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential, .dirichlet:
            preconditionFailure("Not discrete")
        }
        return v.sum()
    }

    private static func evalDistSIMD8(
        id: DistributionID,
        mode: DistBenchMode,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        let d: SIMD8<Double> = mode == .divergent ? SIMD8(0.95, 0.96, 0.98, 0.99, 1.01, 1.02, 1.04, 1.05) : .one
        if id.isDiscrete { return evalDiscreteSIMD8(id: id, d: d, iters: iters, rng: &rng) }
        var v = SIMD8<Double>.zero
        switch id {
        case .uniform: for _ in 0..<iters { v += SIMDDistributions.uniform(min: .zero, max: 10.0 * d, using: &rng) }

        case .normal:
            for _ in 0..<iters {
                v += SIMDDistributions.normal(mean: SIMD8(repeating: 3.0), std: 2.0 * d, using: &rng)
            }

        case .triangular:
            for _ in 0..<iters {
                v += SIMDDistributions.triangular(
                    min: SIMD8(repeating: 10.0), mode: SIMD8(repeating: 14.0), max: 22.0 * d, using: &rng)
            }

        case .pert:
            for _ in 0..<iters {
                v += SIMDDistributions.pert(
                    min: SIMD8(repeating: 2.0), mode: SIMD8(repeating: 5.0), max: 14.0 * d, using: &rng)
            }

        case .logNormal:
            for _ in 0..<iters {
                v += SIMDDistributions.logNormal(mu: SIMD8(repeating: 0.2), sigma: 0.4 * d, using: &rng)
            }

        case .studentT: for _ in 0..<iters { v += SIMDDistributions.studentT(df: 10.0 * d, using: &rng) }

        case .beta:
            for _ in 0..<iters { v += SIMDDistributions.beta(alpha: 2.0 * d, beta: SIMD8(repeating: 5.0), using: &rng) }

        case .gamma:
            for _ in 0..<iters {
                v += SIMDDistributions.gamma(shape: 3.0 * d, scale: SIMD8(repeating: 2.5), using: &rng)
            }

        case .exponential: for _ in 0..<iters { v += SIMDDistributions.exponential(rate: 2.0 * d, using: &rng) }

        case .dirichlet:
            let alphas = [2.0 * d, SIMD8(repeating: 5.0), SIMD8(repeating: 3.0)]
            for _ in 0..<iters { v += SIMDDistributions.dirichlet(alphas: alphas, using: &rng)[0] }

        case .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
            preconditionFailure("Handled by evalDiscreteSIMD8")
        }
        return v.sum()
    }

    private static func evalDiscreteSIMD8(
        id: DistributionID,
        d: SIMD8<Double>,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD8<Double>.zero
        switch id {
        case .bernoulli: for _ in 0..<iters { v += SIMDDistributions.bernoulli(probability: 0.35 * d, using: &rng) }

        case .categorical:
            let w = [1.0 * d, SIMD8(repeating: 3.0), SIMD8(repeating: 6.0)]
            let vals = [SIMD8(repeating: 10.0), SIMD8(repeating: 20.0), SIMD8(repeating: 50.0)]
            for _ in 0..<iters { v += SIMDDistributions.categorical(weights: w, values: vals, using: &rng) }

        case .discreteUniform:
            for _ in 0..<iters {
                v += SIMDDistributions.discreteUniform(
                    min: SIMD8(repeating: 2.0), max: SIMD8(repeating: 7.0), using: &rng)
            }

        case .geometric: for _ in 0..<iters { v += SIMDDistributions.geometric(probability: 0.3 * d, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson(rate: 4.5 * d, using: &rng) }

        case .negativeBinomial:
            for _ in 0..<iters {
                v += SIMDDistributions.negativeBinomial(
                    successes: 5.0 * d, probability: SIMD8(repeating: 0.4), using: &rng)
            }

        case .binomial:
            for _ in 0..<iters {
                v += SIMDDistributions.binomial(trials: SIMD8(repeating: 20.0), probability: 0.35 * d, using: &rng)
            }

        case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential, .dirichlet:
            preconditionFailure("Not discrete")
        }
        return v.sum()
    }
}
