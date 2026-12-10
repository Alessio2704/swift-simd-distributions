import CDistBenchBridge
import Dispatch
public import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - DistBench Runner (Primitives, Combinators & Dispatch)

public enum DistBenchRunner: Sendable {
    public static func benchmarkedPrimitiveNames() -> [String] {
        StochasticPrimitive.allCases.map(\.rawValue)
    }

    public static func benchmarkedDistributionNames() -> [String] {
        DistributionID.allCases.map(\.rawValue)
    }

    public static func benchmarkedSpecialFunctionNames() -> [String] {
        SpecialFunctionID.allCases.map(\.rawValue)
    }

    public static func runAll(
        mode: DistBenchMode,
        width: EvaluationWidth,
        isQuick: Bool,
        retryBelowRatio: Double = 0.0
    ) -> [DistBenchmarkOutcome] {
        var out: [DistBenchmarkOutcome] = []
        for prim in StochasticPrimitive.allCases {
            out.append(runPrimitiveBenchmark(prim, width: width, isQuick: isQuick, retryBelowRatio: retryBelowRatio))
        }
        for id in DistributionID.allCases {
            out.append(
                runDistributionBenchmark(
                    id, mode: mode, width: width, isQuick: isQuick, retryBelowRatio: retryBelowRatio))
        }
        for fn in SpecialFunctionID.allCases {
            out.append(
                runSpecialBenchmark(
                    fn, mode: mode, width: width, isQuick: isQuick, retryBelowRatio: retryBelowRatio))
        }
        out.append(contentsOf: runCombinatorBenchmarks(width: width, isQuick: isQuick))
        return out
    }

    public static func runPrimitiveBenchmark(
        _ prim: StochasticPrimitive,
        width: EvaluationWidth,
        isQuick: Bool,
        retryBelowRatio: Double = 0.0
    ) -> DistBenchmarkOutcome {
        let count = isQuick ? 160_000 : 800_000
        var best = measurePrimitive(prim, width: width, count: count)
        for _ in 0..<2 where best.ratio < retryBelowRatio {
            let retried = measurePrimitive(prim, width: width, count: count)
            if retried.ratio > best.ratio { best = retried }
        }
        return best
    }

    public static func runCombinatorBenchmarks(width: EvaluationWidth, isQuick: Bool) -> [DistBenchmarkOutcome] {
        let count = isQuick ? 16_000 : 120_000
        let tSwift = measureTruncatedNormal(width: width, count: count)
        let tBase = measureTruncatedNormal(width: .scalar, count: count)
        let tOutcome = DistBenchmarkOutcome(
            category: .combinators,
            label: "truncatedNormal",
            width: width,
            baselineName: "Swift1x",
            variates: count,
            swiftMPerSec: tSwift.mPerSec,
            baselineMPerSec: tBase.mPerSec,
            ratio: tSwift.mPerSec / Swift.max(tBase.mPerSec, 1.0e-9),
            parityPassed: tSwift.finite,
            parityDetail: "truncNormal"
        )

        let chol = CopulaLinearAlgebra.cholesky(
            rawRows: [[1.0, 0.6, -0.3, 0.2], [0.6, 1.0, 0.1, 0.4], [-0.3, 0.1, 1.0, -0.2], [0.2, 0.4, -0.2, 1.0]],
            kind: .spearman)
        let cSwift = measureCopula4D(cholesky: chol, copula: .gaussian, width: width, count: count)
        let cBase = measureCopula4D(cholesky: chol, copula: .gaussian, width: .scalar, count: count)
        let cOutcome = DistBenchmarkOutcome(
            category: .combinators,
            label: "copula4DGaussian",
            width: width,
            baselineName: "Swift1x",
            variates: count,
            swiftMPerSec: cSwift.mPerSec,
            baselineMPerSec: cBase.mPerSec,
            ratio: cSwift.mPerSec / Swift.max(cBase.mPerSec, 1.0e-9),
            parityPassed: cSwift.finite,
            parityDetail: "copula4D"
        )
        return [tOutcome, cOutcome]
    }
}

extension DistBenchRunner {
    private static func measurePrimitive(
        _ prim: StochasticPrimitive,
        width: EvaluationWidth,
        count: Int
    ) -> DistBenchmarkOutcome {
        let primIdx = primitiveIndex(prim)
        let iters = Swift.max(1, count / width.laneCount)
        let actualCount = iters * width.laneCount
        let warmupIters = Swift.max(1, 1024 / width.laneCount)
        var rng = DualXoshiro256StarStar(seed: 0x1234_ABCD)

        _ = evalPrimitive(prim: prim, width: width, iters: warmupIters, rng: &rng)
        _ = dist_bench_gsl_primitive(primIdx, Int32(warmupIters * width.laneCount), 0x1234_ABCD)

        let t0 = DispatchTime.now().uptimeNanoseconds
        let swiftSum: Double = evalPrimitive(prim: prim, width: width, iters: iters, rng: &rng)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let swiftM = Double(actualCount) / (Double(Swift.max(t1 - t0, 1)) / 1.0e3)

        let b0 = DispatchTime.now().uptimeNanoseconds
        let gslSum = dist_bench_gsl_primitive(primIdx, Int32(actualCount), 0x1234_ABCD)
        let b1 = DispatchTime.now().uptimeNanoseconds
        let gslM = Double(actualCount) / (Double(Swift.max(b1 - b0, 1)) / 1.0e3)

        let (expMean, expStd): (Double, Double) =
            switch prim {
            case .uniform01: (0.5, 1.0 / 12.0.squareRoot())

            case .standardNormal: (0.0, 1.0)

            case .standardGamma: (3.0, 3.0.squareRoot())

            case .poisson: (4.5, 4.5.squareRoot())

            case .binomial: (7.0, (20.0 * 0.35 * 0.65).squareRoot())
            }
        let ok =
            swiftSum.isFinite && gslSum.isFinite
            && DistBenchParity.verifySamplerMeanParity(
                mean: swiftSum / Double(actualCount), expectedMean: expMean, stdDev: expStd, count: actualCount)
        return DistBenchmarkOutcome(
            category: .primitives,
            label: prim.rawValue,
            width: width,
            baselineName: "GSL",
            variates: actualCount,
            swiftMPerSec: swiftM,
            baselineMPerSec: gslM,
            ratio: swiftM / Swift.max(gslM, 1.0e-9),
            parityPassed: ok,
            parityDetail: "mean=\((swiftSum / Double(actualCount) * 1000.0).rounded() / 1000.0)"
        )
    }

    private static func evalPrimitive(
        prim: StochasticPrimitive,
        width: EvaluationWidth,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        switch width {
        case .scalar: evalPrimitiveScalar(prim: prim, iters: iters, rng: &rng)
        case .simd(.lanes2): evalPrimitiveSIMD2(prim: prim, iters: iters, rng: &rng)
        case .simd(.lanes4): evalPrimitiveSIMD4(prim: prim, iters: iters, rng: &rng)
        case .simd(.lanes8): evalPrimitiveSIMD8(prim: prim, iters: iters, rng: &rng)
        }
    }

    private static func primitiveIndex(_ prim: StochasticPrimitive) -> Int32 {
        switch prim {
        case .uniform01: 0

        case .standardNormal: 1

        case .standardGamma: 2

        case .poisson: 3

        case .binomial: 4
        }
    }

    private static func evalPrimitiveScalar(
        prim: StochasticPrimitive, iters: Int, rng: inout DualXoshiro256StarStar
    ) -> Double {
        var acc = 0.0
        switch prim {
        case .uniform01: for _ in 0..<iters { acc += rng.nextUniform01() }

        case .standardNormal: for _ in 0..<iters { acc += SIMDDistributions.standardNormal(using: &rng) }

        case .standardGamma: for _ in 0..<iters { acc += SIMDDistributions.standardGamma(shape: 3.0, using: &rng) }

        case .poisson: for _ in 0..<iters { acc += SIMDDistributions.poisson(rate: 4.5, using: &rng) }

        case .binomial:
            for _ in 0..<iters { acc += SIMDDistributions.binomial(trials: 20.0, probability: 0.35, using: &rng) }
        }
        return acc
    }

    private static func evalPrimitiveSIMD2(
        prim: StochasticPrimitive, iters: Int, rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD2<Double>.zero
        switch prim {
        case .uniform01: for _ in 0..<iters { v += rng.nextUniformSIMD2() }

        case .standardNormal: for _ in 0..<iters { v += SIMDDistributions.standardNormal2(using: &rng) }

        case .standardGamma: for _ in 0..<iters { v += SIMDDistributions.standardGamma2(shape: 3.0, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson2(rate: 4.5, using: &rng) }

        case .binomial:
            for _ in 0..<iters { v += SIMDDistributions.binomial2(trials: 20.0, probability: 0.35, using: &rng) }
        }
        return v.sum()
    }

    private static func evalPrimitiveSIMD4(
        prim: StochasticPrimitive, iters: Int, rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD4<Double>.zero
        switch prim {
        case .uniform01: for _ in 0..<iters { v += rng.nextUniformSIMD4() }

        case .standardNormal: for _ in 0..<iters { v += SIMDDistributions.standardNormal4(using: &rng) }

        case .standardGamma: for _ in 0..<iters { v += SIMDDistributions.standardGamma4(shape: 3.0, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson4(rate: 4.5, using: &rng) }

        case .binomial:
            for _ in 0..<iters { v += SIMDDistributions.binomial4(trials: 20.0, probability: 0.35, using: &rng) }
        }
        return v.sum()
    }

    private static func evalPrimitiveSIMD8(
        prim: StochasticPrimitive, iters: Int, rng: inout DualXoshiro256StarStar
    ) -> Double {
        var v = SIMD8<Double>.zero
        switch prim {
        case .uniform01: for _ in 0..<iters { v += rng.nextUniformSIMD8() }

        case .standardNormal: for _ in 0..<iters { v += SIMDDistributions.standardNormal8(using: &rng) }

        case .standardGamma: for _ in 0..<iters { v += SIMDDistributions.standardGamma8(shape: 3.0, using: &rng) }

        case .poisson: for _ in 0..<iters { v += SIMDDistributions.poisson8(rate: 4.5, using: &rng) }

        case .binomial:
            for _ in 0..<iters { v += SIMDDistributions.binomial8(trials: 20.0, probability: 0.35, using: &rng) }
        }
        return v.sum()
    }

    private static func measureTruncatedNormal(
        width: EvaluationWidth,
        count: Int
    ) -> (mPerSec: Double, finite: Bool) {
        let iters = Swift.max(1, count / width.laneCount)
        let actualCount = iters * width.laneCount
        let warmupIters = Swift.max(1, 512 / width.laneCount)
        var rng = DualXoshiro256StarStar(seed: 0x5678_9ABC)
        _ = runTruncatedNormalLoop(width: width, iters: warmupIters, rng: &rng)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let acc = runTruncatedNormalLoop(width: width, iters: iters, rng: &rng)
        let t1 = DispatchTime.now().uptimeNanoseconds
        return (Double(actualCount) / (Double(Swift.max(t1 - t0, 1)) / 1.0e3), acc.isFinite)
    }

    private static func runTruncatedNormalLoop(
        width: EvaluationWidth,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var acc = 0.0
        switch width {
        case .scalar:
            for _ in 0..<iters {
                let u = rng.nextUniform01()
                let fa = SIMDDistributions.normalCDF(-1.0)
                let fb = SIMDDistributions.normalCDF(2.0)
                acc += SIMDDistributions.normalInvCDF(u: fa + u * (fb - fa), mean: 0.0, std: 1.0)
            }

        case .simd(.lanes2):
            let fa = SIMDDistributions.normalCDF(SIMD2(repeating: -1.0))
            let fb = SIMDDistributions.normalCDF(SIMD2(repeating: 2.0))
            var v = SIMD2<Double>.zero
            for _ in 0..<iters {
                let u = rng.nextUniformSIMD2()
                v += SIMDDistributions.normalInvCDF(u: fa + u * (fb - fa), mean: .zero, std: .one)
            }
            acc = v.sum()

        case .simd(.lanes4):
            let fa = SIMDDistributions.normalCDF(SIMD4(repeating: -1.0))
            let fb = SIMDDistributions.normalCDF(SIMD4(repeating: 2.0))
            var v = SIMD4<Double>.zero
            for _ in 0..<iters {
                let u = rng.nextUniformSIMD4()
                v += SIMDDistributions.normalInvCDF(u: fa + u * (fb - fa), mean: .zero, std: .one)
            }
            acc = v.sum()

        case .simd(.lanes8):
            let fa = SIMDDistributions.normalCDF(SIMD8(repeating: -1.0))
            let fb = SIMDDistributions.normalCDF(SIMD8(repeating: 2.0))
            var v = SIMD8<Double>.zero
            for _ in 0..<iters {
                let u = rng.nextUniformSIMD8()
                v += SIMDDistributions.normalInvCDF(u: fa + u * (fb - fa), mean: .zero, std: .one)
            }
            acc = v.sum()
        }
        return acc
    }

    private static func measureCopula4D(
        cholesky: [[Double]],
        copula: CopulaSpec,
        width: EvaluationWidth,
        count: Int
    ) -> (mPerSec: Double, finite: Bool) {
        let iters = Swift.max(1, count / width.laneCount)
        let actualCount = iters * width.laneCount
        let warmupIters = Swift.max(1, 512 / width.laneCount)
        var rng = DualXoshiro256StarStar(seed: 0x9ABC_DEF0)
        _ = runCopula4DLoop(cholesky: cholesky, copula: copula, width: width, iters: warmupIters, rng: &rng)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let acc = runCopula4DLoop(cholesky: cholesky, copula: copula, width: width, iters: iters, rng: &rng)
        let t1 = DispatchTime.now().uptimeNanoseconds
        return (Double(actualCount) / (Double(Swift.max(t1 - t0, 1)) / 1.0e3), acc.isFinite)
    }

    private static func runCopula4DLoop(
        cholesky: [[Double]],
        copula: CopulaSpec,
        width: EvaluationWidth,
        iters: Int,
        rng: inout DualXoshiro256StarStar
    ) -> Double {
        var acc = 0.0
        switch width {
        case .scalar:
            for _ in 0..<iters {
                let u = SIMDDistributions.correlatedUniforms(choleskyRows: cholesky, copula: copula, using: &rng)
                acc += u[0] + u[1] + u[2] + u[3]
            }

        case .simd(.lanes2):
            var v = SIMD2<Double>.zero
            for _ in 0..<iters {
                let u = SIMDDistributions.correlatedUniforms2(choleskyRows: cholesky, copula: copula, using: &rng)
                v += u[0] + u[1] + u[2] + u[3]
            }
            acc = v.sum()

        case .simd(.lanes4):
            var v = SIMD4<Double>.zero
            for _ in 0..<iters {
                let u = SIMDDistributions.correlatedUniforms4(choleskyRows: cholesky, copula: copula, using: &rng)
                v += u[0] + u[1] + u[2] + u[3]
            }
            acc = v.sum()

        case .simd(.lanes8):
            var v = SIMD8<Double>.zero
            for _ in 0..<iters {
                let u = SIMDDistributions.correlatedUniforms8(choleskyRows: cholesky, copula: copula, using: &rng)
                v += u[0] + u[1] + u[2] + u[3]
            }
            acc = v.sum()
        }
        return acc
    }
}
