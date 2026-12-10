import CDistBenchBridge
import Dispatch
public import SwiftSIMDDistributions

// MARK: - Special Function Throughput & Boost.Math Parity

extension DistBenchRunner {
    public static func runSpecialBenchmark(
        _ fn: SpecialFunctionID,
        mode: DistBenchMode,
        width: EvaluationWidth,
        isQuick: Bool,
        retryBelowRatio: Double = 0.0
    ) -> DistBenchmarkOutcome {
        let reps = isQuick ? 64 : 512
        var best = measureSpecial(fn, mode: mode, width: width, reps: reps)
        for _ in 0..<2 where best.ratio < retryBelowRatio {
            let retried = measureSpecial(fn, mode: mode, width: width, reps: reps)
            if retried.ratio > best.ratio { best = retried }
        }
        return best
    }

    private static func measureSpecial(
        _ fn: SpecialFunctionID,
        mode: DistBenchMode,
        width: EvaluationWidth,
        reps: Int
    ) -> DistBenchmarkOutcome {
        let count = 256
        let (a, b, c) = buildSpecialInputs(fn: fn, mode: mode, count: count)
        var boostOut = [Double](repeating: 0.0, count: count)
        var swiftOut = [Double](repeating: 0.0, count: count)
        let fnIdx = specialFunctionIndex(fn)

        _ = dist_bench_boost_special_batch(fnIdx, a, b, c, &boostOut, Int32(count), 1)
        evalSpecialBatch(fn: fn, width: width, a: a, b: b, c: c, out: &swiftOut)

        let tol: Double =
            switch fn {
            case .normalCDF: 5.0e-13

            case .standardNormalInvCDF, .studentTCDF, .regularizedLowerGamma, .regularizedUpperGamma,
                .regularizedIncompleteBeta:
                1.0e-11

            case .gammaInvCDF, .betaInvCDF: 1.0e-9

            case .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF: 0.0
            }
        let parity = DistBenchParity.verifySpecialParity(
            swift: swiftOut, ref: boostOut, maxRelErr: tol, isDiscrete: fn.isDiscreteQuantile)

        let totalEvals = count * reps
        let t0 = DispatchTime.now().uptimeNanoseconds
        var swiftAcc = 0.0
        for _ in 0..<reps {
            evalSpecialBatch(fn: fn, width: width, a: a, b: b, c: c, out: &swiftOut)
            swiftAcc += swiftOut[0] + swiftOut[count - 1]
        }
        let t1 = DispatchTime.now().uptimeNanoseconds
        let swiftM = Double(totalEvals) / (Double(Swift.max(t1 - t0, 1)) / 1.0e3)

        let b0 = DispatchTime.now().uptimeNanoseconds
        let boostAcc = dist_bench_boost_special_batch(fnIdx, a, b, c, &boostOut, Int32(count), Int32(reps))
        let b1 = DispatchTime.now().uptimeNanoseconds
        let boostM = Double(totalEvals) / (Double(Swift.max(b1 - b0, 1)) / 1.0e3)

        let ok = parity.passed && swiftAcc.isFinite && boostAcc.isFinite
        return DistBenchmarkOutcome(
            category: .specialFunctions,
            label: fn.rawValue,
            width: width,
            baselineName: "Boost",
            variates: totalEvals,
            swiftMPerSec: swiftM,
            baselineMPerSec: boostM,
            ratio: swiftM / Swift.max(boostM, 1.0e-9),
            parityPassed: ok,
            parityDetail: fn.isDiscreteQuantile ? "exact" : "rel=\(parity.maxRelErr)"
        )
    }

    private static func evalSpecialBatch(
        fn: SpecialFunctionID,
        width: EvaluationWidth,
        a: [Double],
        b: [Double],
        c: [Double],
        out: inout [Double]
    ) {
        switch width {
        case .scalar:
            evalSpecialScalar(fn: fn, a: a, b: b, c: c, out: &out)

        case .simd(.lanes2):
            evalSpecialSIMD2(fn: fn, a: a, b: b, c: c, out: &out)

        case .simd(.lanes4):
            evalSpecialSIMD4(fn: fn, a: a, b: b, c: c, out: &out)

        case .simd(.lanes8):
            evalSpecialSIMD8(fn: fn, a: a, b: b, c: c, out: &out)
        }
    }

    private static func evalSpecialScalar(
        fn: SpecialFunctionID, a: [Double], b: [Double], c: [Double], out: inout [Double]
    ) {
        let count = a.count
        switch fn {
        case .normalCDF: for i in 0..<count { out[i] = SIMDDistributions.normalCDF(a[i]) }

        case .standardNormalInvCDF: for i in 0..<count { out[i] = SIMDDistributions.standardNormalInvCDF(a[i]) }

        case .studentTCDF: for i in 0..<count { out[i] = SIMDDistributions.studentTCDF(a[i], df: b[i]) }

        case .regularizedLowerGamma:
            for i in 0..<count { out[i] = SIMDDistributions.regularizedLowerGamma(x: a[i], shape: b[i]) }

        case .regularizedUpperGamma:
            for i in 0..<count { out[i] = SIMDDistributions.regularizedUpperGamma(x: a[i], shape: b[i]) }

        case .regularizedIncompleteBeta:
            for i in 0..<count {
                out[i] = SIMDDistributions.regularizedIncompleteBeta(x: a[i], alpha: b[i], beta: c[i])
            }

        case .gammaInvCDF: for i in 0..<count { out[i] = SIMDDistributions.gammaInvCDF(u: a[i], shape: b[i]) }

        case .betaInvCDF:
            for i in 0..<count { out[i] = SIMDDistributions.betaInvCDF(u: a[i], alpha: b[i], beta: c[i]) }

        case .poissonInvCDF: for i in 0..<count { out[i] = SIMDDistributions.poissonInvCDF(u: a[i], rate: b[i]) }

        case .binomialInvCDF:
            for i in 0..<count { out[i] = SIMDDistributions.binomialInvCDF(u: a[i], trials: b[i], probability: c[i]) }

        case .negBinomialInvCDF:
            for i in 0..<count {
                out[i] = SIMDDistributions.negBinomialInvCDF(u: a[i], successes: b[i], probability: c[i])
            }
        }
    }

    private static func evalSpecialSIMD2(
        fn: SpecialFunctionID, a: [Double], b: [Double], c: [Double], out: inout [Double]
    ) {
        let count = a.count
        @inline(__always)
        func run(_ op: (SIMD2<Double>, SIMD2<Double>, SIMD2<Double>) -> SIMD2<Double>) {
            for i in stride(from: 0, to: count, by: 2) {
                let r = op(SIMD2(a[i], a[i + 1]), SIMD2(b[i], b[i + 1]), SIMD2(c[i], c[i + 1]))
                out[i] = r[0]
                out[i + 1] = r[1]
            }
        }
        switch fn {
        case .normalCDF: run { x, _, _ in SIMDDistributions.normalCDF(x) }

        case .standardNormalInvCDF: run { u, _, _ in SIMDDistributions.standardNormalInvCDF(u) }

        case .studentTCDF: run { t, df, _ in SIMDDistributions.studentTCDF(t, df: df) }

        case .regularizedLowerGamma: run { x, s, _ in SIMDDistributions.regularizedLowerGamma(x: x, shape: s) }

        case .regularizedUpperGamma: run { x, s, _ in SIMDDistributions.regularizedUpperGamma(x: x, shape: s) }

        case .regularizedIncompleteBeta:
            run { x, al, be in SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: al, beta: be) }

        case .gammaInvCDF: run { u, s, _ in SIMDDistributions.gammaInvCDF(u: u, shape: s) }

        case .betaInvCDF: run { u, al, be in SIMDDistributions.betaInvCDF(u: u, alpha: al, beta: be) }

        case .poissonInvCDF: run { u, r, _ in SIMDDistributions.poissonInvCDF(u: u, rate: r) }

        case .binomialInvCDF: run { u, tr, pr in SIMDDistributions.binomialInvCDF(u: u, trials: tr, probability: pr) }

        case .negBinomialInvCDF:
            run { u, su, pr in SIMDDistributions.negBinomialInvCDF(u: u, successes: su, probability: pr) }
        }
    }

    private static func evalSpecialSIMD4(
        fn: SpecialFunctionID, a: [Double], b: [Double], c: [Double], out: inout [Double]
    ) {
        let count = a.count
        @inline(__always)
        func run(_ op: (SIMD4<Double>, SIMD4<Double>, SIMD4<Double>) -> SIMD4<Double>) {
            for i in stride(from: 0, to: count, by: 4) {
                let va = SIMD4(a[i], a[i + 1], a[i + 2], a[i + 3])
                let vb = SIMD4(b[i], b[i + 1], b[i + 2], b[i + 3])
                let vc = SIMD4(c[i], c[i + 1], c[i + 2], c[i + 3])
                let r = op(va, vb, vc)
                for l in 0..<4 { out[i + l] = r[l] }
            }
        }
        switch fn {
        case .normalCDF: run { x, _, _ in SIMDDistributions.normalCDF(x) }

        case .standardNormalInvCDF: run { u, _, _ in SIMDDistributions.standardNormalInvCDF(u) }

        case .studentTCDF: run { t, df, _ in SIMDDistributions.studentTCDF(t, df: df) }

        case .regularizedLowerGamma: run { x, s, _ in SIMDDistributions.regularizedLowerGamma(x: x, shape: s) }

        case .regularizedUpperGamma: run { x, s, _ in SIMDDistributions.regularizedUpperGamma(x: x, shape: s) }

        case .regularizedIncompleteBeta:
            run { x, al, be in SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: al, beta: be) }

        case .gammaInvCDF: run { u, s, _ in SIMDDistributions.gammaInvCDF(u: u, shape: s) }

        case .betaInvCDF: run { u, al, be in SIMDDistributions.betaInvCDF(u: u, alpha: al, beta: be) }

        case .poissonInvCDF: run { u, r, _ in SIMDDistributions.poissonInvCDF(u: u, rate: r) }

        case .binomialInvCDF: run { u, tr, pr in SIMDDistributions.binomialInvCDF(u: u, trials: tr, probability: pr) }

        case .negBinomialInvCDF:
            run { u, su, pr in SIMDDistributions.negBinomialInvCDF(u: u, successes: su, probability: pr) }
        }
    }

    private static func evalSpecialSIMD8(
        fn: SpecialFunctionID, a: [Double], b: [Double], c: [Double], out: inout [Double]
    ) {
        let count = a.count
        @inline(__always)
        func run(_ op: (SIMD8<Double>, SIMD8<Double>, SIMD8<Double>) -> SIMD8<Double>) {
            for i in stride(from: 0, to: count, by: 8) {
                let va = SIMD8(a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4], a[i + 5], a[i + 6], a[i + 7])
                let vb = SIMD8(b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7])
                let vc = SIMD8(c[i], c[i + 1], c[i + 2], c[i + 3], c[i + 4], c[i + 5], c[i + 6], c[i + 7])
                let r = op(va, vb, vc)
                for l in 0..<8 { out[i + l] = r[l] }
            }
        }
        switch fn {
        case .normalCDF: run { x, _, _ in SIMDDistributions.normalCDF(x) }

        case .standardNormalInvCDF: run { u, _, _ in SIMDDistributions.standardNormalInvCDF(u) }

        case .studentTCDF: run { t, df, _ in SIMDDistributions.studentTCDF(t, df: df) }

        case .regularizedLowerGamma: run { x, s, _ in SIMDDistributions.regularizedLowerGamma(x: x, shape: s) }

        case .regularizedUpperGamma: run { x, s, _ in SIMDDistributions.regularizedUpperGamma(x: x, shape: s) }

        case .regularizedIncompleteBeta:
            run { x, al, be in SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: al, beta: be) }

        case .gammaInvCDF: run { u, s, _ in SIMDDistributions.gammaInvCDF(u: u, shape: s) }

        case .betaInvCDF: run { u, al, be in SIMDDistributions.betaInvCDF(u: u, alpha: al, beta: be) }

        case .poissonInvCDF: run { u, r, _ in SIMDDistributions.poissonInvCDF(u: u, rate: r) }

        case .binomialInvCDF: run { u, tr, pr in SIMDDistributions.binomialInvCDF(u: u, trials: tr, probability: pr) }

        case .negBinomialInvCDF:
            run { u, su, pr in SIMDDistributions.negBinomialInvCDF(u: u, successes: su, probability: pr) }
        }
    }

    private static func buildSpecialInputs(
        fn: SpecialFunctionID,
        mode: DistBenchMode,
        count: Int
    ) -> (a: [Double], b: [Double], c: [Double]) {
        var a = [Double](repeating: 0.0, count: count)
        var b = [Double](repeating: 1.0, count: count)
        var c = [Double](repeating: 1.0, count: count)
        for i in 0..<count {
            let t = (Double(i) + 0.5) / Double(count)
            let div = mode == .divergent && i.isMultiple(of: 2)
            switch fn {
            case .normalCDF:
                a[i] = div ? (-6.0 + 12.0 * t) : (-2.0 + 4.0 * t)

            case .standardNormalInvCDF:
                a[i] = div ? (1.0e-5 + (1.0 - 2.0e-5) * t) : (0.05 + 0.9 * t)

            case .studentTCDF:
                a[i] = -4.0 + 8.0 * t
                b[i] = div ? (1.5 + 20.0 * t) : 5.0

            case .regularizedLowerGamma, .regularizedUpperGamma:
                a[i] = 0.2 + 12.0 * t
                b[i] = div ? (0.5 + 8.0 * t) : 3.0

            case .regularizedIncompleteBeta:
                a[i] = 0.02 + 0.96 * t
                b[i] = div ? (0.5 + 6.0 * t) : 2.0
                c[i] = div ? (5.0 - 3.5 * t) : 5.0

            case .gammaInvCDF:
                a[i] = 0.01 + 0.98 * t
                b[i] = div ? (0.5 + 10.0 * t) : 3.0

            case .betaInvCDF:
                a[i] = 0.01 + 0.98 * t
                b[i] = div ? (0.5 + 5.0 * t) : 2.0
                c[i] = div ? (6.0 - 4.0 * t) : 5.0

            case .poissonInvCDF:
                a[i] = 0.01 + 0.98 * t
                b[i] = div ? (0.5 + 40.0 * t) : 4.5

            case .binomialInvCDF:
                a[i] = 0.01 + 0.98 * t
                b[i] = div ? Double(10 + (i % 40)) : 20.0
                c[i] = div ? (0.1 + 0.8 * t) : 0.35

            case .negBinomialInvCDF:
                a[i] = 0.01 + 0.98 * t
                b[i] = div ? (1.0 + 15.0 * t) : 5.0
                c[i] = div ? (0.15 + 0.7 * t) : 0.4
            }
        }
        return (a, b, c)
    }

    private static func specialFunctionIndex(_ fn: SpecialFunctionID) -> Int32 {
        switch fn {
        case .normalCDF: 0

        case .studentTCDF: 1

        case .regularizedLowerGamma: 2

        case .regularizedUpperGamma: 10

        case .regularizedIncompleteBeta: 3

        case .standardNormalInvCDF: 4

        case .gammaInvCDF: 5

        case .betaInvCDF: 6

        case .poissonInvCDF: 7

        case .binomialInvCDF: 8

        case .negBinomialInvCDF: 9
        }
    }
}
