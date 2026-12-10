import CDistBenchBridge
import Dispatch
public import SwiftSIMDDistributions
public import SwiftSIMDDistributionsTestSupport

// MARK: - Special Function Throughput & Boost.Math Parity

extension DistBenchRunner {
    public static func runSpecialBenchmark(
        _ fn: SpecialFunctionID,
        mode: DistBenchMode,
        width: StatEvaluationWidth,
        isQuick: Bool,
        retryBelowRatio: Double = 0.0
    ) -> DistBenchmarkOutcome {
        let reps = isQuick ? 64 : 512
        var best = measureSpecial(fn, mode: mode, width: width, reps: reps)
        if best.ratio < retryBelowRatio {
            let retried = measureSpecial(fn, mode: mode, width: width, reps: reps)
            if retried.ratio > best.ratio { best = retried }
        }
        return best
    }

    private static func measureSpecial(
        _ fn: SpecialFunctionID,
        mode: DistBenchMode,
        width: StatEvaluationWidth,
        reps: Int
    ) -> DistBenchmarkOutcome {
        let count = 256
        let (a, b, c) = buildSpecialInputs(fn: fn, mode: mode, count: count)
        var boostOut = [Double](repeating: 0.0, count: count)
        let fnIdx = specialFunctionIndex(fn)

        _ = dist_bench_boost_special_batch(fnIdx, a, b, c, &boostOut, Int32(count), 1)
        let swiftOut = evalSpecialBatch(fn: fn, width: width, a: a, b: b, c: c)

        let tol: Double =
            switch fn {
            case .normalCDF: 5.0e-13

            case .standardNormalInvCDF, .studentTCDF, .regularizedLowerGamma, .regularizedIncompleteBeta: 1.0e-11

            case .gammaInvCDF, .betaInvCDF: 1.0e-9

            case .poissonInvCDF, .binomialInvCDF, .negBinomialInvCDF: 0.0
            }
        let parity = DistBenchParity.verifySpecialParity(
            swift: swiftOut, ref: boostOut, maxRelErr: tol, isDiscrete: fn.isDiscreteQuantile)

        let totalEvals = count * reps
        let t0 = DispatchTime.now().uptimeNanoseconds
        var swiftAcc = 0.0
        for _ in 0..<reps {
            let res = evalSpecialBatch(fn: fn, width: width, a: a, b: b, c: c)
            swiftAcc += res[0] + res[count - 1]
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
        width: StatEvaluationWidth,
        a: [Double],
        b: [Double],
        c: [Double]
    ) -> [Double] {
        let count = a.count
        var out = [Double](repeating: 0.0, count: count)
        switch width {
        case .scalar:
            for i in 0..<count {
                out[i] =
                    switch fn.arity {
                    case .unary: fn.evaluateUnary(a[i])

                    case .binary: fn.evaluateBinary(a[i], b[i])

                    case .ternary: fn.evaluateTernary(a[i], b[i], c[i])
                    }
            }

        case .lanes2:
            for i in stride(from: 0, to: count, by: 2) {
                let va = SIMD2(a[i], a[i + 1])
                let vb = SIMD2(b[i], b[i + 1])
                let vc = SIMD2(c[i], c[i + 1])
                let r: SIMD2<Double> =
                    switch fn.arity {
                    case .unary: fn.evaluateUnary(va)

                    case .binary: fn.evaluateBinary(va, vb)

                    case .ternary: fn.evaluateTernary(va, vb, vc)
                    }
                out[i] = r[0]
                out[i + 1] = r[1]
            }

        case .lanes4:
            for i in stride(from: 0, to: count, by: 4) {
                let va = SIMD4(a[i], a[i + 1], a[i + 2], a[i + 3])
                let vb = SIMD4(b[i], b[i + 1], b[i + 2], b[i + 3])
                let vc = SIMD4(c[i], c[i + 1], c[i + 2], c[i + 3])
                let r: SIMD4<Double> =
                    switch fn.arity {
                    case .unary: fn.evaluateUnary(va)

                    case .binary: fn.evaluateBinary(va, vb)

                    case .ternary: fn.evaluateTernary(va, vb, vc)
                    }
                for l in 0..<4 { out[i + l] = r[l] }
            }

        case .lanes8:
            for i in stride(from: 0, to: count, by: 8) {
                let va = SIMD8(a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4], a[i + 5], a[i + 6], a[i + 7])
                let vb = SIMD8(b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7])
                let vc = SIMD8(c[i], c[i + 1], c[i + 2], c[i + 3], c[i + 4], c[i + 5], c[i + 6], c[i + 7])
                let r: SIMD8<Double> =
                    switch fn.arity {
                    case .unary: fn.evaluateUnary(va)

                    case .binary: fn.evaluateBinary(va, vb)

                    case .ternary: fn.evaluateTernary(va, vb, vc)
                    }
                for l in 0..<8 { out[i + l] = r[l] }
            }
        }
        return out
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

            case .regularizedLowerGamma:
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
