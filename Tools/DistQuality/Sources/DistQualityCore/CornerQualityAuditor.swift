import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import SwiftSIMDMath

// MARK: - Corner Regime & Ziggurat Deep-Tail Quality Audits

public enum CornerQualityAuditor: Sendable {
    public static func auditCornerRegimes(profile: QualityProfile) -> [QualityCheckResult] {
        let n = profile.cornerN
        return DistributionID.allCases.map { id in
            switch id {
            case .uniform:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0001,
                    dist: .uniform(
                        min: SIMD8(repeating: -1_000_000.0), max: SIMD8(repeating: -999_999.999)),
                    expMean: -999_999.9995, expStd: 0.001 / 12.0.squareRoot())

            case .normal:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0002,
                    dist: .normal(
                        mean: SIMD8(repeating: -5000.0), std: SIMD8(repeating: 1.0e-4)),
                    expMean: -5000.0, expStd: 1.0e-4)

            case .triangular:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0010,
                    dist: .triangular(
                        min: .zero, mode: .zero, max: SIMD8(repeating: 10.0)),
                    expMean: 10.0 / 3.0, expStd: (100.0 / 18.0).squareRoot())

            case .pert:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0020,
                    dist: .pert(
                        min: .zero, mode: SIMD8(repeating: 0.5), max: SIMD8(repeating: 100.0)),
                    expMean: 102.0 / 6.0, expStd: ((102.0 / 6.0) * (100.0 - 102.0 / 6.0) / 7.0).squareRoot())

            case .logNormal: verifyLogNormal(n: n)

            case .studentT: verifyStudentT(n: n)

            case .beta:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0050,
                    dist: .beta(
                        alpha: SIMD8(repeating: 0.3), beta: SIMD8(repeating: 0.3)),
                    expMean: 0.5, expStd: (0.09 / (0.36 * 1.6)).squareRoot())

            case .gamma:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0060,
                    dist: .gamma(
                        shape: SIMD8(repeating: 0.2), scale: SIMD8(repeating: 1.5)),
                    expMean: 0.3, expStd: 0.2.squareRoot() * 1.5)

            case .exponential:
                verifyContinuous(
                    id, n: n, seed: 0xC001_0070,
                    dist: .exponential(
                        rate: SIMD8(repeating: 10_000.0)), expMean: 1.0e-4, expStd: 1.0e-4)

            case .bernoulli:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0001,
                    dist: .bernoulli(
                        probability: SIMD8(repeating: 0.001)), expMean: 0.001, expStd: (0.001 * 0.999).squareRoot())

            case .categorical: verifyCategorical(n: n)

            case .discreteUniform:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0020,
                    dist: .discreteUniform(
                        min: SIMD8(repeating: -1000.0), max: SIMD8(repeating: 1000.0)),
                    expMean: 0.0, expStd: ((2001.0 * 2001.0 - 1.0) / 12.0).squareRoot())

            case .geometric:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0030,
                    dist: .geometric(
                        probability: SIMD8(repeating: 0.01)), expMean: 99.0, expStd: 0.99.squareRoot() / 0.01)

            case .poisson:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0040,
                    dist: .poisson(
                        rate: SIMD8(repeating: 500.0)), expMean: 500.0, expStd: 500.0.squareRoot())

            case .negativeBinomial:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0050,
                    dist: .negativeBinomial(
                        successes: SIMD8(repeating: 0.5), probability: SIMD8(repeating: 0.2)),
                    expMean: 2.0, expStd: (0.5 * 0.8 / 0.04).squareRoot())

            case .binomial:
                verifyDiscrete(
                    id, n: n, seed: 0xC002_0060,
                    dist: .binomial(
                        trials: SIMD8(repeating: 1000.0), probability: SIMD8(repeating: 0.001)),
                    expMean: 1.0, expStd: (1000.0 * 0.001 * 0.999).squareRoot())

            case .dirichlet: verifyDirichletCorner(n: n)
            }
        }
    }

    public static func auditZigguratDeepTails(profile: QualityProfile) -> QualityCheckResult {
        let total = profile.zigguratTailN
        var rng = DualXoshiro256StarStar(seed: 0xFACE_B00C_0000_0001)
        var samples: [Double] = []
        samples.reserveCapacity(total)
        for _ in 0..<(total / 8) {
            let v = SIMDDistributions.standardNormal8(using: &rng)
            for lane in 0..<8 { samples.append(v[lane]) }
        }
        return evaluateNormalTailSamples(samples: samples)
    }

    public static func evaluateNormalTailSamples(samples: [Double], maxA2: Double = 6.5) -> QualityCheckResult {
        let n = samples.count
        let m = StatQualityMetrics.sampleMoments(samples)
        let a2 = StatQualityMetrics.andersonDarlingA2(samples) { SIMDDistributions.normalCDF($0) }
        var hits35 = 0
        var hits40 = 0
        for z in samples {
            let az = Swift.abs(z)
            if az > 3.5 { hits35 += 1 }
            if az > 4.0 { hits40 += 1 }
        }
        let p35 = 2.0 * (1.0 - SIMDDistributions.normalCDF(3.5))
        let p40 = 2.0 * (1.0 - SIMDDistributions.normalCDF(4.0))
        let exp35 = Double(n) * p35
        let exp40 = Double(n) * p40
        let sd35 = (exp35 * (1.0 - p35)).squareRoot()
        let sd40 = (exp40 * (1.0 - p40)).squareRoot()

        var fail: String?
        if Swift.abs(m.mean) > 5.0 / Double(n).squareRoot() {
            fail = "mean \(m.mean) out of 5-sigma"
        } else if Swift.abs(m.stdDev - 1.0) > 0.015 {
            fail = "std \(m.stdDev) != 1.0"
        } else if !a2.isFinite || a2 > maxA2 {
            fail = "A^2=\(a2) > \(maxA2)"
        } else if Swift.abs(Double(hits35) - exp35) > Swift.max(10.0, 5.5 * sd35) {
            fail = "|Z|>3.5 hits \(hits35) vs expected \(Int(exp35))"
        } else if Swift.abs(Double(hits40) - exp40) > Swift.max(8.0, 5.5 * sd40) {
            fail = "|Z|>4.0 hits \(hits40) vs expected \(Int(exp40))"
        }
        return QualityCheckResult(
            suite: "ZigguratTail", label: "standardNormal8", passed: fail == nil, samples: n,
            metricSummary: "A2=\(round4(a2)), hits3.5=\(hits35), hits4.0=\(hits40)",
            failureReason: fail)
    }
}

extension CornerQualityAuditor {
    private static func draw(_ dist: ScalarDistribution<SIMD8<Double>>, n: Int, seed: UInt64) -> [Double] {
        var rng = DualXoshiro256StarStar(seed: seed)
        var samples: [Double] = []
        samples.reserveCapacity(n)
        for _ in 0..<(n / 8) {
            let v = DistributionOracleCatalog.sample8(dist, rng: &rng)
            for lane in 0..<8 { samples.append(v[lane]) }
        }
        return samples
    }

    private static func verifyContinuous(
        _ id: DistributionID,
        n: Int,
        seed: UInt64,
        dist: ScalarDistribution<SIMD8<Double>>,
        expMean: Double,
        expStd: Double
    ) -> QualityCheckResult {
        let samples = draw(dist, n: n, seed: seed)
        let m = StatQualityMetrics.sampleMoments(samples)
        let a2 = StatQualityMetrics.andersonDarlingA2(samples) { x in
            DistributionOracleCatalog.cdf8(dist, x: SIMD8(repeating: x))[0]
        }
        let meanTol = Swift.max(1.0e-6, 5.5 * expStd / Double(n).squareRoot())
        let ok =
            Swift.abs(m.mean - expMean) <= meanTol
            && Swift.abs(m.stdDev - expStd) <= Swift.max(1.0e-6, 0.05 * expStd)
            && a2.isFinite && a2 <= 6.5
        return QualityCheckResult(
            suite: "CornerRegime", label: id.rawValue, passed: ok, samples: n,
            metricSummary: "A2=\(round4(a2)), mean=\(round4(m.mean))",
            failureReason: ok ? nil : "Corner continuous failed (A2=\(a2), mean=\(m.mean))")
    }

    private static func verifyLogNormal(n: Int) -> QualityCheckResult {
        let dist = ScalarDistribution.logNormal(mu: .zero, sigma: SIMD8(repeating: 1.5))
        let samples = draw(dist, n: n, seed: 0xC001_0030)
        let a2 = StatQualityMetrics.andersonDarlingA2(samples) { x in
            DistributionOracleCatalog.cdf8(dist, x: SIMD8(repeating: x))[0]
        }
        let ok = samples.allSatisfy { $0 > 0.0 && $0.isFinite } && a2.isFinite && a2 <= 6.5
        return QualityCheckResult(
            suite: "CornerRegime", label: "logNormal", passed: ok, samples: n,
            metricSummary: "A2=\(round4(a2))", failureReason: ok ? nil : "logNormal corner A2=\(a2)")
    }

    private static func verifyStudentT(n: Int) -> QualityCheckResult {
        let cauchy = ScalarDistribution.studentT(df: SIMD8<Double>.one, loc: .zero, scale: .one)
        let cSamples = draw(cauchy, n: n, seed: 0xC001_0040)
        let a2Cauchy = StatQualityMetrics.andersonDarlingA2(cSamples) { x in
            0.5 + SIMDMath.atan(x) / Double.pi
        }
        let t25 = ScalarDistribution.studentT(df: SIMD8(repeating: 2.5), loc: .zero, scale: .one)
        let t25Samples = draw(t25, n: n, seed: 0xC001_0042)
        let a2T25 = StatQualityMetrics.andersonDarlingA2(t25Samples) { x in
            DistributionOracleCatalog.cdf8(t25, x: SIMD8(repeating: x))[0]
        }
        let ok = a2Cauchy.isFinite && a2Cauchy <= 6.5 && a2T25.isFinite && a2T25 <= 6.5
        return QualityCheckResult(
            suite: "CornerRegime", label: "studentT", passed: ok, samples: n,
            metricSummary: "A2_cauchy=\(round4(a2Cauchy)), A2_t2.5=\(round4(a2T25))",
            failureReason: ok ? nil : "Student-t corner A2 failed")
    }

    private static func verifyDiscrete(
        _ id: DistributionID,
        n: Int,
        seed: UInt64,
        dist: ScalarDistribution<SIMD8<Double>>,
        expMean: Double,
        expStd: Double
    ) -> QualityCheckResult {
        let samples = draw(dist, n: n, seed: seed)
        let m = StatQualityMetrics.sampleMoments(samples)
        let meanTol = Swift.max(0.01, 5.5 * expStd / Double(n).squareRoot())
        let stdTol = Swift.max(0.01, 0.06 * expStd)
        let ok =
            samples.allSatisfy { $0.isFinite && $0.rounded() == $0 }
            && Swift.abs(m.mean - expMean) <= meanTol
            && Swift.abs(m.stdDev - expStd) <= stdTol
        return QualityCheckResult(
            suite: "CornerRegime", label: id.rawValue, passed: ok, samples: n,
            metricSummary: "mean=\(round4(m.mean)), std=\(round4(m.stdDev))",
            failureReason: ok ? nil : "Discrete corner moments failed (mean=\(m.mean), std=\(m.stdDev))")
    }

    private static func verifyCategorical(n: Int) -> QualityCheckResult {
        let weights = [1.0e-3, 1.0, 1000.0]
        let values = [-50.0, 0.0, 100.0]
        let dist = ScalarDistribution.categorical(
            weights: weights.map { SIMD8(repeating: $0) }, values: values.map { SIMD8(repeating: $0) })
        let samples = draw(dist, n: n, seed: 0xC002_0010)
        let totalW = weights.reduce(0.0, +)
        var ok = samples.allSatisfy { values.contains($0) }
        for (v, w) in zip(values, weights) {
            let emp = Double(samples.filter { $0 == v }.count) / Double(n)
            if Swift.abs(emp - w / totalW) > 0.01 { ok = false }
        }
        return QualityCheckResult(
            suite: "CornerRegime", label: "categorical", passed: ok, samples: n,
            metricSummary: "maxFreqDelta<=0.01", failureReason: ok ? nil : "Categorical corner frequency mismatch")
    }

    private static func verifyDirichletCorner(n: Int) -> QualityCheckResult {
        let alphas = [0.2, 0.3, 0.5]
        let alphaVecs = alphas.map { SIMD8<Double>(repeating: $0) }
        var rng = DualXoshiro256StarStar(seed: 0xC002_0070)
        var col0: [Double] = []
        col0.reserveCapacity(n)
        var ok = true
        for _ in 0..<(n / 8) {
            let draw = SIMDDistributions.dirichlet(alphas: alphaVecs, using: &rng)
            for lane in 0..<8 {
                let sum = draw.reduce(0.0) { $0 + $1[lane] }
                if Swift.abs(sum - 1.0) > 1.0e-13 { ok = false }
                col0.append(draw[0][lane])
            }
        }
        let m = StatQualityMetrics.sampleMoments(col0)
        if Swift.abs(m.mean - 0.2) > 0.01 { ok = false }
        return QualityCheckResult(
            suite: "CornerRegime", label: "dirichlet", passed: ok, samples: n,
            metricSummary: "mean0=\(round4(m.mean))", failureReason: ok ? nil : "Dirichlet corner failed")
    }

    private static func round4(_ x: Double) -> Double {
        (x * 10_000.0).rounded() / 10_000.0
    }
}
