import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Truncated Distribution Quality Audits

public enum TruncatedQualityAuditor: Sendable {
    public static func auditAllTruncatedDistributions(profile: QualityProfile) -> [QualityCheckResult] {
        let n = profile.truncN
        let batches = n / 8
        var results: [QualityCheckResult] = []

        for (idx, id) in DistributionID.truncatableCases.enumerated() {
            let spec = DistributionOracleCatalog.spec(for: id)
            let (a, b) = spec.truncationTwoSided
            let (ta, tb) = spec.truncationTail
            let modes: [(name: String, min: Double?, max: Double?)] = [
                ("two-sided", a, b),
                ("lower-only", a, nil),
                ("upper-only", nil, b),
                ("tail-slice", ta, tb)
            ]

            for (mIdx, mode) in modes.enumerated() {
                var rng = DualXoshiro256StarStar(seed: 0x1111_0000 &+ UInt64(idx * 16 + mIdx))
                let min8 = mode.min.map { SIMD8<Double>(repeating: $0) }
                let max8 = mode.max.map { SIMD8<Double>(repeating: $0) }
                let min2 = mode.min.map { SIMD2<Double>(repeating: $0) }
                let max2 = mode.max.map { SIMD2<Double>(repeating: $0) }

                var samples: [Double] = []
                samples.reserveCapacity(n)
                for _ in 0..<batches {
                    let x = DistributionOracleCatalog.truncatedInvCDF8(
                        id: id, u: rng.nextUniformSIMD8(), min: min8, max: max8)
                    for lane in 0..<8 { samples.append(x[lane]) }
                }

                let label = "\(id.rawValue)(\(mode.name))"
                if id.isDiscrete {
                    results.append(
                        evaluateDiscreteTruncated(
                            label: label, samples: samples, min: mode.min, max: mode.max
                        ) { xVal in
                            DistributionOracleCatalog.truncatedCDF2(
                                id: id, x: SIMD2(repeating: xVal), min: min2, max: max2)[0]
                        })
                } else {
                    results.append(
                        evaluateTruncatedSamples(
                            label: label, samples: samples, min: mode.min, max: mode.max
                        ) { xVal in
                            DistributionOracleCatalog.truncatedCDF2(
                                id: id, x: SIMD2(repeating: xVal), min: min2, max: max2)[0]
                        })
                }
            }
        }
        return results
    }

    public static func evaluateTruncatedSamples(
        label: String,
        samples: [Double],
        min: Double?,
        max: Double?,
        truncatedCDF: (Double) -> Double,
        maxA2: Double = 6.5
    ) -> QualityCheckResult {
        let n = samples.count
        for x in samples {
            if !x.isFinite {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "non-finite", failureReason: "Non-finite truncated sample \(x)")
            }
            if let lo = min, x < lo {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "bounds", failureReason: "Truncated sample \(x) < \(lo)")
            }
            if let hi = max, x > hi {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "bounds", failureReason: "Truncated sample \(x) > \(hi)")
            }
        }
        let a2 = StatQualityMetrics.andersonDarlingA2(samples, cdf: truncatedCDF)
        let ok = a2.isFinite && a2 <= maxA2
        return QualityCheckResult(
            suite: "Truncated", label: label, passed: ok, samples: n,
            metricSummary: "A2=\((a2 * 10_000.0).rounded() / 10_000.0)",
            failureReason: ok ? nil : "Truncated A^2=\(a2) > \(maxA2)")
    }

    private static func evaluateDiscreteTruncated(
        label: String,
        samples: [Double],
        min: Double?,
        max: Double?,
        truncatedCDF: (Double) -> Double
    ) -> QualityCheckResult {
        let n = samples.count
        for x in samples {
            if !x.isFinite {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "non-finite", failureReason: "Non-finite truncated sample \(x)")
            }
            if let lo = min, x < lo {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "bounds", failureReason: "Sample \(x) < \(lo)")
            }
            if let hi = max, x > hi {
                return QualityCheckResult(
                    suite: "Truncated", label: label, passed: false, samples: n,
                    metricSummary: "bounds", failureReason: "Sample \(x) > \(hi)")
            }
        }
        var maxDiff = 0.0
        for pt in Set(samples).sorted() {
            let empCDF = Double(samples.filter { $0 <= pt }.count) / Double(n)
            let theoCDF = truncatedCDF(pt)
            let diff = Swift.abs(empCDF - theoCDF)
            if diff > maxDiff { maxDiff = diff }
        }
        let ok = maxDiff <= 0.025
        return QualityCheckResult(
            suite: "Truncated", label: label, passed: ok, samples: n,
            metricSummary: "maxCDFDelta=\((maxDiff * 10_000.0).rounded() / 10_000.0)",
            failureReason: ok ? nil : "Discrete truncated CDF delta \(maxDiff) > 0.025")
    }
}
