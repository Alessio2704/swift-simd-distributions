import SwiftSIMDMath
import Testing

// MARK: - Statistical & Rank Correlation Helpers

enum StatisticalHelpers {
    struct FourMoments: Sendable {
        let mean: Double
        let stdDev: Double
        let skewness: Double
        let excessKurtosis: Double
    }

    static func sampleMoments(_ values: [Double]) -> FourMoments {
        let n = Double(values.count)
        let mean = values.reduce(0.0, +) / n
        var m2 = 0.0
        var m3 = 0.0
        var m4 = 0.0
        for x in values {
            let d = x - mean
            let d2 = d * d
            m2 += d2
            m3 += d2 * d
            m4 += d2 * d2
        }
        let variance = m2 / n
        let stdDev = variance.squareRoot()
        let skew = stdDev > 0.0 ? (m3 / n) / (variance * stdDev) : 0.0
        let kurt = variance > 0.0 ? (m4 / n) / (variance * variance) - 3.0 : 0.0
        return FourMoments(mean: mean, stdDev: stdDev, skewness: skew, excessKurtosis: kurt)
    }

    /// One-sample Kolmogorov-Smirnov statistic `D_n = sup |F_n(x) - F(x)|`.
    static func kolmogorovSmirnovD(_ samples: [Double], cdf: (Double) -> Double) -> Double {
        let sorted = samples.sorted()
        let n = Double(sorted.count)
        var maxD = 0.0
        for (i, x) in sorted.enumerated() {
            let f = cdf(x)
            let upper = Double(i + 1) / n - f
            let lower = f - Double(i) / n
            maxD = Swift.max(maxD, Swift.max(Swift.abs(upper), Swift.abs(lower)))
        }
        return maxD
    }

    /// Two-sample Kolmogorov-Smirnov statistic `D_{n,m} = sup |F_n(x) - G_m(x)|`.
    static func twoSampleKS(_ a: [Double], _ b: [Double]) -> Double {
        let sa = a.sorted()
        let sb = b.sorted()
        let na = Double(sa.count)
        let nb = Double(sb.count)
        var ia = 0
        var ib = 0
        var maxD = 0.0
        while ia < sa.count, ib < sb.count {
            let va = sa[ia]
            let vb = sb[ib]
            if va <= vb {
                while ia < sa.count, sa[ia] == va { ia += 1 }
            }
            if vb <= va {
                while ib < sb.count, sb[ib] == vb { ib += 1 }
            }
            maxD = Swift.max(maxD, Swift.abs(Double(ia) / na - Double(ib) / nb))
        }
        return maxD
    }

    /// Pearson correlation coefficient between two equal-length arrays.
    static func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        let n = Double(xs.count)
        let mx = xs.reduce(0.0, +) / n
        let my = ys.reduce(0.0, +) / n
        var num = 0.0
        var dx2 = 0.0
        var dy2 = 0.0
        for i in xs.indices {
            let dx = xs[i] - mx
            let dy = ys[i] - my
            num += dx * dy
            dx2 += dx * dx
            dy2 += dy * dy
        }
        let denom = (dx2 * dy2).squareRoot()
        return denom > 0.0 ? num / denom : 0.0
    }

    /// Tie-adjusted Spearman rank correlation `rho_s`.
    static func spearmanCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        pearsonCorrelation(averageRanks(xs), averageRanks(ys))
    }

    static func averageRanks(_ values: [Double]) -> [Double] {
        let n = values.count
        let order = (0..<n).sorted { values[$0] < values[$1] }
        var ranks = [Double](repeating: 0.0, count: n)
        var i = 0
        while i < n {
            var j = i + 1
            while j < n, values[order[j]] == values[order[i]] { j += 1 }
            let avgRank = 0.5 * Double(i + j - 1) + 1.0
            for k in i..<j { ranks[order[k]] = avgRank }
            i = j
        }
        return ranks
    }

    /// Computes discrete Chi-squared statistic with automatic tail pooling where expected count < 5.
    static func discreteChiSquared(
        samples: [Double],
        support: ClosedRange<Int>,
        pmf: (Int) -> Double
    ) -> (statistic: Double, dof: Int) {
        let n = Double(samples.count)
        var counts: [Int: Int] = [:]
        for x in samples {
            counts[Int(x.rounded()), default: 0] += 1
        }
        var obsBuckets: [Double] = []
        var expBuckets: [Double] = []
        var curObs = 0.0
        var curExp = 0.0
        for k in support {
            curObs += Double(counts[k, default: 0])
            curExp += n * pmf(k)
            if curExp >= 5.0 {
                obsBuckets.append(curObs)
                expBuckets.append(curExp)
                curObs = 0.0
                curExp = 0.0
            }
        }
        if curExp > 0.0 {
            if let last = expBuckets.indices.last {
                obsBuckets[last] += curObs
                expBuckets[last] += curExp
            } else {
                obsBuckets.append(curObs)
                expBuckets.append(curExp)
            }
        }
        var chi2 = 0.0
        for i in obsBuckets.indices {
            let diff = obsBuckets[i] - expBuckets[i]
            chi2 += (diff * diff) / expBuckets[i]
        }
        return (chi2, Swift.max(1, obsBuckets.count - 1))
    }

    /// Approximate normal-based upper critical value for Chi-squared at `p = 1 - alpha` (alpha = 1e-4 -> z = 3.72).
    static func chiSquaredCritical(dof: Int, zScore: Double = 4.2) -> Double {
        let k = Double(dof)
        let term = 1.0 - 2.0 / (9.0 * k) + zScore * (2.0 / (9.0 * k)).squareRoot()
        return k * term * term * term
    }

    static func ulpDistance(_ a: Double, _ b: Double) -> UInt64 {
        if a.isNaN, b.isNaN { return 0 }
        if a == b { return 0 }
        let ia = Int64(bitPattern: a.bitPattern)
        let ib = Int64(bitPattern: b.bitPattern)
        let oa = ia < 0 ? Int64.min &- ia : ia
        let ob = ib < 0 ? Int64.min &- ib : ib
        return oa >= ob ? UInt64(bitPattern: oa &- ob) : UInt64(bitPattern: ob &- oa)
    }

    static func exp(_ x: Double) -> Double { SIMDMath.exp(SIMD2(repeating: x))[0] }
    static func log(_ x: Double) -> Double { SIMDMath.log(SIMD2(repeating: x))[0] }
    static func pow(_ x: Double, _ y: Double) -> Double { SIMDMath.pow(SIMD2(repeating: x), SIMD2(repeating: y))[0] }
    static func logGamma(_ x: Double) -> Double { SIMDMath.lgamma(SIMD2(repeating: x))[0] }

    static func expectCloseOrNaN(
        _ actual: Double,
        _ expected: Double,
        tolerance: Double = 1.0e-12,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        if expected.isNaN {
            #expect(actual.isNaN, "Expected NaN, got \(actual)", sourceLocation: sourceLocation)
        } else if expected.isInfinite {
            #expect(actual == expected, "Expected \(expected), got \(actual)", sourceLocation: sourceLocation)
        } else {
            #expect(
                Swift.abs(actual - expected) <= tolerance,
                "Expected \(expected) +- \(tolerance), got \(actual)",
                sourceLocation: sourceLocation
            )
        }
    }
}
