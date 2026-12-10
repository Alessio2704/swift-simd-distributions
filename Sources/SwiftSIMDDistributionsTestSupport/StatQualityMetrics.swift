import SwiftSIMDDistributions
import SwiftSIMDMath

// MARK: - Statistical Quality Metrics & Rosenblatt PIT Transforms

public enum StatQualityMetrics: Sendable {
    public struct FourMoments: Sendable {
        public let mean: Double
        public let stdDev: Double
        public let skewness: Double
        public let excessKurtosis: Double
    }

    public static func sampleMoments(_ values: [Double]) -> FourMoments {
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
    public static func kolmogorovSmirnovD(_ samples: [Double], cdf: (Double) -> Double) -> Double {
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
    public static func twoSampleKS(_ a: [Double], _ b: [Double]) -> Double {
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

    /// Anderson-Darling `A^2` statistic with tail clamping `u in [1e-15, 1 - 1e-15]`.
    public static func andersonDarlingA2(_ samples: [Double], cdf: (Double) -> Double) -> Double {
        let n = samples.count
        guard n > 0 else { return .nan }
        let sorted = samples.sorted()
        var us = [Double](repeating: 0.0, count: n)
        for i in 0..<n {
            let raw = cdf(sorted[i])
            if !raw.isFinite { return .infinity }
            us[i] = Swift.min(Swift.max(raw, 1.0e-15), 1.0 - 1.0e-15)
        }
        var sum = 0.0
        for i in 0..<n {
            let w = Double(2 * i + 1)
            sum += w * (log(us[i]) + log(1.0 - us[n - 1 - i]))
        }
        return -Double(n) - sum / Double(n)
    }

    public static func pearsonCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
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

    public static func spearmanCorrelation(_ xs: [Double], _ ys: [Double]) -> Double {
        pearsonCorrelation(averageRanks(xs), averageRanks(ys))
    }

    public static func averageRanks(_ values: [Double]) -> [Double] {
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
    public static func discreteChiSquared(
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

    public static func chiSquaredCritical(dof: Int, zScore: Double = 4.2) -> Double {
        let k = Double(dof)
        let term = 1.0 - 2.0 / (9.0 * k) + zScore * (2.0 / (9.0 * k)).squareRoot()
        return k * term * term * term
    }
}

extension StatQualityMetrics {
    /// Rosenblatt PIT for Gaussian copula uniforms `U` given lower-triangular `choleskyRows`: returns independent `U(0, 1)` columns.
    public static func rosenblattPITGaussian(
        uniformColumns: [[Double]],
        choleskyRows: [[Double]]
    ) -> [[Double]] {
        let d = choleskyRows.count
        let n = uniformColumns[0].count
        var out = [[Double]](repeating: [Double](repeating: 0.0, count: n), count: d)
        var z = [Double](repeating: 0.0, count: d)
        for row in 0..<n {
            for j in 0..<d {
                var rhs = SIMDDistributions.standardNormalInvCDF(uniformColumns[j][row])
                for k in 0..<j { rhs -= choleskyRows[j][k] * z[k] }
                let zj = rhs / choleskyRows[j][j]
                z[j] = zj
                out[j][row] = SIMDDistributions.normalCDF(zj)
            }
        }
        return out
    }

    /// Rosenblatt PIT for Student-t(`df`) copula uniforms `U` given lower-triangular `choleskyRows`.
    public static func rosenblattPITStudentT(
        uniformColumns: [[Double]],
        choleskyRows: [[Double]],
        df: Double
    ) -> [[Double]] {
        let d = choleskyRows.count
        let n = uniformColumns[0].count
        var out = [[Double]](repeating: [Double](repeating: 0.0, count: n), count: d)
        var y = [Double](repeating: 0.0, count: d)
        for row in 0..<n {
            var sumSq = 0.0
            for j in 0..<d {
                var rhs = SIMDDistributions.studentTInvCDF(u: uniformColumns[j][row], df: df)
                for k in 0..<j { rhs -= choleskyRows[j][k] * y[k] }
                let yj = rhs / choleskyRows[j][j]
                y[j] = yj
                let nuJ = df + Double(j)
                let scaled = yj * (nuJ / (df + sumSq)).squareRoot()
                out[j][row] = SIMDDistributions.studentTCDF(scaled, df: nuJ)
                sumSq += yj * yj
            }
        }
        return out
    }

    public static func exp(_ x: Double) -> Double { SIMDMath.exp(x) }
    public static func log(_ x: Double) -> Double { SIMDMath.log(x) }
    public static func pow(_ x: Double, _ y: Double) -> Double { SIMDMath.pow(x, y) }
    public static func logGamma(_ x: Double) -> Double { SIMDMath.lgamma(x) }
}
