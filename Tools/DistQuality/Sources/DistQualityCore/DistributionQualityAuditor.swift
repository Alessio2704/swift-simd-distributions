public import SwiftSIMDDistributions
public import SwiftSIMDDistributionsTestSupport

// MARK: - Nominal Distribution, Direct-vs-Quantile & Lane Independence Audits

public enum DistributionQualityAuditor: Sendable {
    public static func auditNominalDistributions(profile: QualityProfile) -> [QualityCheckResult] {
        let n = profile.oracleN
        let batches = n / 8
        var results: [QualityCheckResult] = []

        for (idx, id) in DistributionID.allCases.enumerated() {
            var rng = DualXoshiro256StarStar(seed: 0xA1B2_C3D4_0000_0001 &+ UInt64(idx))
            switch id.category {
            case .continuous, .discrete:
                let spec = DistributionOracleCatalog.spec(for: id)
                var samples: [Double] = []
                samples.reserveCapacity(n)
                for _ in 0..<batches {
                    let v = spec.sampleSIMD8(&rng)
                    for lane in 0..<8 { samples.append(v[lane]) }
                }
                if id.isDiscrete {
                    results.append(evaluateDiscreteSamples(id: id, samples: samples, spec: spec))
                } else {
                    results.append(evaluateContinuousSamples(label: id.rawValue, samples: samples, spec: spec))
                }

            case .multivariate:
                switch id {
                case .dirichlet:
                    results.append(auditDirichlet(using: &rng, sampleCount: n))

                case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential,
                    .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
                    preconditionFailure("\(id) is not multivariate")
                }
            }
        }
        return results
    }

    public static func evaluateContinuousSamples(
        label: String,
        samples: [Double],
        spec: DistributionOracleSpec,
        maxA2: Double = 6.5
    ) -> QualityCheckResult {
        let n = samples.count
        for x in samples {
            if !x.isFinite {
                return QualityCheckResult(
                    suite: "Nominal", label: label, passed: false, samples: n,
                    metricSummary: "non-finite", failureReason: "Non-finite sample \(x)")
            }
            if let lo = spec.minSupport, x < lo {
                return QualityCheckResult(
                    suite: "Nominal", label: label, passed: false, samples: n,
                    metricSummary: "support", failureReason: "Sample \(x) < minSupport \(lo)")
            }
            if let hi = spec.maxSupport, x > hi {
                return QualityCheckResult(
                    suite: "Nominal", label: label, passed: false, samples: n,
                    metricSummary: "support", failureReason: "Sample \(x) > maxSupport \(hi)")
            }
        }

        let m = StatQualityMetrics.sampleMoments(samples)
        let meanTol = Swift.max(0.03, 5.0 * spec.exactStdDev / Double(n).squareRoot())
        let stdTol = Swift.max(0.03, 0.05 * spec.exactStdDev)
        let skewTol = spec.id == .studentT ? 0.25 : 0.18
        let kurtTol =
            (spec.id == .exponential || spec.id == .logNormal) ? 1.5 : 0.65

        let a2 = StatQualityMetrics.andersonDarlingA2(samples) { spec.cdfScalar($0) }
        let ks = StatQualityMetrics.kolmogorovSmirnovD(samples) { spec.cdfScalar($0) }
        let ksCrit = 1.95 / Double(n).squareRoot()

        var fail: String?
        if Swift.abs(m.mean - spec.exactMean) > meanTol {
            fail = "mean \(m.mean) != \(spec.exactMean)"
        } else if Swift.abs(m.stdDev - spec.exactStdDev) > stdTol {
            fail = "std \(m.stdDev) != \(spec.exactStdDev)"
        } else if Swift.abs(m.skewness - spec.exactSkewness) > skewTol {
            fail = "skew \(m.skewness) != \(spec.exactSkewness)"
        } else if Swift.abs(m.excessKurtosis - spec.exactExcessKurtosis) > kurtTol {
            fail = "kurt \(m.excessKurtosis) != \(spec.exactExcessKurtosis)"
        } else if !a2.isFinite || a2 > maxA2 {
            fail = "A^2=\(a2) > \(maxA2)"
        } else if ks > ksCrit {
            fail = "KS=\(ks) > \(ksCrit)"
        }

        let summary = "A2=\(fmt(a2)), KS=\(fmt(ks)), mean=\(fmt(m.mean))"
        return QualityCheckResult(
            suite: "Nominal", label: label, passed: fail == nil, samples: n,
            metricSummary: summary, failureReason: fail)
    }

    public static func evaluateDiscreteSamples(
        id: DistributionID,
        samples: [Double],
        spec: DistributionOracleSpec
    ) -> QualityCheckResult {
        let n = samples.count
        for x in samples {
            if !x.isFinite || (id != .categorical && x.rounded() != x) {
                return QualityCheckResult(
                    suite: "Nominal", label: id.rawValue, passed: false, samples: n,
                    metricSummary: "discrete", failureReason: "Invalid discrete sample \(x)")
            }
            if let lo = spec.minSupport, x < lo {
                return QualityCheckResult(
                    suite: "Nominal", label: id.rawValue, passed: false, samples: n,
                    metricSummary: "support", failureReason: "Sample \(x) < minSupport \(lo)")
            }
            if let hi = spec.maxSupport, x > hi {
                return QualityCheckResult(
                    suite: "Nominal", label: id.rawValue, passed: false, samples: n,
                    metricSummary: "support", failureReason: "Sample \(x) > maxSupport \(hi)")
            }
        }
        guard let support = spec.discreteSupport, let pmf = spec.pmf else {
            return QualityCheckResult(
                suite: "Nominal", label: id.rawValue, passed: false, samples: n,
                metricSummary: "missing pmf", failureReason: "Missing discreteSupport/pmf")
        }
        let m = StatQualityMetrics.sampleMoments(samples)
        let meanTol = Swift.max(0.03, 5.0 * spec.exactStdDev / Double(n).squareRoot())
        let stdTol = Swift.max(0.03, 0.05 * spec.exactStdDev)
        let (chi2, dof) = StatQualityMetrics.discreteChiSquared(samples: samples, support: support, pmf: pmf)
        let crit = StatQualityMetrics.chiSquaredCritical(dof: dof)
        var fail: String?
        if Swift.abs(m.mean - spec.exactMean) > meanTol {
            fail = "mean \(m.mean) != \(spec.exactMean)"
        } else if Swift.abs(m.stdDev - spec.exactStdDev) > stdTol {
            fail = "std \(m.stdDev) != \(spec.exactStdDev)"
        } else if chi2 > crit {
            fail = "chi2=\(chi2) > \(crit) (dof=\(dof))"
        }
        let summary = "chi2=\(fmt(chi2))/\(fmt(crit)), mean=\(fmt(m.mean))"
        return QualityCheckResult(
            suite: "Nominal", label: id.rawValue, passed: fail == nil, samples: n,
            metricSummary: summary, failureReason: fail)
    }

    private static func auditDirichlet(
        using rng: inout DualXoshiro256StarStar,
        sampleCount: Int
    ) -> QualityCheckResult {
        let alphas = DistributionOracleCatalog.dirichletAlphas
        let alphaVecs = alphas.map { SIMD8<Double>(repeating: $0) }
        let alphaSum = alphas.reduce(0.0, +)
        var c0: [Double] = []
        var c1: [Double] = []
        c0.reserveCapacity(sampleCount)
        c1.reserveCapacity(sampleCount)
        for _ in 0..<(sampleCount / 8) {
            let draw = SIMDDistributions.dirichlet(alphas: alphaVecs, using: &rng)
            for lane in 0..<8 {
                var sum = 0.0
                for d in draw { sum += d[lane] }
                if Swift.abs(sum - 1.0) > 1.0e-13 {
                    return QualityCheckResult(
                        suite: "Nominal", label: "dirichlet", passed: false, samples: sampleCount,
                        metricSummary: "simplex", failureReason: "Simplex sum \(sum) != 1.0")
                }
                c0.append(draw[0][lane])
                c1.append(draw[1][lane])
            }
        }
        let m0 = StatQualityMetrics.sampleMoments(c0)
        let expMean0 = alphas[0] / alphaSum
        let expVar0 = (alphas[0] * (alphaSum - alphas[0])) / (alphaSum * alphaSum * (alphaSum + 1.0))
        let corr = StatQualityMetrics.pearsonCorrelation(c0, c1)
        let ok =
            Swift.abs(m0.mean - expMean0) <= 0.005
            && Swift.abs(m0.stdDev - expVar0.squareRoot()) <= 0.005
            && corr < -0.1
        return QualityCheckResult(
            suite: "Nominal", label: "dirichlet", passed: ok, samples: sampleCount,
            metricSummary: "mean0=\(fmt(m0.mean)), corr01=\(fmt(corr))",
            failureReason: ok ? nil : "Dirichlet moments or correlation out of tolerance")
    }
}

extension DistributionQualityAuditor {
    public static func auditDirectVsQuantile(profile: QualityProfile) -> [QualityCheckResult] {
        let n = profile.directVsQuantN
        let batches = n / 8
        var results: [QualityCheckResult] = []
        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionOracleCatalog.spec(for: id)
            var rngDirect = DualXoshiro256StarStar(seed: 0xDEAD_0001 &+ UInt64(idx))
            var rngQuant = DualXoshiro256StarStar(seed: 0xBEEF_0001 &+ UInt64(idx))
            var dSamples: [Double] = []
            var qSamples: [Double] = []
            dSamples.reserveCapacity(n)
            qSamples.reserveCapacity(n)
            for _ in 0..<batches {
                let d = spec.sampleSIMD8(&rngDirect)
                let q = spec.invCDFSIMD8(rngQuant.nextUniformSIMD8())
                for lane in 0..<8 {
                    dSamples.append(d[lane])
                    qSamples.append(q[lane])
                }
            }
            let ks2 = StatQualityMetrics.twoSampleKS(dSamples, qSamples)
            let ksCrit = 2.1 * (2.0 / Double(n)).squareRoot()
            let mD = StatQualityMetrics.sampleMoments(dSamples)
            let mQ = StatQualityMetrics.sampleMoments(qSamples)
            let meanTol = Swift.max(0.04, 6.0 * spec.exactStdDev / Double(n).squareRoot())
            let ok = ks2 <= ksCrit && Swift.abs(mD.mean - mQ.mean) <= meanTol
            results.append(
                QualityCheckResult(
                    suite: "DirectVsInvCDF", label: id.rawValue, passed: ok, samples: n,
                    metricSummary: "KS2=\(fmt(ks2))/\(fmt(ksCrit))",
                    failureReason: ok ? nil : "Direct vs InvCDF divergence (KS2=\(ks2))"))
        }
        return results
    }

    public static func auditLaneIndependence(profile: QualityProfile) -> [QualityCheckResult] {
        let draws = profile.laneN
        var results: [QualityCheckResult] = []
        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionOracleCatalog.spec(for: id)
            for width in SIMDVectorWidth.allCases {
                var rng = DualXoshiro256StarStar(seed: 0x5555_0000_0001 &+ UInt64(idx * 10 + width.laneCount))
                var laneSeries = [[Double]](repeating: [], count: width.laneCount)
                for l in 0..<width.laneCount { laneSeries[l].reserveCapacity(draws) }
                for _ in 0..<draws {
                    let vals = sampleWidth(spec: spec, width: width, rng: &rng)
                    for l in 0..<width.laneCount { laneSeries[l].append(vals[l]) }
                }
                results.append(
                    evaluateLaneCorrelation(
                        label: "\(id.rawValue)(\(width.swiftTypeName))",
                        laneSeries: laneSeries,
                        maxCorr: 0.045
                    ))
            }
        }
        return results
    }

    public static func evaluateLaneCorrelation(
        label: String,
        laneSeries: [[Double]],
        maxCorr: Double
    ) -> QualityCheckResult {
        var maxObserved = 0.0
        for l1 in laneSeries.indices {
            for l2 in (l1 + 1)..<laneSeries.count {
                let r = Swift.abs(StatQualityMetrics.pearsonCorrelation(laneSeries[l1], laneSeries[l2]))
                if r > maxObserved { maxObserved = r }
            }
        }
        let ok = maxObserved <= maxCorr
        return QualityCheckResult(
            suite: "LaneIndependence", label: label, passed: ok, samples: laneSeries.first?.count ?? 0,
            metricSummary: "max|r|=\(fmt(maxObserved))",
            failureReason: ok ? nil : "Lane correlation \(maxObserved) > \(maxCorr)")
    }

    private static func sampleWidth(
        spec: DistributionOracleSpec,
        width: SIMDVectorWidth,
        rng: inout DualXoshiro256StarStar
    ) -> [Double] {
        switch width {
        case .lanes2:
            let v = spec.sampleSIMD2(&rng)
            return [v[0], v[1]]

        case .lanes4:
            let v = spec.sampleSIMD4(&rng)
            return (0..<4).map { v[$0] }

        case .lanes8:
            let v = spec.sampleSIMD8(&rng)
            return (0..<8).map { v[$0] }
        }
    }

    private static func fmt(_ x: Double) -> String {
        let rounded = (x * 10_000.0).rounded() / 10_000.0
        return "\(rounded)"
    }
}
