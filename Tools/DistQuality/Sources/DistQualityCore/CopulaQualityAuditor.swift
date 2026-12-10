import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Copula Matrix, Tail Dependence & Rosenblatt PIT Audits

public enum CopulaQualityAuditor: Sendable {
    public static func auditPairwiseCopulaMatrix(profile: QualityProfile) -> [QualityCheckResult] {
        let dists = DistributionID.scalarCorrelatableCases
        let rhos: [Double] = [-1.0, -0.8, -0.3, 0.0, 0.3, 0.8, 1.0]
        let n = profile.copulaPairN
        let batches = n / 8
        var worstErr = 0.0
        var totalPairs = 0

        for copulaKind in CopulaKind.allCases {
            let copulaSpec = DistributionOracleCatalog.copulaSpec(for: copulaKind, studentTDF: 5.0)
            for i in dists.indices {
                for j in i..<dists.count {
                    let idA = dists[i]
                    let idB = dists[j]
                    for rho in rhos {
                        totalPairs += 1
                        var rng = DualXoshiro256StarStar(seed: 0xCAFE_0001 &+ UInt64(i * 31 + j))
                        var u0s: [Double] = []
                        var u1s: [Double] = []
                        u0s.reserveCapacity(n)
                        u1s.reserveCapacity(n)
                        for _ in 0..<batches {
                            let (u0, u1) = DistributionOracleCatalog.bivariateUniforms8(
                                rho: rho, kind: .spearman, copula: copulaSpec, rng: &rng)
                            _ = DistributionOracleCatalog.invCDF8(id: idA, u: u0)
                            _ = DistributionOracleCatalog.invCDF8(id: idB, u: u1)
                            for lane in 0..<8 {
                                u0s.append(u0[lane])
                                u1s.append(u1[lane])
                            }
                        }
                        let cRho = StatQualityMetrics.spearmanCorrelation(u0s, u1s)
                        let diff = Swift.abs(cRho - rho)
                        if diff > worstErr { worstErr = diff }
                        let limit = (rho == 1.0 || rho == -1.0) ? 0.005 : 0.08
                        if diff > limit {
                            return [
                                QualityCheckResult(
                                    suite: "CopulaPairwise", label: "\(copulaKind)(\(idA),\(idB))",
                                    passed: false, samples: n,
                                    metricSummary: "rho=\(rho) got \(cRho)",
                                    failureReason: "Copula rank correlation error \(diff) > \(limit)")
                            ]
                        }
                    }
                }
            }
        }
        return [
            QualityCheckResult(
                suite: "CopulaPairwise", label: "all_136_pairs_x_7_rhos_x_2_copulas",
                passed: true, samples: totalPairs * n,
                metricSummary: "pairs=\(totalPairs), max|err|=\((worstErr * 10_000.0).rounded() / 10_000.0)")
        ]
    }

    public static func auditMultivariateRosenblattPIT(profile: QualityProfile) -> [QualityCheckResult] {
        let raw3: [[Double]] = [
            [1.0, 0.65, -0.35],
            [0.65, 1.0, 0.2],
            [-0.35, 0.2, 1.0]
        ]
        let raw4: [[Double]] = [
            [1.0, 0.7, -0.4, 0.2],
            [0.7, 1.0, -0.2, 0.5],
            [-0.4, -0.2, 1.0, -0.3],
            [0.2, 0.5, -0.3, 1.0]
        ]
        let n = profile.copulaMultiN
        let batches = n / 8
        var results: [QualityCheckResult] = []

        for (dimIdx, raw) in [raw3, raw4].enumerated() {
            let d = raw.count
            let chol = CopulaLinearAlgebra.cholesky(rawRows: raw, kind: .spearman)
            for copulaKind in CopulaKind.allCases {
                let df = 6.0
                let copula = DistributionOracleCatalog.copulaSpec(for: copulaKind, studentTDF: df)
                var rng = DualXoshiro256StarStar(seed: 0x4444_8888 &+ UInt64(dimIdx * 10))
                var uCols = [[Double]](repeating: [], count: d)
                for c in 0..<d { uCols[c].reserveCapacity(n) }
                for _ in 0..<batches {
                    let u = SIMDDistributions.correlatedUniforms8(choleskyRows: chol, copula: copula, using: &rng)
                    for c in 0..<d {
                        for lane in 0..<8 { uCols[c].append(u[c][lane]) }
                    }
                }
                let pitCols: [[Double]] =
                    switch copula {
                    case .gaussian:
                        StatQualityMetrics.rosenblattPITGaussian(uniformColumns: uCols, choleskyRows: chol)

                    case let .studentT(tDF):
                        StatQualityMetrics.rosenblattPITStudentT(uniformColumns: uCols, choleskyRows: chol, df: tDF)
                    }
                results.append(
                    evaluateRosenblattColumns(
                        label: "\(d)D_\(copulaKind.rawValue)",
                        pitColumns: pitCols,
                        maxA2: 6.5,
                        maxPairCorr: 0.025
                    ))
            }
        }
        return results
    }

    public static func evaluateRosenblattColumns(
        label: String,
        pitColumns: [[Double]],
        maxA2: Double = 6.5,
        maxPairCorr: Double = 0.025
    ) -> QualityCheckResult {
        var maxObservedA2 = 0.0
        var maxObservedCorr = 0.0
        for col in pitColumns {
            let a2 = StatQualityMetrics.andersonDarlingA2(col) { Swift.min(Swift.max($0, 0.0), 1.0) }
            if a2 > maxObservedA2 { maxObservedA2 = a2 }
        }
        for i in pitColumns.indices {
            for j in (i + 1)..<pitColumns.count {
                let r = Swift.abs(StatQualityMetrics.pearsonCorrelation(pitColumns[i], pitColumns[j]))
                if r > maxObservedCorr { maxObservedCorr = r }
            }
        }
        var fail: String?
        if !maxObservedA2.isFinite || maxObservedA2 > maxA2 {
            fail = "Rosenblatt PIT A^2=\(maxObservedA2) > \(maxA2)"
        } else if maxObservedCorr > maxPairCorr {
            fail = "Rosenblatt PIT residual |r|=\(maxObservedCorr) > \(maxPairCorr)"
        }
        let n = pitColumns.first?.count ?? 0
        return QualityCheckResult(
            suite: "RosenblattPIT", label: label, passed: fail == nil, samples: n,
            metricSummary: "maxA2=\(round4(maxObservedA2)), max|r|=\(round4(maxObservedCorr))",
            failureReason: fail)
    }

    public static func auditStudentTTailDependence(profile: QualityProfile) -> QualityCheckResult {
        let n = profile.tailDepN
        let rho = 0.5
        let q = 0.01
        var gaussLower = 0
        var gaussUpper = 0
        var tLower = 0
        var tUpper = 0
        var rg = DualXoshiro256StarStar(seed: 0x1010_2020)
        var rt = DualXoshiro256StarStar(seed: 0x1010_2020)
        for _ in 0..<(n / 8) {
            let (gu0, gu1) = DistributionOracleCatalog.bivariateUniforms8(
                rho: rho, kind: .gaussian, copula: .gaussian, rng: &rg)
            let (tu0, tu1) = DistributionOracleCatalog.bivariateUniforms8(
                rho: rho, kind: .gaussian, copula: .studentT(df: 3.0), rng: &rt)
            for lane in 0..<8 {
                if gu0[lane] < q, gu1[lane] < q { gaussLower += 1 }
                if gu0[lane] > 1.0 - q, gu1[lane] > 1.0 - q { gaussUpper += 1 }
                if tu0[lane] < q, tu1[lane] < q { tLower += 1 }
                if tu0[lane] > 1.0 - q, tu1[lane] > 1.0 - q { tUpper += 1 }
            }
        }
        let gL = Double(gaussLower) / (Double(n) * q)
        let gU = Double(gaussUpper) / (Double(n) * q)
        let tL = Double(tLower) / (Double(n) * q)
        let tU = Double(tUpper) / (Double(n) * q)
        let ok = tL > 0.20 && tL < 0.36 && tU > 0.20 && tU < 0.36 && tL > gL + 0.10 && tU > gU + 0.10
        return QualityCheckResult(
            suite: "CopulaTail", label: "studentT_df3_vs_gaussian", passed: ok, samples: n,
            metricSummary: "tLam=(\(round4(tL)), \(round4(tU))) vs gLam=(\(round4(gL)), \(round4(gU)))",
            failureReason: ok ? nil : "Student-t tail dependence out of range")
    }

    private static func round4(_ x: Double) -> Double {
        (x * 10_000.0).rounded() / 10_000.0
    }
}
