import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("StatQualityMetrics Unit Tests")
struct StatQualityMetricsTests {
    @Test("Anderson-Darling A2 is small for true U(0,1) and rejects shifted uniforms")
    func verifyAndersonDarlingA2() {
        var rng = DualXoshiro256StarStar(seed: 0x1111_2222)
        var u: [Double] = []
        u.reserveCapacity(8000)
        for _ in 0..<1000 {
            let v = rng.nextUniformSIMD8()
            for lane in 0..<8 { u.append(v[lane]) }
        }
        let goodA2 = StatQualityMetrics.andersonDarlingA2(u) { $0 }
        #expect(goodA2 < 2.5)

        let shifted = u.map { Swift.min($0 + 0.1, 1.0) }
        let badA2 = StatQualityMetrics.andersonDarlingA2(shifted) { $0 }
        #expect(badA2 > 50.0)
    }

    @Test("Rosenblatt PIT maps correlated Gaussian & Student-t uniforms to independent uniforms")
    func verifyRosenblattPIT() {
        let raw = [[1.0, 0.7, -0.3], [0.7, 1.0, 0.2], [-0.3, 0.2, 1.0]]
        let chol = CopulaLinearAlgebra.cholesky(rawRows: raw, kind: .spearman)
        let n = 8000

        for copula in [CopulaSpec.gaussian, CopulaSpec.studentT(df: 5.0)] {
            var rng = DualXoshiro256StarStar(seed: 0x3333_4444)
            var cols = [[Double]](repeating: [], count: 3)
            for _ in 0..<(n / 8) {
                let u = SIMDDistributions.correlatedUniforms8(choleskyRows: chol, copula: copula, using: &rng)
                for c in 0..<3 {
                    for lane in 0..<8 { cols[c].append(u[c][lane]) }
                }
            }
            let pit: [[Double]] =
                switch copula {
                case .gaussian:
                    StatQualityMetrics.rosenblattPITGaussian(uniformColumns: cols, choleskyRows: chol)

                case let .studentT(df):
                    StatQualityMetrics.rosenblattPITStudentT(uniformColumns: cols, choleskyRows: chol, df: df)
                }
            for c in 0..<3 {
                let a2 = StatQualityMetrics.andersonDarlingA2(pit[c]) { $0 }
                #expect(a2 < 4.0)
            }
            for i in 0..<3 {
                for j in (i + 1)..<3 {
                    #expect(Swift.abs(StatQualityMetrics.pearsonCorrelation(pit[i], pit[j])) < 0.04)
                }
            }
        }
    }
}
