import SwiftSIMDDistributions
import Testing

@Suite("Layer 3: CDF / InvCDF Round-Trip, Monotonicity & Tail Accuracy")
struct CDFQuantileRoundTripTests {
    @Test("Every DistributionID satisfies monotonicity and exact CDF <-> InvCDF round-trip including deep tails")
    func verifyRoundTripAllDistributions() {
        let uGrid: [Double] = [
            1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99,
            1.0 - 1.0e-3, 1.0 - 1.0e-6, 1.0 - 1.0e-9, 1.0 - 1.0e-12
        ]

        for id in DistributionID.scalarCorrelatableCases {
            let spec = DistributionTestCatalog.spec(for: id)
            var prevQ = -Double.infinity

            for u in uGrid {
                let q = spec.invCDFScalar(u)
                #expect(q.isFinite, "\(id) invCDF(\(u)) returned non-finite \(q)")
                #expect(q >= prevQ, "\(id) invCDF not monotonic at u=\(u): \(q) < \(prevQ)")
                prevQ = q

                let f = spec.cdfScalar(q)
                if id.isDiscrete {
                    #expect(f >= u - 1.0e-12, "\(id) discrete F(invCDF(\(u))) = \(f) < \(u)")
                    if let minSup = spec.minSupport, q > minSup {
                        let fPrev = spec.cdfScalar(q - 1.0)
                        #expect(fPrev < u + 1.0e-12, "\(id) discrete F(\(q - 1)) = \(fPrev) >= \(u)")
                    }
                } else {
                    #expect(Swift.abs(f - u) <= 1.0e-11, "\(id) continuous round-trip error at u=\(u): F(q)=\(f)")
                }
            }
        }
    }

    @Test("Student-t CDF symmetry and convergence to normalCDF at large df")
    func verifyStudentTProperties() {
        let ts = SIMD8<Double>(0.0, 0.5, 1.5, 3.0, 6.0, -0.5, -1.5, -3.0)
        let f = SIMDDistributions.studentTCDF(ts, df: SIMD8(repeating: 5.0))
        #expect(f[0] == 0.5)
        #expect(Swift.abs((f[1] + f[5]) - 1.0) <= 1.0e-14)
        #expect(Swift.abs((f[2] + f[6]) - 1.0) <= 1.0e-14)
        #expect(Swift.abs((f[3] + f[7]) - 1.0) <= 1.0e-14)

        let largeDF = SIMDDistributions.studentTCDF(ts, df: SIMD8(repeating: 1.0e6))
        let norm = SIMDDistributions.normalCDF(ts)
        for lane in 0..<8 {
            #expect(Swift.abs(largeDF[lane] - norm[lane]) <= 1.0e-6)
        }
    }
}
