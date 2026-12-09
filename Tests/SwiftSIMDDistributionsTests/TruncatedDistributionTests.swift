import SwiftSIMDDistributions
import Testing

@Suite("Layer 5: Automatic Truncated Distribution Matrix")
struct TruncatedDistributionTests {
    @Test("Every truncatable DistributionID passes two-sided, one-sided, extreme tail, and invalid-bound checks")
    func verifyAllTruncatedDistributions() {
        let n = 16_000
        let batches = n / 8

        for (idx, id) in DistributionID.truncatableCases.enumerated() {
            let spec = DistributionTestCatalog.spec(for: id)
            let (a, b) = spec.truncationTwoSided
            let (ta, tb) = spec.truncationTail
            let cases: [(name: String, min: Double?, max: Double?)] = [
                ("two-sided", a, b),
                ("lower-only", a, nil),
                ("upper-only", nil, b),
                ("tail-slice", ta, tb)
            ]

            for (cIdx, tCase) in cases.enumerated() {
                var rng = DualXoshiro256StarStar(seed: 0x1111_0000 &+ UInt64(idx * 16 + cIdx))
                var samples: [Double] = []
                samples.reserveCapacity(n)

                for _ in 0..<batches {
                    let u = rng.nextUniformSIMD8()
                    let x = truncatedInvCDF(id: id, u: u, min: tCase.min, max: tCase.max)
                    for lane in 0..<8 {
                        let val = x[lane]
                        #expect(val.isFinite, "\(id) \(tCase.name) produced non-finite \(val)")
                        if let lo = tCase.min {
                            #expect(val >= lo, "\(id) \(tCase.name): \(val) < \(lo)")
                        }
                        if let hi = tCase.max {
                            #expect(val <= hi, "\(id) \(tCase.name): \(val) > \(hi)")
                        }
                        samples.append(val)
                    }
                }

                if id.isDiscrete {
                    let uniquePts = Set(samples).sorted()
                    for pt in uniquePts {
                        let empCDF = Double(samples.filter { $0 <= pt }.count) / Double(n)
                        let theoCDF = truncatedCDF(id: id, x: SIMD2(repeating: pt), min: tCase.min, max: tCase.max)[0]
                        #expect(
                            Swift.abs(empCDF - theoCDF) <= 0.03,
                            "\(id) \(tCase.name) discrete truncated CDF at \(pt): emp \(empCDF) != theo \(theoCDF)")
                    }
                } else {
                    let ks = StatisticalHelpers.kolmogorovSmirnovD(samples) { xVal in
                        truncatedCDF(id: id, x: SIMD2(repeating: xVal), min: tCase.min, max: tCase.max)[0]
                    }
                    let crit = 2.1 / Double(n).squareRoot()
                    #expect(ks <= crit, "\(id) \(tCase.name) truncated KS \(ks) > \(crit)")
                }
            }

            // Invalid reversed bounds must produce NaN
            let inv = truncatedInvCDF(id: id, u: SIMD8(repeating: 0.5), min: 100.0, max: 50.0)
            for lane in 0..<8 {
                #expect(inv[lane].isNaN, "\(id) reversed truncation bounds should return NaN, got \(inv[lane])")
            }
        }
    }

    private func truncatedInvCDF(
        id: DistributionID,
        u: SIMD8<Double>,
        min: Double?,
        max: Double?
    ) -> SIMD8<Double> {
        let minVec = min.map { SIMD8<Double>(repeating: $0) }
        let maxVec = max.map { SIMD8<Double>(repeating: $0) }
        if id == .categorical {
            return TruncatedRecipes.categoricalTruncatedInvCDF(
                u: u,
                weights: [SIMD8(repeating: 1.0), SIMD8(repeating: 3.0), SIMD8(repeating: 6.0)],
                values: [SIMD8(repeating: 10.0), SIMD8(repeating: 20.0), SIMD8(repeating: 50.0)],
                min: minVec,
                max: maxVec,
                using: SIMD8DistributionBackend.self)
        }
        if id.isDiscrete {
            return TruncatedRecipes.discreteTruncatedInvCDF(
                u: u,
                min: minVec,
                max: maxVec,
                baseCDF: { DistributionTestCatalog.cdfGeneric(id: id, x: $0, using: SIMD8DistributionBackend.self) },
                baseInvCDF: { prob in
                    DistributionTestCatalog.invCDFGeneric(id: id, u: prob, using: SIMD8DistributionBackend.self)
                },
                using: SIMD8DistributionBackend.self)
        }
        return TruncatedRecipes.continuousTruncatedInvCDF(
            u: u,
            min: minVec,
            max: maxVec,
            baseCDF: { DistributionTestCatalog.cdfGeneric(id: id, x: $0, using: SIMD8DistributionBackend.self) },
            baseInvCDF: { DistributionTestCatalog.invCDFGeneric(id: id, u: $0, using: SIMD8DistributionBackend.self) },
            using: SIMD8DistributionBackend.self)
    }

    private func truncatedCDF(
        id: DistributionID,
        x: SIMD2<Double>,
        min: Double?,
        max: Double?
    ) -> SIMD2<Double> {
        let minVec = min.map { SIMD2<Double>(repeating: $0) }
        let maxVec = max.map { SIMD2<Double>(repeating: $0) }
        if id == .categorical {
            return TruncatedRecipes.categoricalTruncatedCDF(
                x,
                weights: [SIMD2(repeating: 1.0), SIMD2(repeating: 3.0), SIMD2(repeating: 6.0)],
                values: [SIMD2(repeating: 10.0), SIMD2(repeating: 20.0), SIMD2(repeating: 50.0)],
                min: minVec,
                max: maxVec,
                using: SIMD2DistributionBackend.self)
        }
        if id.isDiscrete {
            return TruncatedRecipes.discreteTruncatedCDF(
                x,
                min: minVec,
                max: maxVec,
                baseCDF: { DistributionTestCatalog.cdfGeneric(id: id, x: $0, using: SIMD2DistributionBackend.self) },
                using: SIMD2DistributionBackend.self)
        }
        return TruncatedRecipes.continuousTruncatedCDF(
            x,
            min: minVec,
            max: maxVec,
            baseCDF: { DistributionTestCatalog.cdfGeneric(id: id, x: $0, using: SIMD2DistributionBackend.self) },
            using: SIMD2DistributionBackend.self)
    }
}
