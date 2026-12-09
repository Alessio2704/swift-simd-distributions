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

            // Verify direct truncatedSample(min:max:using:) produces valid in-bounds draws
            var sampleBackend = SIMDDistributionBackend<SIMD8<Double>>(
                rng: DualXoshiro256StarStar(seed: 0x2222_0000 &+ UInt64(idx)))
            let dist = DistributionTestCatalog.scalarDistribution(
                id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
            #expect(dist.id == id)
            let directSample = dist.truncatedSample(
                min: SIMD8(repeating: a), max: SIMD8(repeating: b), using: &sampleBackend)
            for lane in 0..<8 {
                #expect(directSample[lane].isFinite && directSample[lane] >= a && directSample[lane] <= b)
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
        let dist = DistributionTestCatalog.scalarDistribution(
            id: id, using: SIMDDistributionBackend<SIMD8<Double>>.self)
        return dist.truncatedInvCDF(
            u: u,
            min: min.map { SIMD8<Double>(repeating: $0) },
            max: max.map { SIMD8<Double>(repeating: $0) },
            using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    private func truncatedCDF(
        id: DistributionID,
        x: SIMD2<Double>,
        min: Double?,
        max: Double?
    ) -> SIMD2<Double> {
        let dist = DistributionTestCatalog.scalarDistribution(
            id: id, using: SIMDDistributionBackend<SIMD2<Double>>.self)
        return dist.truncatedCDF(
            x,
            min: min.map { SIMD2<Double>(repeating: $0) },
            max: max.map { SIMD2<Double>(repeating: $0) },
            using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }
}
