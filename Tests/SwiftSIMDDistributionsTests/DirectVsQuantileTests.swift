import SwiftSIMDDistributions
import Testing

@Suite("Layer 4: Direct Fast Sampler vs Inverse-CDF Equivalence")
struct DirectVsQuantileTests {
    @Test("Every DistributionID direct sampler matches its inverse-CDF transform")
    func verifyDirectMatchesQuantile() {
        let n = 40_000
        let batches = n / 8

        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionTestCatalog.spec(for: id)
            var rngDirect = DualXoshiro256StarStar(seed: 0xDEAD_0001 &+ UInt64(idx))
            var rngQuant = DualXoshiro256StarStar(seed: 0xBEEF_0001 &+ UInt64(idx))

            var directSamples: [Double] = []
            var quantSamples: [Double] = []
            directSamples.reserveCapacity(n)
            quantSamples.reserveCapacity(n)

            for _ in 0..<batches {
                let d = spec.sampleSIMD8(&rngDirect)
                let q = spec.invCDFSIMD8(rngQuant.nextUniformSIMD8())
                for lane in 0..<8 {
                    directSamples.append(d[lane])
                    quantSamples.append(q[lane])
                }
            }

            let mD = StatisticalHelpers.sampleMoments(directSamples)
            let mQ = StatisticalHelpers.sampleMoments(quantSamples)
            let meanTol = Swift.max(0.05, 6.0 * spec.exactStdDev / Double(n).squareRoot())
            #expect(Swift.abs(mD.mean - mQ.mean) <= meanTol, "\(id) direct vs invCDF mean mismatch")
            #expect(Swift.abs(mD.stdDev - mQ.stdDev) <= Swift.max(0.05, 0.07 * spec.exactStdDev))

            let ks2 = StatisticalHelpers.twoSampleKS(directSamples, quantSamples)
            let ksCrit = 2.1 * (2.0 / Double(n)).squareRoot()
            #expect(ks2 <= ksCrit, "\(id) two-sample KS \(ks2) > \(ksCrit)")
        }
    }
}
