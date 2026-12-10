import DistQualityCore
import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("DistQualityCore Fault Injection Tests")
struct DistQualityFaultInjectionTests {
    @Test("Fault injection catches biased continuous samples and clipped Ziggurat tails")
    func verifyNominalAndTailFaultInjection() {
        let spec = DistributionOracleCatalog.spec(for: .normal)
        var rng = DualXoshiro256StarStar(seed: 0x5555_6666)
        var biased: [Double] = []
        var clippedZ: [Double] = []
        for _ in 0..<25_000 {
            let v = spec.sampleSIMD8(&rng)
            let z = SIMDDistributions.standardNormal8(using: &rng)
            for lane in 0..<8 {
                biased.append(v[lane] + 0.25)
                let val = z[lane]
                clippedZ.append(Swift.abs(val) > 3.0 ? (val > 0 ? 2.9 : -2.9) : val)
            }
        }
        let biasedRes = DistributionQualityAuditor.evaluateContinuousSamples(
            label: "biased_normal", samples: biased, spec: spec)
        #expect(!biasedRes.passed)

        let tailRes = CornerQualityAuditor.evaluateNormalTailSamples(samples: clippedZ)
        #expect(!tailRes.passed)
    }

    @Test("Fault injection catches correlated lanes, broken Rosenblatt PIT, and out-of-bounds truncation")
    func verifyLaneCopulaAndTruncationFaultInjection() {
        var rng = DualXoshiro256StarStar(seed: 0x7777_8888)
        var c0: [Double] = []
        var c1: [Double] = []
        for _ in 0..<1000 {
            let u = rng.nextUniformSIMD2()
            c0.append(u[0])
            c1.append(u[0])
        }
        let laneFail = DistributionQualityAuditor.evaluateLaneCorrelation(
            label: "correlated_lanes", laneSeries: [c0, c1], maxCorr: 0.05)
        #expect(!laneFail.passed)

        let pitFail = CopulaQualityAuditor.evaluateRosenblattColumns(
            label: "broken_pit", pitColumns: [c0, c1], maxA2: 6.5, maxPairCorr: 0.03)
        #expect(!pitFail.passed)

        let truncFail = TruncatedQualityAuditor.evaluateTruncatedSamples(
            label: "oob_trunc", samples: [0.5, 1.5, 2.5], min: 0.0, max: 2.0
        ) { $0 * 0.5 }
        #expect(!truncFail.passed)
    }
}
