import StatAuditCore
import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("StatDomainSamplers Determinism & Regime Coverage")
struct StatDomainSamplersTests {
    @Test("All SpecialFunctionID samplers are deterministic and honor requested sample counts")
    func verifySamplersDeterminism() {
        for fn in SpecialFunctionID.allCases {
            switch fn.arity {
            case .unary:
                let p = StatAuditProfiles.unaryProfile(for: fn)
                let s1 = p.sampleGenerator(64)
                let s2 = p.sampleGenerator(64)
                #expect(s1.count == 64)
                #expect(s1.map(\.bitPattern) == s2.map(\.bitPattern))
                #expect(s1.contains { $0.isNaN })
                #expect(!p.goldenAnchors.isEmpty)

            case .binary:
                let p = StatAuditProfiles.binaryProfile(for: fn)
                let s1 = p.sampleGenerator(64)
                let s2 = p.sampleGenerator(64)
                #expect(s1.count == 64)
                #expect(s1.map(\.first.bitPattern) == s2.map(\.first.bitPattern))
                #expect(s1.map(\.second.bitPattern) == s2.map(\.second.bitPattern))
                #expect(!p.goldenAnchors.isEmpty)

            case .ternary:
                let p = StatAuditProfiles.ternaryProfile(for: fn)
                let s1 = p.sampleGenerator(64)
                let s2 = p.sampleGenerator(64)
                #expect(s1.count == 64)
                #expect(s1.map(\.first.bitPattern) == s2.map(\.first.bitPattern))
                #expect(s1.map(\.second.bitPattern) == s2.map(\.second.bitPattern))
                #expect(s1.map(\.third.bitPattern) == s2.map(\.third.bitPattern))
                #expect(!p.goldenAnchors.isEmpty)
            }
        }
    }

    @Test("All 32 derived DistributionAuditKeys are covered, deterministic, and honor sample counts")
    func verifyDerivedDistributionSamplers() {
        let keys = DistributionAuditKey.allKeys
        #expect(keys.count == DistributionID.scalarCorrelatableCases.count * 2)
        for key in keys {
            let p = DistributionAuditProfiles.profile(for: key)
            let s1 = p.sampleGenerator(64)
            let s2 = p.sampleGenerator(64)
            #expect(s1.count == 64)
            #expect(s1.map { $0.args.map(\.bitPattern) } == s2.map { $0.args.map(\.bitPattern) })
        }
    }
}
