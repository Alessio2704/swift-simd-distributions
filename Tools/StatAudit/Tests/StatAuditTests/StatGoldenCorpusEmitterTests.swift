import StatAuditCore
import SwiftSIMDDistributions
import Testing

@Suite("StatGoldenCorpusEmitter Exhaustiveness & Formatting Tests")
struct StatGoldenCorpusEmitterTests {
    @Test("Emitted golden file covers all SpecialFunctionIDs and DistributionIDs without default:")
    func verifyEmitterOutput() {
        let rendered = StatGoldenCorpusEmitter.renderGoldenFile(scorecardsByFunction: [:])
        #expect(rendered.hasPrefix("// swiftlint:disable file_length\n"))
        #expect(!rendered.contains("default:"))
        for fn in SpecialFunctionID.allCases {
            #expect(rendered.contains("case .\(fn.rawValue)"))
            #expect(rendered.contains("\(fn.rawValue)GoldenVectors"))
        }
        for id in DistributionID.scalarCorrelatableCases {
            #expect(rendered.contains("case .\(id.rawValue)"))
            #expect(rendered.contains("\(id.rawValue)CDFGoldenVectors"))
            #expect(rendered.contains("\(id.rawValue)InvCDFGoldenVectors"))
        }
        #expect(rendered.contains("case .dirichlet: []"))
        #expect(StatGoldenCorpusEmitter.hex64(0x3FE0_0000_0000_0000) == "0x3FE0_0000_0000_0000")
        let rendered2 = StatGoldenCorpusEmitter.renderGoldenFile(scorecardsByFunction: [:])
        #expect(rendered == rendered2)
    }
}
