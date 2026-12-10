import StatAuditCore
import SwiftSIMDDistributions
import Testing

@Suite("StatGoldenCorpusEmitter Exhaustiveness & Formatting Tests")
struct StatGoldenCorpusEmitterTests {
    @Test("Emitted golden file covers all SpecialFunctionIDs without default: and uses hex separators")
    func verifyEmitterOutput() {
        let rendered = StatGoldenCorpusEmitter.renderGoldenFile(scorecardsByFunction: [:])
        #expect(!rendered.contains("default:"))
        for fn in SpecialFunctionID.allCases {
            #expect(rendered.contains("case .\(fn.rawValue)"))
            #expect(rendered.contains("\(fn.rawValue)GoldenVectors"))
        }
        #expect(StatGoldenCorpusEmitter.hex64(0x3FE0_0000_0000_0000) == "0x3FE0_0000_0000_0000")
        let rendered2 = StatGoldenCorpusEmitter.renderGoldenFile(scorecardsByFunction: [:])
        #expect(rendered == rendered2)
    }
}
