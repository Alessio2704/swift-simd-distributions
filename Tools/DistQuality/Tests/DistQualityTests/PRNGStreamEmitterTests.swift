import DistQualityCore
import SwiftSIMDDistributions
import Testing

@Suite("PRNGStreamEmitter Determinism & Format Tests")
struct PRNGStreamEmitterTests {
    @Test("All PRNGStreamMode cases are deterministic and emit exact word counts")
    func verifyStreamModes() {
        for mode in PRNGStreamMode.allCases {
            var r1 = DualXoshiro256StarStar(seed: 0xCAFE_BABE)
            var r2 = DualXoshiro256StarStar(seed: 0xCAFE_BABE)
            let b1 = PRNGStreamEmitter.nextBlock(mode: mode, rng: &r1, wordCount: 64)
            let b2 = PRNGStreamEmitter.nextBlock(mode: mode, rng: &r2, wordCount: 64)
            #expect(b1.count == 64 && b1 == b2)
            #expect(Set(b1).count > 32)
        }
    }
}
