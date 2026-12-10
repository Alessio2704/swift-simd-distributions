public import SwiftSIMDDistributions

// MARK: - Raw 64-Bit Stream Emitter for PractRand / TestU01

public enum PRNGStreamMode: String, CaseIterable, Sendable {
    case xoshiro
    case dualRaw
    case dualSIMD8U32
    case zigguratPITU32
}

public enum PRNGStreamEmitter: Sendable {
    public static func nextBlock(
        mode: PRNGStreamMode,
        rng: inout DualXoshiro256StarStar,
        wordCount: Int
    ) -> [UInt64] {
        var words: [UInt64] = []
        words.reserveCapacity(wordCount)

        switch mode {
        case .xoshiro:
            while words.count < wordCount {
                words.append(rng.rng0.nextUInt64())
            }

        case .dualRaw:
            while words.count < wordCount {
                words.append(rng.rng0.nextUInt64())
                if words.count < wordCount { words.append(rng.rng1.nextUInt64()) }
            }

        case .dualSIMD8U32:
            while words.count < wordCount {
                let u = rng.nextUniformSIMD8()
                appendPacked8Uniforms(u, into: &words, limit: wordCount)
            }

        case .zigguratPITU32:
            while words.count < wordCount {
                let z = SIMDDistributions.standardNormal8(using: &rng)
                let u = SIMDDistributions.normalCDF(z)
                appendPacked8Uniforms(u, into: &words, limit: wordCount)
            }
        }
        return words
    }

    private static func appendPacked8Uniforms(
        _ u: SIMD8<Double>,
        into words: inout [UInt64],
        limit: Int
    ) {
        let scale = 4_294_967_296.0
        for pair in stride(from: 0, to: 8, by: 2) {
            if words.count >= limit { break }
            let lo = UInt64(UInt32(Swift.min(Swift.max(u[pair] * scale, 0.0), scale - 1.0)))
            let hi = UInt64(UInt32(Swift.min(Swift.max(u[pair + 1] * scale, 0.0), scale - 1.0)))
            words.append(lo | (hi << 32))
        }
    }
}
