import CBoostMPFRBridge
import Dispatch
import Foundation
import StatAuditCore
import SwiftSIMDDistributions

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

// MARK: - Standalone Boost.Math + GNU MPFR Statistical Certification Entrypoint

@main
enum StatAuditMain {
    static func main() async throws {
        let args = CommandLine.arguments
        let isQuick = args.contains("--quick")
        let isDeep = args.contains("--deep")
        let isExhaustive = args.contains("--exhaustive")
        var samplesPerOp = isExhaustive ? 500_000 : (isDeep ? 100_000 : (isQuick ? 2000 : 20_000))
        var derivedSamplesPerOp = isExhaustive ? 100_000 : samplesPerOp
        if let idx = args.firstIndex(of: "--samples"), idx + 1 < args.count, let parsed = Int(args[idx + 1]) {
            samplesPerOp = Swift.max(64, parsed)
            derivedSamplesPerOp = samplesPerOp
        }
        var emitGoldenDir: String?
        if let idx = args.firstIndex(of: "--emit-golden"), idx + 1 < args.count {
            emitGoldenDir = args[idx + 1]
        }

        let mpfrVersion = String(cString: stat_mpfr_version())
        let startNs = DispatchTime.now().uptimeNanoseconds
        let modeLabel = isExhaustive ? "exhaustive" : (isDeep ? "deep" : (isQuick ? "quick" : "full"))
        print("=== SwiftSIMDDistributions Boost.Math + GNU MPFR \(mpfrVersion) Certification ===")
        print(
            "Mode: \(modeLabel) | Leaf samples/op: \(samplesPerOp) (\(SpecialFunctionID.allCases.count) ops)"
                + " | Derived samples/op: \(derivedSamplesPerOp) (\(DistributionAuditKey.allKeys.count) ops)"
        )

        let cards = await StatAuditExecutor.auditAll(samplesPerOp: samplesPerOp)
        let distCards = await DistributionAuditExecutor.auditAll(samplesPerOp: derivedSamplesPerOp)
        var allPassed = true
        var totalEvaluations = 0

        print("\n--- SpecialFunctionID Boost.Math + MPFR Scorecard (Double / SIMD2 / SIMD4 / SIMD8) ---")
        for card in cards {
            totalEvaluations += card.totalEvaluations
            let status = card.passed ? "PASS" : "FAIL"
            if !card.passed { allPassed = false }
            let pct = String(format: "%6.2f%%", card.exactRoundedPercent)
            let relStr = String(format: "%.2e", card.observedMaxRelErr)
            print(
                "[\(status)] \(padRight(card.function.rawValue, to: 26))"
                    + " | evals: \(padLeft("\(card.totalEvaluations)", to: 6))"
                    + " | maxULP: \(padLeft("\(card.observedMaxULP)", to: 5)) (<= \(card.contractMaxULP))"
                    + " | maxRel: \(relStr)"
                    + " | 0-ULP: \(pct) | wErr: \(card.crossWidthMismatchCount)"
                    + " | spErr: \(card.specialValueMismatchCount)"
                    + " | worst: \(card.worstInputDescription)"
            )
        }

        print("\n--- Derived Distribution CDF/InvCDF Boost.Math + MPFR Scorecard (Double / SIMD2 / SIMD4 / SIMD8) ---")
        for card in distCards {
            totalEvaluations += card.totalEvaluations
            let status = card.passed ? "PASS" : "FAIL"
            if !card.passed { allPassed = false }
            let pct = String(format: "%6.2f%%", card.exactRoundedPercent)
            let relStr = String(format: "%.2e", card.observedMaxRelErr)
            print(
                "[\(status)] \(padRight(card.key.displayName, to: 26))"
                    + " | evals: \(padLeft("\(card.totalEvaluations)", to: 6))"
                    + " | maxULP: \(padLeft("\(card.observedMaxULP)", to: 5)) (<= \(card.contractMaxULP))"
                    + " | maxRel: \(relStr)"
                    + " | 0-ULP: \(pct) | wErr: \(card.crossWidthMismatchCount)"
                    + " | spErr: \(card.specialValueMismatchCount)"
                    + " | worst: \(card.worstInputDescription)"
            )
        }

        if let outDir = emitGoldenDir {
            let byFn = Dictionary(uniqueKeysWithValues: cards.map { ($0.function, $0) })
            let byDist = Dictionary(uniqueKeysWithValues: distCards.map { ($0.key, $0) })
            try StatGoldenCorpusEmitter.emitGoldenCorpus(
                to: outDir, scorecardsByFunction: byFn, scorecardsByDistribution: byDist)
            print("\nEmitted Boost.Math + MPFR golden vectors to \(outDir)/\(StatGoldenCorpusEmitter.goldenFileName)")
        }

        let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1.0e9
        let summaryState = allPassed ? "ALL CERTIFIED PASS" : "CERTIFICATION FAILED"
        print(
            "\nSummary: \(summaryState) | Total MPFR evaluations: \(totalEvaluations)"
                + " across \(cards.count + distCards.count) operations in \(String(format: "%.2f", elapsedSec)) s"
        )
        if !allPassed {
            #if canImport(Darwin)
                Darwin.exit(1)
            #elseif canImport(Glibc)
                Glibc.exit(1)
            #endif
        }
    }

    private static func padRight(_ text: String, to width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }

    private static func padLeft(_ text: String, to width: Int) -> String {
        text.count >= width ? text : String(repeating: " ", count: width - text.count) + text
    }
}
