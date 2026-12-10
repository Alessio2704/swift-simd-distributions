import Dispatch
import DistQualityCore
import Foundation
import SwiftSIMDDistributions

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

@main
enum DistQualityMain {
    static func main() {
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--stream"), idx + 1 < args.count {
            let modeStr = args[idx + 1]
            guard let mode = PRNGStreamMode(rawValue: modeStr) else {
                let valid = PRNGStreamMode.allCases.map(\.rawValue).joined(separator: ", ")
                fputs("error: Unknown stream mode '\(modeStr)'. Expected: \(valid)\n", stderr)
                exitProcess(1)
            }
            var totalBytes = 0
            if let bIdx = args.firstIndex(of: "--bytes"), bIdx + 1 < args.count, let parsed = Int(args[bIdx + 1]) {
                totalBytes = Swift.max(0, parsed)
            }
            runStream(mode: mode, totalBytes: totalBytes)
            return
        }

        let profile: QualityProfile =
            if args.contains("--exhaustive") {
                .exhaustive
            } else if args.contains("--quick") {
                .quick
            } else {
                .full
            }

        let startNs = DispatchTime.now().uptimeNanoseconds
        print("=== SwiftSIMDDistributions Deep Statistical & Stream Quality Certification ===")
        print(
            "Profile: \(profile.rawValue) | Nominal N: \(profile.oracleN) | Ziggurat tail N: \(profile.zigguratTailN)")

        var allResults: [QualityCheckResult] = []
        allResults.append(contentsOf: DistributionQualityAuditor.auditNominalDistributions(profile: profile))
        allResults.append(contentsOf: DistributionQualityAuditor.auditDirectVsQuantile(profile: profile))
        allResults.append(contentsOf: DistributionQualityAuditor.auditLaneIndependence(profile: profile))
        allResults.append(contentsOf: CornerQualityAuditor.auditCornerRegimes(profile: profile))
        allResults.append(CornerQualityAuditor.auditZigguratDeepTails(profile: profile))
        allResults.append(contentsOf: CopulaQualityAuditor.auditPairwiseCopulaMatrix(profile: profile))
        allResults.append(contentsOf: CopulaQualityAuditor.auditMultivariateRosenblattPIT(profile: profile))
        allResults.append(CopulaQualityAuditor.auditStudentTTailDependence(profile: profile))
        allResults.append(contentsOf: TruncatedQualityAuditor.auditAllTruncatedDistributions(profile: profile))

        var passCount = 0
        var failCount = 0
        for r in allResults {
            if r.passed {
                passCount += 1
            } else {
                failCount += 1
                print("[FAIL] \(r.suite) | \(r.label) | \(r.failureReason ?? r.metricSummary)")
            }
        }

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1.0e9
        let totalSamples = allResults.reduce(0) { $0 + $1.samples }
        let state = failCount == 0 ? "ALL QUALITY CHECKS PASS" : "QUALITY CERTIFICATION FAILED"
        print(
            "\nSummary: \(state) | Checks: \(passCount)/\(allResults.count) passed"
                + " | Total draws: \(totalSamples) in \(String(format: "%.2f", elapsed)) s"
        )
        if failCount > 0 { exitProcess(1) }
    }

    private static func runStream(mode: PRNGStreamMode, totalBytes: Int) {
        var rng = DualXoshiro256StarStar(seed: 0xDEAD_BEEF_CAFE_BABE)
        let wordsPerChunk = 4096
        var written = 0
        while totalBytes == 0 || written < totalBytes {
            var words = PRNGStreamEmitter.nextBlock(mode: mode, rng: &rng, wordCount: wordsPerChunk)
            let byteCount = words.count * MemoryLayout<UInt64>.size
            let toWrite = totalBytes > 0 ? Swift.min(byteCount, totalBytes - written) : byteCount
            let ok = words.withUnsafeMutableBytes { raw -> Bool in
                guard let base = raw.baseAddress else { return false }
                let data = Data(bytesNoCopy: base, count: toWrite, deallocator: .none)
                do {
                    try FileHandle.standardOutput.write(contentsOf: data)
                    return true
                } catch {
                    return false
                }
            }
            if !ok { break }
            written += toWrite
        }
    }

    private static func exitProcess(_ code: Int32) -> Never {
        #if canImport(Darwin)
            Darwin.exit(code)
        #elseif canImport(Glibc)
            Glibc.exit(code)
        #endif
    }
}
