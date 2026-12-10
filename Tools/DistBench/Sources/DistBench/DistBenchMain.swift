import Dispatch
import DistBenchCore
import Foundation
import SwiftSIMDDistributionsTestSupport

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#endif

@main
enum DistBenchMain {
    static func main() {
        let args = CommandLine.arguments
        let benchMode: DistBenchMode = args.contains("--divergent") ? .divergent : .coherent
        let isQuick = args.contains("--quick")
        let allWidths = args.contains("--all-widths")
        let enforceThreshold = !args.contains("--no-fail")
        let isCI = ProcessInfo.processInfo.environment["CI"] != nil
        var minRatio = isCI ? 0.05 : 0.06
        if let idx = args.firstIndex(of: "--min-ratio"), idx + 1 < args.count, let parsed = Double(args[idx + 1]) {
            minRatio = parsed
        }
        var retryBelow = minRatio
        if let idx = args.firstIndex(of: "--retry-below"), idx + 1 < args.count, let parsed = Double(args[idx + 1]) {
            retryBelow = parsed
        }

        let widths: [StatEvaluationWidth] =
            if allWidths {
                StatEvaluationWidth.allCases
            } else if isQuick {
                [.lanes8]
            } else {
                [.lanes2, .lanes4, .lanes8]
            }

        let startNs = DispatchTime.now().uptimeNanoseconds
        print("=== SwiftSIMDDistributions vs GNU GSL / Boost.Math Throughput Benchmark ===")
        print(
            "Mode: \(benchMode.rawValue) (\(isQuick ? "quick" : "full"))"
                + " | Widths: \(widths.map(\.swiftTypeName).joined(separator: ", "))"
                + " | Threshold: >= \(String(format: "%.2fx", minRatio))"
        )

        var totalPass = 0
        var totalCount = 0
        var failLabels: [String] = []
        var minObserved = Double.infinity
        var maxObserved = 0.0
        var logSum = 0.0

        for width in widths {
            print("\n--- Width: \(width.swiftTypeName) ---")
            let outcomes = DistBenchRunner.runAll(
                mode: benchMode,
                width: width,
                isQuick: isQuick,
                retryBelowRatio: retryBelow
            )
            var widthPass = 0
            for item in outcomes {
                let passed = DistBenchParity.evaluateOutcome(item, minRatio: minRatio)
                totalCount += 1
                if passed {
                    widthPass += 1
                    totalPass += 1
                } else {
                    let reason = item.parityPassed ? String(format: "%.2fx", item.ratio) : "PARITY_FAIL"
                    failLabels.append("\(width.swiftTypeName):\(item.label) (\(reason))")
                }
                minObserved = Swift.min(minObserved, item.ratio)
                maxObserved = Swift.max(maxObserved, item.ratio)
                logSum += Foundation.log(Swift.max(item.ratio, 1.0e-9))

                let status = passed ? "PASS" : "FAIL"
                let label = padRight(item.label, to: 25)
                let baseTag = padRight(item.baselineName, to: 7)
                let swiftStr = String(format: "%8.2f", item.swiftMPerSec)
                let baseStr = String(format: "%8.2f", item.baselineMPerSec)
                let ratioStr = String(format: "%6.2fx", item.ratio)
                print(
                    "BENCHMARK [\(label)] | Base: \(baseTag) | Swift: \(swiftStr) M/s"
                        + " | Ref: \(baseStr) M/s | Ratio: \(ratioStr) | [\(status)]"
                )
            }
            print("Width \(width.swiftTypeName): \(widthPass)/\(outcomes.count) passed")
        }

        let geomean = Foundation.exp(logSum / Double(Swift.max(totalCount, 1)))
        let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1.0e9
        print(
            "\nSummary: \(totalPass)/\(totalCount) passed"
                + " | min: \(String(format: "%.2fx", minObserved))"
                + " | geomean: \(String(format: "%.2fx", geomean))"
                + " | max: \(String(format: "%.2fx", maxObserved))"
                + " | elapsed: \(String(format: "%.2f", elapsedSec)) s"
        )
        if !failLabels.isEmpty {
            print("Below threshold: \(failLabels.joined(separator: ", "))")
            if enforceThreshold {
                #if canImport(Darwin)
                    Darwin.exit(1)
                #elseif canImport(Glibc)
                    Glibc.exit(1)
                #endif
            }
        }
    }

    private static func padRight(_ text: String, to width: Int) -> String {
        text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
    }
}
