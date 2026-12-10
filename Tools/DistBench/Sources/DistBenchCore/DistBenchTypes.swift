public import SwiftSIMDDistributionsTestSupport

// MARK: - DistBench Modes, Categories & Parity Verification

public enum DistBenchMode: String, CaseIterable, Sendable {
    case coherent
    case divergent
}

public enum DistBenchCategory: String, CaseIterable, Sendable {
    case primitives
    case distributions
    case specialFunctions
    case combinators
}

public struct DistBenchmarkOutcome: Sendable {
    public let category: DistBenchCategory
    public let label: String
    public let width: StatEvaluationWidth
    public let baselineName: String
    public let variates: Int
    public let swiftMPerSec: Double
    public let baselineMPerSec: Double
    public let ratio: Double
    public let parityPassed: Bool
    public let parityDetail: String

    public init(
        category: DistBenchCategory,
        label: String,
        width: StatEvaluationWidth,
        baselineName: String,
        variates: Int,
        swiftMPerSec: Double,
        baselineMPerSec: Double,
        ratio: Double,
        parityPassed: Bool,
        parityDetail: String
    ) {
        self.category = category
        self.label = label
        self.width = width
        self.baselineName = baselineName
        self.variates = variates
        self.swiftMPerSec = swiftMPerSec
        self.baselineMPerSec = baselineMPerSec
        self.ratio = ratio
        self.parityPassed = parityPassed
        self.parityDetail = parityDetail
    }
}

public enum DistBenchParity: Sendable {
    public static func evaluateOutcome(_ outcome: DistBenchmarkOutcome, minRatio: Double) -> Bool {
        outcome.parityPassed
            && outcome.ratio >= minRatio
            && outcome.swiftMPerSec > 0.0
            && outcome.baselineMPerSec > 0.0
    }

    public static func verifySpecialParity(
        swift: [Double],
        ref: [Double],
        maxRelErr: Double,
        nearZeroAbsTol: Double = 1.0e-14,
        isDiscrete: Bool = false
    ) -> (passed: Bool, maxRelErr: Double) {
        guard swift.count == ref.count, !swift.isEmpty else { return (false, .infinity) }
        var worstRel = 0.0
        for (a, e) in zip(swift, ref) {
            if !a.isFinite || !e.isFinite { return (false, .infinity) }
            if isDiscrete {
                if a != e { return (false, Swift.abs(a - e)) }
                continue
            }
            let absErr = Swift.abs(a - e)
            let relErr = e == 0.0 ? absErr : absErr / Swift.abs(e)
            if relErr > worstRel { worstRel = relErr }
            if !(absErr <= nearZeroAbsTol || relErr <= maxRelErr) {
                return (false, relErr)
            }
        }
        return (true, worstRel)
    }

    public static func verifySamplerMeanParity(
        mean: Double,
        expectedMean: Double,
        stdDev: Double,
        count: Int
    ) -> Bool {
        guard mean.isFinite, count > 0 else { return false }
        let tol = Swift.max(0.25, 8.0 * Swift.max(stdDev, 0.5) / Double(count).squareRoot())
        return Swift.abs(mean - expectedMean) <= tol
    }
}
