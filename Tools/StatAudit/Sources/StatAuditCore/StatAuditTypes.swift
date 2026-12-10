public import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - StatAudit Input & Scorecard Types

public struct StatBinaryInput: Sendable {
    public let first: Double
    public let second: Double

    public init(_ first: Double, _ second: Double) {
        self.first = first
        self.second = second
    }
}

public struct StatTernaryInput: Sendable {
    public let first: Double
    public let second: Double
    public let third: Double

    public init(_ first: Double, _ second: Double, _ third: Double) {
        self.first = first
        self.second = second
        self.third = third
    }
}

public struct StatAnchorVector: Sendable {
    public let inputs: [Double]
    public let label: String

    public init(_ inputs: [Double], label: String) {
        self.inputs = inputs
        self.label = label
    }
}

public struct StatRegimeWorstPoint: Sendable {
    public let inputBits: [UInt64]
    public let expectedBits: UInt64
    public let relErr: Double
    public let ulp: UInt64
    public let label: String
}

public struct StatRegimeWorstTracker: Sendable {
    public static let defaultCapacity = 16
    public let capacity: Int
    public private(set) var entries: [StatRegimeWorstPoint] = []

    public init(capacity: Int = Self.defaultCapacity) {
        self.capacity = capacity
    }

    public mutating func record(_ candidate: StatRegimeWorstPoint) {
        if entries.contains(where: { $0.inputBits == candidate.inputBits }) {
            return
        }
        entries.append(candidate)
        entries.sort { lhs, rhs in
            if lhs.relErr != rhs.relErr { return lhs.relErr > rhs.relErr }
            return lhs.ulp > rhs.ulp
        }
        if entries.count > capacity {
            entries.removeLast(entries.count - capacity)
        }
    }
}

public struct StatAuditScorecard: Sendable {
    public let function: SpecialFunctionID
    public let totalEvaluations: Int
    public let observedMaxRelErr: Double
    public let contractMaxRelErr: Double
    public let nearZeroAbsTol: Double
    public let observedMaxULP: UInt64
    public let exactRoundedCount: Int
    public let crossWidthMismatchCount: Int
    public let specialValueMismatchCount: Int
    public let errorViolationCount: Int
    public let worstInputDescription: String
    public let topWorstPoints: [StatRegimeWorstPoint]
    public let anchorVectors: [StatRegimeWorstPoint]

    public var exactRoundedPercent: Double {
        guard totalEvaluations > 0 else { return 0.0 }
        return 100.0 * Double(exactRoundedCount) / Double(totalEvaluations)
    }

    public var passed: Bool {
        crossWidthMismatchCount == 0 && specialValueMismatchCount == 0 && errorViolationCount == 0
    }
}

// MARK: - Audit Profiles

public struct StatUnaryAuditProfile: Sendable {
    public let maxRelErr: Double
    public let nearZeroAbsTol: Double
    public let referenceEvaluator: @Sendable (Double) -> Double
    public let sampleGenerator: @Sendable (Int) -> [Double]
    public let goldenAnchors: [StatAnchorVector]

    public init(
        maxRelErr: Double,
        nearZeroAbsTol: Double,
        referenceEvaluator: @escaping @Sendable (Double) -> Double,
        sampleGenerator: @escaping @Sendable (Int) -> [Double],
        goldenAnchors: [StatAnchorVector]
    ) {
        self.maxRelErr = maxRelErr
        self.nearZeroAbsTol = nearZeroAbsTol
        self.referenceEvaluator = referenceEvaluator
        self.sampleGenerator = sampleGenerator
        self.goldenAnchors = goldenAnchors
    }
}

public struct StatBinaryAuditProfile: Sendable {
    public let maxRelErr: Double
    public let nearZeroAbsTol: Double
    public let isDiscreteExact: Bool
    public let referenceEvaluator: @Sendable (Double, Double) -> Double
    public let discreteCDFAt: (@Sendable (Int, Double) -> Double)?
    public let sampleGenerator: @Sendable (Int) -> [StatBinaryInput]
    public let goldenAnchors: [StatAnchorVector]

    public init(
        maxRelErr: Double,
        nearZeroAbsTol: Double,
        isDiscreteExact: Bool = false,
        referenceEvaluator: @escaping @Sendable (Double, Double) -> Double,
        discreteCDFAt: (@Sendable (Int, Double) -> Double)? = nil,
        sampleGenerator: @escaping @Sendable (Int) -> [StatBinaryInput],
        goldenAnchors: [StatAnchorVector]
    ) {
        self.maxRelErr = maxRelErr
        self.nearZeroAbsTol = nearZeroAbsTol
        self.isDiscreteExact = isDiscreteExact
        self.referenceEvaluator = referenceEvaluator
        self.discreteCDFAt = discreteCDFAt
        self.sampleGenerator = sampleGenerator
        self.goldenAnchors = goldenAnchors
    }
}

public struct StatTernaryAuditProfile: Sendable {
    public let maxRelErr: Double
    public let nearZeroAbsTol: Double
    public let isDiscreteExact: Bool
    public let referenceEvaluator: @Sendable (Double, Double, Double) -> Double
    public let discreteCDFAt: (@Sendable (Int, Double, Double) -> Double)?
    public let sampleGenerator: @Sendable (Int) -> [StatTernaryInput]
    public let goldenAnchors: [StatAnchorVector]

    public init(
        maxRelErr: Double,
        nearZeroAbsTol: Double,
        isDiscreteExact: Bool = false,
        referenceEvaluator: @escaping @Sendable (Double, Double, Double) -> Double,
        discreteCDFAt: (@Sendable (Int, Double, Double) -> Double)? = nil,
        sampleGenerator: @escaping @Sendable (Int) -> [StatTernaryInput],
        goldenAnchors: [StatAnchorVector]
    ) {
        self.maxRelErr = maxRelErr
        self.nearZeroAbsTol = nearZeroAbsTol
        self.isDiscreteExact = isDiscreteExact
        self.referenceEvaluator = referenceEvaluator
        self.discreteCDFAt = discreteCDFAt
        self.sampleGenerator = sampleGenerator
        self.goldenAnchors = goldenAnchors
    }
}
