public import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Derived Distribution MPFR Audit Types

public enum DistributionAuditKind: String, CaseIterable, Sendable {
    case cdf
    case invCDF

    public var label: String {
        switch self {
        case .cdf: "CDF"
        case .invCDF: "InvCDF"
        }
    }
}

public struct DistributionAuditKey: Hashable, Sendable {
    public let distribution: DistributionID
    public let kind: DistributionAuditKind

    public init(distribution: DistributionID, kind: DistributionAuditKind) {
        self.distribution = distribution
        self.kind = kind
    }

    public var displayName: String {
        "\(distribution.rawValue).\(kind.label)"
    }

    public static var allKeys: [Self] {
        var result: [Self] = []
        result.reserveCapacity(DistributionID.scalarCorrelatableCases.count * DistributionAuditKind.allCases.count)
        for distID in DistributionID.scalarCorrelatableCases {
            for auditKind in DistributionAuditKind.allCases {
                result.append(Self(distribution: distID, kind: auditKind))
            }
        }
        return result
    }
}

public struct DistributionSamplePoint: Sendable {
    public let args: [Double]
    public let weights: [Double]
    public let values: [Double]
    public let description: String

    public init(_ args: [Double], description: String) {
        self.args = args
        self.weights = []
        self.values = []
        self.description = description
    }

    public init(x: Double, weights: [Double], values: [Double], description: String) {
        self.args = [x]
        self.weights = weights
        self.values = values
        self.description = description
    }
}

public struct DistributionGoldenPoint: Sendable {
    public let argBits: [UInt64]
    public let weightBits: [UInt64]
    public let valueBits: [UInt64]
    public let expectedBits: UInt64
    public let relErr: Double
    public let ulp: UInt64
    public let label: String

    public init(
        argBits: [UInt64],
        weightBits: [UInt64] = [],
        valueBits: [UInt64] = [],
        expectedBits: UInt64,
        relErr: Double,
        ulp: UInt64,
        label: String
    ) {
        self.argBits = argBits
        self.weightBits = weightBits
        self.valueBits = valueBits
        self.expectedBits = expectedBits
        self.relErr = relErr
        self.ulp = ulp
        self.label = label
    }

    public var uniqueKey: [UInt64] {
        argBits + weightBits + valueBits
    }
}

public struct DistributionAuditScorecard: Sendable {
    public let key: DistributionAuditKey
    public let totalEvaluations: Int
    public let observedMaxRelErr: Double
    public let contractMaxULP: UInt64
    public let nearZeroAbsTol: Double
    public let isDiscreteExact: Bool
    public let observedMaxULP: UInt64
    public let exactRoundedCount: Int
    public let crossWidthMismatchCount: Int
    public let specialValueMismatchCount: Int
    public let errorViolationCount: Int
    public let worstInputDescription: String
    public let anchorVectors: [DistributionGoldenPoint]
    public let topWorstPoints: [DistributionGoldenPoint]

    public var exactRoundedPercent: Double {
        guard totalEvaluations > 0 else { return 0.0 }
        return 100.0 * Double(exactRoundedCount) / Double(totalEvaluations)
    }

    public var passed: Bool {
        crossWidthMismatchCount == 0 && specialValueMismatchCount == 0 && errorViolationCount == 0
    }
}

public struct DistributionAuditProfile: Sendable {
    public let key: DistributionAuditKey
    public let maxULP: UInt64
    public let nearZeroAbsTol: Double
    public let isDiscreteExact: Bool
    public let referenceEvaluator: @Sendable (DistributionSamplePoint) -> Double
    public let discreteBoundaryCheck: (@Sendable (DistributionSamplePoint, Double, Double) -> Bool)?
    public let sampleGenerator: @Sendable (Int) -> [DistributionSamplePoint]
    public let eval1: @Sendable (DistributionSamplePoint) -> Double
    public let eval2: @Sendable ([DistributionSamplePoint]) -> SIMD2<Double>
    public let eval4: @Sendable ([DistributionSamplePoint]) -> SIMD4<Double>
    public let eval8: @Sendable ([DistributionSamplePoint]) -> SIMD8<Double>

    public init(
        key: DistributionAuditKey,
        maxULP: UInt64,
        nearZeroAbsTol: Double,
        isDiscreteExact: Bool = false,
        referenceEvaluator: @escaping @Sendable (DistributionSamplePoint) -> Double,
        discreteBoundaryCheck: (@Sendable (DistributionSamplePoint, Double, Double) -> Bool)? = nil,
        sampleGenerator: @escaping @Sendable (Int) -> [DistributionSamplePoint],
        eval1: @escaping @Sendable (DistributionSamplePoint) -> Double,
        eval2: @escaping @Sendable ([DistributionSamplePoint]) -> SIMD2<Double>,
        eval4: @escaping @Sendable ([DistributionSamplePoint]) -> SIMD4<Double>,
        eval8: @escaping @Sendable ([DistributionSamplePoint]) -> SIMD8<Double>
    ) {
        self.key = key
        self.maxULP = maxULP
        self.nearZeroAbsTol = nearZeroAbsTol
        self.isDiscreteExact = isDiscreteExact
        self.referenceEvaluator = referenceEvaluator
        self.discreteBoundaryCheck = discreteBoundaryCheck
        self.sampleGenerator = sampleGenerator
        self.eval1 = eval1
        self.eval2 = eval2
        self.eval4 = eval4
        self.eval8 = eval8
    }
}
