// MARK: - MPFR-Certified Exact Bit-Pattern Golden Vector Types & Matchers

/// A single unary statistical test vector certified against Boost.Math + GNU MPFR.
public struct UnaryStatGoldenVector: Sendable {
    public let inputBits: UInt64
    public let expectedBits: UInt64
    public let maxULP: UInt64
    public let nearZeroAbsTol: Double
    public let label: String

    public init(
        inputBits: UInt64,
        expectedBits: UInt64,
        maxULP: UInt64,
        nearZeroAbsTol: Double,
        label: String
    ) {
        self.inputBits = inputBits
        self.expectedBits = expectedBits
        self.maxULP = maxULP
        self.nearZeroAbsTol = nearZeroAbsTol
        self.label = label
    }

    public var input: Double { Double(bitPattern: inputBits) }
    public var expected: Double { Double(bitPattern: expectedBits) }
}

/// A single binary statistical test vector certified against Boost.Math + GNU MPFR.
public struct BinaryStatGoldenVector: Sendable {
    public let firstInputBits: UInt64
    public let secondInputBits: UInt64
    public let expectedBits: UInt64
    public let maxULP: UInt64
    public let nearZeroAbsTol: Double
    public let label: String

    public init(
        firstInputBits: UInt64,
        secondInputBits: UInt64,
        expectedBits: UInt64,
        maxULP: UInt64,
        nearZeroAbsTol: Double,
        label: String
    ) {
        self.firstInputBits = firstInputBits
        self.secondInputBits = secondInputBits
        self.expectedBits = expectedBits
        self.maxULP = maxULP
        self.nearZeroAbsTol = nearZeroAbsTol
        self.label = label
    }

    public var firstInput: Double { Double(bitPattern: firstInputBits) }
    public var secondInput: Double { Double(bitPattern: secondInputBits) }
    public var expected: Double { Double(bitPattern: expectedBits) }
}

/// A single ternary statistical test vector certified against Boost.Math + GNU MPFR.
public struct TernaryStatGoldenVector: Sendable {
    public let firstInputBits: UInt64
    public let secondInputBits: UInt64
    public let thirdInputBits: UInt64
    public let expectedBits: UInt64
    public let maxULP: UInt64
    public let nearZeroAbsTol: Double
    public let label: String

    public init(
        firstInputBits: UInt64,
        secondInputBits: UInt64,
        thirdInputBits: UInt64,
        expectedBits: UInt64,
        maxULP: UInt64,
        nearZeroAbsTol: Double,
        label: String
    ) {
        self.firstInputBits = firstInputBits
        self.secondInputBits = secondInputBits
        self.thirdInputBits = thirdInputBits
        self.expectedBits = expectedBits
        self.maxULP = maxULP
        self.nearZeroAbsTol = nearZeroAbsTol
        self.label = label
    }

    public var firstInput: Double { Double(bitPattern: firstInputBits) }
    public var secondInput: Double { Double(bitPattern: secondInputBits) }
    public var thirdInput: Double { Double(bitPattern: thirdInputBits) }
    public var expected: Double { Double(bitPattern: expectedBits) }
}

/// A single derived distribution CDF or InvCDF test vector certified against Boost.Math + GNU MPFR.
public struct DerivedStatGoldenVector: Sendable {
    public let argBits: [UInt64]
    public let weightBits: [UInt64]
    public let valueBits: [UInt64]
    public let expectedBits: UInt64
    public let maxULP: UInt64
    public let nearZeroAbsTol: Double
    public let isDiscreteExact: Bool
    public let label: String

    public init(
        argBits: [UInt64],
        weightBits: [UInt64] = [],
        valueBits: [UInt64] = [],
        expectedBits: UInt64,
        maxULP: UInt64,
        nearZeroAbsTol: Double,
        isDiscreteExact: Bool = false,
        label: String
    ) {
        self.argBits = argBits
        self.weightBits = weightBits
        self.valueBits = valueBits
        self.expectedBits = expectedBits
        self.maxULP = maxULP
        self.nearZeroAbsTol = nearZeroAbsTol
        self.isDiscreteExact = isDiscreteExact
        self.label = label
    }

    public var args: [Double] { argBits.map(Double.init(bitPattern:)) }
    public var weights: [Double] { weightBits.map(Double.init(bitPattern:)) }
    public var values: [Double] { valueBits.map(Double.init(bitPattern:)) }
}

/// Exact IEEE-754 Binary64 ULP distance between two finite `Double` values.
public func statULPDistance(_ lhs: Double, _ rhs: Double) -> UInt64 {
    if lhs == rhs {
        return 0
    }
    let lhsBits = lhs.bitPattern
    let rhsBits = rhs.bitPattern
    if (lhsBits >> 63) != (rhsBits >> 63) {
        return (lhsBits & 0x7FFF_FFFF_FFFF_FFFF) &+ (rhsBits & 0x7FFF_FFFF_FFFF_FFFF)
    }
    return lhsBits > rhsBits ? lhsBits - rhsBits : rhsBits - lhsBits
}

/// Result of comparing an actual `Double` against an MPFR-certified reference bit pattern.
public struct StatMatchResult: Sendable {
    public let passed: Bool
    public let isSpecialMismatch: Bool
    public let ulp: UInt64
    public let relErr: Double
    public let absErr: Double
}

/// Verifies an actual `Double` against an MPFR-certified IEEE-754 Binary64 reference bit pattern.
public func statMatchesReference(
    actual: Double,
    expectedBits: UInt64,
    maxULP: UInt64,
    nearZeroAbsTol: Double = 0.0,
    isDiscreteExact: Bool = false
) -> StatMatchResult {
    let expected = Double(bitPattern: expectedBits)
    if expected.isNaN {
        let ok = actual.isNaN
        return StatMatchResult(passed: ok, isSpecialMismatch: !ok, ulp: 0, relErr: 0.0, absErr: 0.0)
    }
    if expected.isInfinite {
        let ok = actual.isInfinite && actual.sign == expected.sign
        return StatMatchResult(passed: ok, isSpecialMismatch: !ok, ulp: 0, relErr: 0.0, absErr: 0.0)
    }
    if !actual.isFinite {
        return StatMatchResult(passed: false, isSpecialMismatch: true, ulp: 0, relErr: .infinity, absErr: .infinity)
    }
    if isDiscreteExact {
        let ok = actual == expected
        let absErr = Swift.abs(actual - expected)
        let relErr = expected == 0.0 ? absErr : absErr / Swift.abs(expected)
        return StatMatchResult(
            passed: ok,
            isSpecialMismatch: false,
            ulp: statULPDistance(actual, expected),
            relErr: relErr,
            absErr: absErr
        )
    }
    let ulp = statULPDistance(actual, expected)
    let absErr = Swift.abs(actual - expected)
    let relErr = expected == 0.0 ? absErr : absErr / Swift.abs(expected)
    let withinAbs = nearZeroAbsTol > 0.0 && absErr <= nearZeroAbsTol
    let passed = withinAbs || ulp <= maxULP
    return StatMatchResult(
        passed: passed,
        isSpecialMismatch: false,
        ulp: ulp,
        relErr: relErr,
        absErr: absErr
    )
}
