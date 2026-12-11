import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("Independent Boost.Math + GNU MPFR Golden Corpus")
struct StatMPFRGoldenTests {
    @Test(
        "Every SpecialFunctionID matches Boost.Math + MPFR golden corpus across Double, SIMD2, SIMD4, and SIMD8",
        arguments: SpecialFunctionID.allCases
    )
    func verifySpecialFunctionGoldenCorpus(fn: SpecialFunctionID) {
        switch fn.arity {
        case .unary:
            verifyUnaryCorpus(fn)

        case .binary:
            verifyBinaryCorpus(fn)

        case .ternary:
            verifyTernaryCorpus(fn)
        }
    }

    @Test(
        "Every scalar DistributionID matches Boost.Math + MPFR golden corpus across CDF, InvCDF, and Double/SIMD2/4/8",
        arguments: DistributionID.scalarCorrelatableCases
    )
    func verifyDerivedDistributionGoldenCorpus(id: DistributionID) {
        verifyDerivedVectors(id: id, isInvCDF: false, vectors: id.cdfGoldenVectors)
        verifyDerivedVectors(id: id, isInvCDF: true, vectors: id.invCDFGoldenVectors)
    }

    @Test("Mixed-lane SIMD2 special functions have zero cross-lane contamination")
    func verifyMixedLaneSIMD2Isolation() {
        let zMix = SIMDDistributions.standardNormalInvCDF(SIMD2(1.0e-6, 0.5))
        #expect(Swift.abs(zMix[0] - SIMDDistributions.standardNormalInvCDF(1.0e-6)) <= 1.0e-14)
        #expect(zMix[1] == 0.0)

        let zNan = SIMDDistributions.standardNormalInvCDF(SIMD2(.nan, 0.975))
        #expect(zNan[0].isNaN)
        #expect(Swift.abs(zNan[1] - SIMDDistributions.standardNormalInvCDF(0.975)) <= 1.0e-14)

        let gMix = SIMDDistributions.regularizedLowerGamma(x: SIMD2(0.5, 10.0), shape: SIMD2(3.0, 2.5))
        #expect(Swift.abs(gMix[0] - SIMDDistributions.regularizedLowerGamma(x: 0.5, shape: 3.0)) <= 1.0e-14)
        #expect(Swift.abs(gMix[1] - SIMDDistributions.regularizedLowerGamma(x: 10.0, shape: 2.5)) <= 1.0e-14)

        let bMix = SIMDDistributions.regularizedIncompleteBeta(
            x: SIMD2(0.1, 0.9), alpha: SIMD2(2.0, 5.0), beta: SIMD2(5.0, 2.0))
        #expect(
            Swift.abs(bMix[0] - SIMDDistributions.regularizedIncompleteBeta(x: 0.1, alpha: 2.0, beta: 5.0)) <= 1.0e-14)
        #expect(
            Swift.abs(bMix[1] - SIMDDistributions.regularizedIncompleteBeta(x: 0.9, alpha: 5.0, beta: 2.0)) <= 1.0e-14)

        let tMix = SIMDDistributions.studentTCDF(SIMD2(-2.5, .infinity), df: SIMD2(3.0, 3.0))
        #expect(Swift.abs(tMix[0] - SIMDDistributions.studentTCDF(-2.5, df: 3.0)) <= 1.0e-14)
        #expect(tMix[1] == 1.0)
    }

    private func verifyDerivedVectors(
        id: DistributionID,
        isInvCDF: Bool,
        vectors: [DerivedStatGoldenVector]
    ) {
        let kindName = isInvCDF ? "InvCDF" : "CDF"
        #expect(!vectors.isEmpty, "\(id.rawValue).\(kindName) must declare MPFR golden vectors")
        for vector in vectors {
            for width in EvaluationWidth.allCases {
                let actual = id.evaluateDerived(isInvCDF: isInvCDF, vector: vector, width: width)
                let res = statMatchesReference(
                    actual: actual, expectedBits: vector.expectedBits,
                    maxULP: vector.maxULP, nearZeroAbsTol: vector.nearZeroAbsTol,
                    isDiscreteExact: vector.isDiscreteExact)
                #expect(
                    res.passed,
                    "\(id.rawValue).\(kindName) \(width.swiftTypeName) failed '\(vector.label)' (ulp=\(res.ulp))")
            }
        }
        for base in stride(from: 0, to: vectors.count, by: 8) {
            let batch = (0..<8).map { vectors[(base + $0) % vectors.count] }
            let out8 = isInvCDF ? id.evaluateDerivedInvCDF8(batch) : id.evaluateDerivedCDF8(batch)
            for lane in 0..<Swift.min(8, vectors.count - base) {
                let vec = vectors[base + lane]
                let res = statMatchesReference(
                    actual: out8[lane], expectedBits: vec.expectedBits,
                    maxULP: vec.maxULP, nearZeroAbsTol: vec.nearZeroAbsTol,
                    isDiscreteExact: vec.isDiscreteExact)
                #expect(
                    res.passed,
                    "\(id.rawValue).\(kindName) mixed-lane SIMD8 failed '\(vec.label)' (ulp=\(res.ulp))")
            }
        }
    }

    private func verifyUnaryCorpus(_ fn: SpecialFunctionID) {
        let vectors = fn.unaryGoldenVectors
        #expect(!vectors.isEmpty, "\(fn.rawValue) must declare MPFR golden vectors")
        for vector in vectors {
            let x = vector.input
            for width in EvaluationWidth.allCases {
                let actual: Double =
                    switch width {
                    case .scalar: fn.evaluateUnary(x)
                    case .simd(.lanes2): fn.evaluateUnary(SIMD2<Double>(repeating: x))[0]
                    case .simd(.lanes4): fn.evaluateUnary(SIMD4<Double>(repeating: x))[0]
                    case .simd(.lanes8): fn.evaluateUnary(SIMD8<Double>(repeating: x))[0]
                    }
                let res = statMatchesReference(
                    actual: actual, expectedBits: vector.expectedBits,
                    maxULP: vector.maxULP, nearZeroAbsTol: vector.nearZeroAbsTol)
                #expect(res.passed, "\(fn.rawValue) \(width.swiftTypeName) failed '\(vector.label)' at x=\(x)")
            }
        }
        for base in stride(from: 0, to: vectors.count, by: 8) {
            let v8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].input })
            let out8 = fn.evaluateUnary(v8)
            let out4Lo = fn.evaluateUnary(v8.lowHalf)
            let out4Hi = fn.evaluateUnary(v8.highHalf)
            for lane in 0..<Swift.min(8, vectors.count - base) {
                let vec = vectors[base + lane]
                let lane4 = lane < 4 ? out4Lo[lane] : out4Hi[lane - 4]
                #expect(
                    statMatchesReference(
                        actual: out8[lane], expectedBits: vec.expectedBits,
                        maxULP: vec.maxULP, nearZeroAbsTol: vec.nearZeroAbsTol
                    ).passed)
                #expect(
                    statMatchesReference(
                        actual: lane4, expectedBits: vec.expectedBits,
                        maxULP: vec.maxULP, nearZeroAbsTol: vec.nearZeroAbsTol
                    ).passed)
            }
        }
    }

    private func verifyBinaryCorpus(_ fn: SpecialFunctionID) {
        let vectors = fn.binaryGoldenVectors
        #expect(!vectors.isEmpty, "\(fn.rawValue) must declare MPFR golden vectors")
        for vector in vectors {
            let (a, b) = (vector.firstInput, vector.secondInput)
            for width in EvaluationWidth.allCases {
                let actual: Double =
                    switch width {
                    case .scalar: fn.evaluateBinary(a, b)
                    case .simd(.lanes2): fn.evaluateBinary(SIMD2(repeating: a), SIMD2(repeating: b))[0]
                    case .simd(.lanes4): fn.evaluateBinary(SIMD4(repeating: a), SIMD4(repeating: b))[0]
                    case .simd(.lanes8): fn.evaluateBinary(SIMD8(repeating: a), SIMD8(repeating: b))[0]
                    }
                let res = statMatchesReference(
                    actual: actual, expectedBits: vector.expectedBits,
                    maxULP: vector.maxULP, nearZeroAbsTol: vector.nearZeroAbsTol,
                    isDiscreteExact: fn.isDiscreteQuantile)
                #expect(res.passed, "\(fn.rawValue) \(width.swiftTypeName) failed '\(vector.label)' at (\(a), \(b))")
            }
        }
        for base in stride(from: 0, to: vectors.count, by: 8) {
            let a8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].firstInput })
            let b8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].secondInput })
            let out8 = fn.evaluateBinary(a8, b8)
            for lane in 0..<Swift.min(8, vectors.count - base) {
                let vec = vectors[base + lane]
                #expect(
                    statMatchesReference(
                        actual: out8[lane], expectedBits: vec.expectedBits,
                        maxULP: vec.maxULP, nearZeroAbsTol: vec.nearZeroAbsTol,
                        isDiscreteExact: fn.isDiscreteQuantile
                    ).passed)
            }
        }
    }

    private func verifyTernaryCorpus(_ fn: SpecialFunctionID) {
        let vectors = fn.ternaryGoldenVectors
        #expect(!vectors.isEmpty, "\(fn.rawValue) must declare MPFR golden vectors")
        for vector in vectors {
            let (a, b, c) = (vector.firstInput, vector.secondInput, vector.thirdInput)
            for width in EvaluationWidth.allCases {
                let actual: Double =
                    switch width {
                    case .scalar: fn.evaluateTernary(a, b, c)

                    case .simd(.lanes2):
                        fn.evaluateTernary(SIMD2(repeating: a), SIMD2(repeating: b), SIMD2(repeating: c))[0]

                    case .simd(.lanes4):
                        fn.evaluateTernary(SIMD4(repeating: a), SIMD4(repeating: b), SIMD4(repeating: c))[0]

                    case .simd(.lanes8):
                        fn.evaluateTernary(SIMD8(repeating: a), SIMD8(repeating: b), SIMD8(repeating: c))[0]
                    }
                let res = statMatchesReference(
                    actual: actual, expectedBits: vector.expectedBits,
                    maxULP: vector.maxULP, nearZeroAbsTol: vector.nearZeroAbsTol,
                    isDiscreteExact: fn.isDiscreteQuantile)
                #expect(
                    res.passed,
                    "\(fn.rawValue) \(width.swiftTypeName) failed '\(vector.label)' at (\(a), \(b), \(c))")
            }
        }
        for base in stride(from: 0, to: vectors.count, by: 8) {
            let a8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].firstInput })
            let b8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].secondInput })
            let c8 = SIMD8((0..<8).map { vectors[(base + $0) % vectors.count].thirdInput })
            let out8 = fn.evaluateTernary(a8, b8, c8)
            for lane in 0..<Swift.min(8, vectors.count - base) {
                let vec = vectors[base + lane]
                #expect(
                    statMatchesReference(
                        actual: out8[lane], expectedBits: vec.expectedBits,
                        maxULP: vec.maxULP, nearZeroAbsTol: vec.nearZeroAbsTol,
                        isDiscreteExact: fn.isDiscreteQuantile
                    ).passed)
            }
        }
    }
}
