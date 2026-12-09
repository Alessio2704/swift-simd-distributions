import SwiftSIMDDistributions
import Testing

private struct TernaryGoldenCase {
    let a: Double
    let b: Double
    let c: Double
    let expected: Double
}

@Suite("Layer 11: Independent 65-Digit Golden Vector Oracles")
struct SpecialAndQuantileGoldenTests {
    @Test("Every SpecialFunctionID matches independent 65-digit golden vectors")
    func verifySpecialFunctionGoldenVectors() {
        for fn in SpecialFunctionID.allCases {
            switch fn {
            case .normalCDF:
                let cases: [(x: Double, expected: Double)] = [
                    (-6.0, 9.86587645037698091e-10),
                    (-3.0, 1.34989803163009458e-03),
                    (-1.0, 1.58655253931457046e-01),
                    (0.0, 5.00000000000000000e-01),
                    (1.959963984540054, 9.74999999999999978e-01),
                    (5.0, 9.99999713348428076e-01)
                ]
                for c in cases {
                    let actual = SIMDDistributions.normalCDF(c.x)
                    assertRelClose(actual, c.expected, relTol: 1.0e-12, label: "normalCDF(\(c.x))")
                }

            case .standardNormalInvCDF:
                let cases: [(u: Double, expected: Double)] = [
                    (1.0e-10, -6.36134090240405659),
                    (1.0e-6, -4.75342430882289868),
                    (0.025, -1.95996398454005427),
                    (0.5, 0.0),
                    (0.975, 1.95996398454005427),
                    (0.999999, 4.75342430882289868),
                    (0.9999999999, 6.36134090240405659)
                ]
                for c in cases {
                    let actual = SIMDDistributions.standardNormalInvCDF(c.u)
                    assertRelClose(actual, c.expected, relTol: 1.0e-8, label: "standardNormalInvCDF(\(c.u))")
                }

            case .studentTCDF:
                let cases: [(t: Double, df: Double, expected: Double)] = [
                    (0.0, 1.0, 5.00000000000000000e-01),
                    (1.0, 1.0, 7.50000000000000000e-01),
                    (-2.5, 3.0, 4.38533235040327735e-02),
                    (2.2281388519649385, 10.0, 9.74999999999095701e-01),
                    (5.0, 2.0, 9.81125224324688183e-01)
                ]
                for c in cases {
                    let actual = SIMDDistributions.studentTCDF(c.t, df: c.df)
                    assertRelClose(actual, c.expected, relTol: 1.0e-12, label: "studentTCDF(\(c.t), \(c.df))")
                }

            case .regularizedLowerGamma:
                let cases: [(x: Double, a: Double, expected: Double)] = [
                    (0.001, 0.2, 2.73530102033034017e-01),
                    (0.5, 0.5, 6.82689492137085852e-01),
                    (3.0, 3.0, 5.76809918873156469e-01),
                    (10.0, 2.5, 9.98750269436968652e-01),
                    (500.0, 500.0, 5.05947146170760309e-01)
                ]
                for c in cases {
                    let actual = SIMDDistributions.regularizedLowerGamma(x: c.x, shape: c.a)
                    assertRelClose(actual, c.expected, relTol: 1.0e-12, label: "regLowerGamma(\(c.x), \(c.a))")
                }

            case .regularizedIncompleteBeta:
                let cases: [TernaryGoldenCase] = [
                    TernaryGoldenCase(a: 0.01, b: 0.3, c: 0.3, expected: 1.39551927829726224e-01),
                    TernaryGoldenCase(a: 0.5, b: 0.3, c: 0.3, expected: 5.00000000000000000e-01),
                    TernaryGoldenCase(a: 0.2, b: 0.4, c: 3.0, expected: 7.87538096872425597e-01),
                    TernaryGoldenCase(a: 0.3, b: 2.0, c: 5.0, expected: 5.79825000000000035e-01),
                    TernaryGoldenCase(a: 0.9, b: 5.0, c: 2.0, expected: 8.85735000000000050e-01)
                ]
                for c in cases {
                    let actual = SIMDDistributions.regularizedIncompleteBeta(x: c.a, alpha: c.b, beta: c.c)
                    assertRelClose(
                        actual, c.expected, relTol: 1.0e-12, label: "regIncompleteBeta(\(c.a), \(c.b), \(c.c))")
                }
            }
        }
    }

    @Test("Every QuantilePrimitiveID matches independent 65-digit golden vectors")
    func verifyQuantilePrimitiveGoldenVectors() {
        for q in QuantilePrimitiveID.allCases {
            switch q {
            case .gammaInvCDF:
                let cases: [(u: Double, a: Double, expected: Double)] = [
                    (1.0e-6, 0.2, 6.52548084345723263e-31),
                    (0.001, 0.2, 6.52548084345723570e-16),
                    (0.5, 0.5, 2.27468211559786387e-01),
                    (0.95, 3.0, 6.29579362187199010),
                    (0.999, 10.0, 22.6573733090629297)
                ]
                for c in cases {
                    let actual = SIMDDistributions.gammaInvCDF(u: c.u, shape: c.a)
                    assertRelClose(actual, c.expected, relTol: 1.0e-9, label: "gammaInvCDF(\(c.u), \(c.a))")
                }

            case .betaInvCDF:
                let cases: [TernaryGoldenCase] = [
                    TernaryGoldenCase(a: 0.001, b: 0.3, c: 0.3, expected: 7.13228093799660656e-10),
                    TernaryGoldenCase(a: 0.999, b: 0.3, c: 0.3, expected: 9.99999999286771857e-01),
                    TernaryGoldenCase(a: 0.999, b: 0.4, c: 3.0, expected: 8.39541783153238019e-01),
                    TernaryGoldenCase(a: 0.37, b: 2.0, c: 5.0, expected: 2.10324632521743937e-01),
                    TernaryGoldenCase(a: 1.0e-6, b: 2.0, c: 5.0, expected: 2.58287829354063617e-04)
                ]
                for c in cases {
                    let actual = SIMDDistributions.betaInvCDF(u: c.a, alpha: c.b, beta: c.c)
                    assertRelClose(actual, c.expected, relTol: 1.0e-9, label: "betaInvCDF(\(c.a), \(c.b), \(c.c))")
                }

            case .poissonInvCDF:
                let cases: [(u: Double, rate: Double, expected: Double)] = [
                    (0.5, 0.1, 0.0), (0.99, 4.5, 10.0), (0.5, 500.0, 500.0), (0.999, 500.0, 571.0)
                ]
                for c in cases {
                    let actual = SIMDDistributions.poissonInvCDF(
                        u: SIMD2(repeating: c.u), rate: SIMD2(repeating: c.rate))[0]
                    #expect(
                        actual == c.expected, "poissonInvCDF(\(c.u), \(c.rate)) got \(actual), expected \(c.expected)")
                }

            case .binomialInvCDF:
                let cases: [TernaryGoldenCase] = [
                    TernaryGoldenCase(a: 0.5, b: 20.0, c: 0.35, expected: 7.0),
                    TernaryGoldenCase(a: 0.99, b: 1000.0, c: 0.001, expected: 4.0),
                    TernaryGoldenCase(a: 0.5, b: 1000.0, c: 0.5, expected: 500.0),
                    TernaryGoldenCase(a: 0.01, b: 50.0, c: 0.99, expected: 47.0)
                ]
                for c in cases {
                    let actual = SIMDDistributions.binomialInvCDF(
                        u: SIMD2(repeating: c.a), trials: SIMD2(repeating: c.b), probability: SIMD2(repeating: c.c))[0]
                    #expect(
                        actual == c.expected,
                        "binomialInvCDF(\(c.a), \(c.b), \(c.c)) got \(actual), expected \(c.expected)")
                }

            case .negBinomialInvCDF:
                let cases: [TernaryGoldenCase] = [
                    TernaryGoldenCase(a: 0.5, b: 0.5, c: 0.2, expected: 1.0),
                    TernaryGoldenCase(a: 0.9, b: 5.0, c: 0.4, expected: 13.0),
                    TernaryGoldenCase(a: 0.99, b: 50.0, c: 0.95, expected: 7.0)
                ]
                for c in cases {
                    let actual = SIMDDistributions.negBinomialInvCDF(
                        u: SIMD2(repeating: c.a), successes: SIMD2(repeating: c.b), probability: SIMD2(repeating: c.c))[
                            0]
                    #expect(
                        actual == c.expected,
                        "negBinomialInvCDF(\(c.a), \(c.b), \(c.c)) got \(actual), expected \(c.expected)")
                }
            }
        }
    }

    @Test("Mixed-lane SIMD2 special functions have zero cross-lane contamination")
    func verifyMixedLaneSIMD2Isolation() {
        let zMix = SIMDDistributions.standardNormalInvCDF(SIMD2(1.0e-6, 0.5))
        assertRelClose(zMix[0], SIMDDistributions.standardNormalInvCDF(1.0e-6), relTol: 1.0e-14, label: "zMix[0]")
        #expect(zMix[1] == 0.0)

        let zNan = SIMDDistributions.standardNormalInvCDF(SIMD2(.nan, 0.975))
        #expect(zNan[0].isNaN)
        assertRelClose(zNan[1], SIMDDistributions.standardNormalInvCDF(0.975), relTol: 1.0e-14, label: "zNan[1]")

        let gMix = SIMDDistributions.regularizedLowerGamma(x: SIMD2(0.5, 10.0), shape: SIMD2(3.0, 2.5))
        assertRelClose(
            gMix[0], SIMDDistributions.regularizedLowerGamma(x: 0.5, shape: 3.0), relTol: 1.0e-14, label: "gMix[0]")
        assertRelClose(
            gMix[1], SIMDDistributions.regularizedLowerGamma(x: 10.0, shape: 2.5), relTol: 1.0e-14, label: "gMix[1]")

        let bMix = SIMDDistributions.regularizedIncompleteBeta(
            x: SIMD2(0.1, 0.9), alpha: SIMD2(2.0, 5.0), beta: SIMD2(5.0, 2.0))
        assertRelClose(
            bMix[0],
            SIMDDistributions.regularizedIncompleteBeta(x: 0.1, alpha: 2.0, beta: 5.0),
            relTol: 1.0e-14,
            label: "bMix[0]")
        assertRelClose(
            bMix[1],
            SIMDDistributions.regularizedIncompleteBeta(x: 0.9, alpha: 5.0, beta: 2.0),
            relTol: 1.0e-14,
            label: "bMix[1]")

        let tMix = SIMDDistributions.studentTCDF(SIMD2(-2.5, .infinity), df: SIMD2(3.0, 3.0))
        assertRelClose(tMix[0], SIMDDistributions.studentTCDF(-2.5, df: 3.0), relTol: 1.0e-14, label: "tMix[0]")
        #expect(tMix[1] == 1.0)
    }

    private func assertRelClose(_ actual: Double, _ expected: Double, relTol: Double, label: String) {
        let scale = Swift.max(1.0e-30, Swift.abs(expected))
        let relErr = Swift.abs(actual - expected) / scale
        #expect(relErr <= relTol, "\(label): got \(actual), expected \(expected), relErr=\(relErr)")
    }
}
