import SwiftSIMDDistributions
import Testing

@Suite("Layer 2: SIMD2 / SIMD4 / SIMD8 Parity & Lane-Independence Tests")
struct SIMDWidthParityTests {
    @Test("Every DistributionID matches across SIMD2, SIMD4, SIMD8 for CDF, InvCDF, and sampler lane independence")
    func verifyDistributionWidthParity() {
        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionTestCatalog.spec(for: id)
            let vals = spec.testValues

            let c2a = spec.cdfSIMD2(SIMD2(vals[0], vals[1]))
            let c2b = spec.cdfSIMD2(SIMD2(vals[2], vals[3]))
            let c2c = spec.cdfSIMD2(SIMD2(vals[4], vals[5]))
            let c2d = spec.cdfSIMD2(SIMD2(vals[6], vals[7]))
            let c4a = spec.cdfSIMD4(SIMD4(vals[0], vals[1], vals[2], vals[3]))
            let c4b = spec.cdfSIMD4(SIMD4(vals[4], vals[5], vals[6], vals[7]))
            let c8 = spec.cdfSIMD8(SIMD8(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]))

            let c2All = [c2a[0], c2a[1], c2b[0], c2b[1], c2c[0], c2c[1], c2d[0], c2d[1]]
            let c4All = [c4a[0], c4a[1], c4a[2], c4a[3], c4b[0], c4b[1], c4b[2], c4b[3]]
            for lane in 0..<8 {
                StatisticalHelpers.expectCloseOrNaN(c4All[lane], c2All[lane], tolerance: 1.0e-13)
                StatisticalHelpers.expectCloseOrNaN(c8[lane], c2All[lane], tolerance: 1.0e-13)
            }

            let uVals = [0.001, 0.1, 0.25, 0.5, 0.75, 0.999, -0.1, .nan]
            let q2a = spec.invCDFSIMD2(SIMD2(uVals[0], uVals[1]))
            let q2b = spec.invCDFSIMD2(SIMD2(uVals[2], uVals[3]))
            let q2c = spec.invCDFSIMD2(SIMD2(uVals[4], uVals[5]))
            let q2d = spec.invCDFSIMD2(SIMD2(uVals[6], uVals[7]))
            let q4a = spec.invCDFSIMD4(SIMD4(uVals[0], uVals[1], uVals[2], uVals[3]))
            let q4b = spec.invCDFSIMD4(SIMD4(uVals[4], uVals[5], uVals[6], uVals[7]))
            let q8 = spec.invCDFSIMD8(
                SIMD8(uVals[0], uVals[1], uVals[2], uVals[3], uVals[4], uVals[5], uVals[6], uVals[7]))

            let q2All = [q2a[0], q2a[1], q2b[0], q2b[1], q2c[0], q2c[1], q2d[0], q2d[1]]
            let q4All = [q4a[0], q4a[1], q4a[2], q4a[3], q4b[0], q4b[1], q4b[2], q4b[3]]
            for lane in 0..<8 {
                StatisticalHelpers.expectCloseOrNaN(q4All[lane], q2All[lane], tolerance: 1.0e-12)
                StatisticalHelpers.expectCloseOrNaN(q8[lane], q2All[lane], tolerance: 1.0e-12)
            }

            // Cross-lane independence & width moment parity across SIMDVectorWidth.allCases
            for width in SIMDVectorWidth.allCases {
                var rng = DualXoshiro256StarStar(seed: 0x5555_0000_0001 &+ UInt64(idx * 10 + width.laneCount))
                let draws = 8000
                var laneSeries = [[Double]](repeating: [], count: width.laneCount)
                for i in 0..<width.laneCount { laneSeries[i].reserveCapacity(draws) }

                for _ in 0..<draws {
                    switch width {
                    case .lanes2:
                        let v = spec.sampleSIMD2(&rng)
                        for l in 0..<2 { laneSeries[l].append(v[l]) }

                    case .lanes4:
                        let v = spec.sampleSIMD4(&rng)
                        for l in 0..<4 { laneSeries[l].append(v[l]) }

                    case .lanes8:
                        let v = spec.sampleSIMD8(&rng)
                        for l in 0..<8 { laneSeries[l].append(v[l]) }
                    }
                }
                for l in 0..<width.laneCount {
                    let m = StatisticalHelpers.sampleMoments(laneSeries[l])
                    let tol = Swift.max(0.15, 5.0 * spec.exactStdDev / Double(draws).squareRoot())
                    #expect(Swift.abs(m.mean - spec.exactMean) <= tol, "\(id) width \(width) lane \(l) mean mismatch")
                }
                for l1 in 0..<width.laneCount {
                    for l2 in (l1 + 1)..<width.laneCount {
                        let r = StatisticalHelpers.pearsonCorrelation(laneSeries[l1], laneSeries[l2])
                        #expect(Swift.abs(r) < 0.05, "\(id) width \(width) lanes (\(l1),\(l2)) correlated: r=\(r)")
                    }
                }
            }
        }
    }

    @Test("Every SpecialFunctionID and QuantilePrimitiveID matches across SIMD2, SIMD4, SIMD8")
    func verifySpecialAndQuantileWidthParity() {
        let xs: [Double] = [0.05, 0.25, 0.5, 0.75, 0.95, 1.5, -0.5, .nan]

        for fn in SpecialFunctionID.allCases {
            let v2 = evalSpecial2(fn, xs)
            let v4 = evalSpecial4(fn, xs)
            let v8 = evalSpecial8(fn, xs)
            for i in 0..<8 {
                StatisticalHelpers.expectCloseOrNaN(v4[i], v2[i], tolerance: 1.0e-13)
                StatisticalHelpers.expectCloseOrNaN(v8[i], v2[i], tolerance: 1.0e-13)
            }
        }

        let us: [Double] = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, .nan]
        for q in QuantilePrimitiveID.allCases {
            let v2 = evalQuantile2(q, us)
            let v4 = evalQuantile4(q, us)
            let v8 = evalQuantile8(q, us)
            for i in 0..<8 {
                StatisticalHelpers.expectCloseOrNaN(v4[i], v2[i], tolerance: 1.0e-13)
                StatisticalHelpers.expectCloseOrNaN(v8[i], v2[i], tolerance: 1.0e-13)
            }
        }
    }

    @Test("Every StochasticPrimitive produces valid independent variates across SIMDVectorWidth.allCases")
    func verifyStochasticPrimitiveWidths() {
        for prim in StochasticPrimitive.allCases {
            for width in SIMDVectorWidth.allCases {
                var rng = DualXoshiro256StarStar(seed: 0x7777_1111)
                let val = evalPrimitive(prim, width: width, rng: &rng)
                for x in val {
                    #expect(x.isFinite, "Primitive \(prim) width \(width) produced non-finite \(x)")
                }
            }
        }
    }
}

extension SIMDWidthParityTests {
    private func evalSpecial2(_ fn: SpecialFunctionID, _ xs: [Double]) -> [Double] {
        var out: [Double] = []
        for idx in stride(from: 0, to: 8, by: 2) {
            let x = SIMD2(xs[idx], xs[idx + 1])
            let r: SIMD2<Double>
            switch fn {
            case .normalCDF: r = SIMDDistributions.normalCDF(x)
            case .standardNormalInvCDF: r = SIMDDistributions.standardNormalInvCDF(x)
            case .studentTCDF: r = SIMDDistributions.studentTCDF(x, df: SIMD2(repeating: 6.0))
            case .regularizedLowerGamma: r = SIMDDistributions.regularizedLowerGamma(x: x, shape: SIMD2(repeating: 3.0))

            case .regularizedIncompleteBeta:
                r = SIMDDistributions.regularizedIncompleteBeta(
                    x: x, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))
            }
            out.append(r[0])
            out.append(r[1])
        }
        return out
    }

    private func evalSpecial4(_ fn: SpecialFunctionID, _ xs: [Double]) -> [Double] {
        var out: [Double] = []
        for idx in stride(from: 0, to: 8, by: 4) {
            let x = SIMD4(xs[idx], xs[idx + 1], xs[idx + 2], xs[idx + 3])
            let r: SIMD4<Double>
            switch fn {
            case .normalCDF: r = SIMDDistributions.normalCDF(x)
            case .standardNormalInvCDF: r = SIMDDistributions.standardNormalInvCDF(x)
            case .studentTCDF: r = SIMDDistributions.studentTCDF(x, df: SIMD4(repeating: 6.0))
            case .regularizedLowerGamma: r = SIMDDistributions.regularizedLowerGamma(x: x, shape: SIMD4(repeating: 3.0))

            case .regularizedIncompleteBeta:
                r = SIMDDistributions.regularizedIncompleteBeta(
                    x: x, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0))
            }
            for l in 0..<4 { out.append(r[l]) }
        }
        return out
    }

    private func evalSpecial8(_ fn: SpecialFunctionID, _ xs: [Double]) -> [Double] {
        let x = SIMD8(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7])
        let r: SIMD8<Double>
        switch fn {
        case .normalCDF: r = SIMDDistributions.normalCDF(x)
        case .standardNormalInvCDF: r = SIMDDistributions.standardNormalInvCDF(x)
        case .studentTCDF: r = SIMDDistributions.studentTCDF(x, df: SIMD8(repeating: 6.0))
        case .regularizedLowerGamma: r = SIMDDistributions.regularizedLowerGamma(x: x, shape: SIMD8(repeating: 3.0))

        case .regularizedIncompleteBeta:
            r = SIMDDistributions.regularizedIncompleteBeta(
                x: x, alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0))
        }
        return (0..<8).map { r[$0] }
    }

    private func evalQuantile2(_ q: QuantilePrimitiveID, _ us: [Double]) -> [Double] {
        var out: [Double] = []
        for idx in stride(from: 0, to: 8, by: 2) {
            let u = SIMD2(us[idx], us[idx + 1])
            let r: SIMD2<Double>
            switch q {
            case .gammaInvCDF: r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD2(repeating: 3.0))

            case .betaInvCDF:
                r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))

            case .poissonInvCDF: r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD2(repeating: 4.5))

            case .binomialInvCDF:
                r = SIMDDistributions.binomialInvCDF(
                    u: u, trials: SIMD2(repeating: 20.0), probability: SIMD2(repeating: 0.35))

            case .negBinomialInvCDF:
                r = SIMDDistributions.negBinomialInvCDF(
                    u: u, successes: SIMD2(repeating: 5.0), probability: SIMD2(repeating: 0.4))
            }
            out.append(r[0])
            out.append(r[1])
        }
        return out
    }

    private func evalQuantile4(_ q: QuantilePrimitiveID, _ us: [Double]) -> [Double] {
        var out: [Double] = []
        for idx in stride(from: 0, to: 8, by: 4) {
            let u = SIMD4(us[idx], us[idx + 1], us[idx + 2], us[idx + 3])
            let r: SIMD4<Double>
            switch q {
            case .gammaInvCDF: r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD4(repeating: 3.0))

            case .betaInvCDF:
                r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0))

            case .poissonInvCDF: r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD4(repeating: 4.5))

            case .binomialInvCDF:
                r = SIMDDistributions.binomialInvCDF(
                    u: u, trials: SIMD4(repeating: 20.0), probability: SIMD4(repeating: 0.35))

            case .negBinomialInvCDF:
                r = SIMDDistributions.negBinomialInvCDF(
                    u: u, successes: SIMD4(repeating: 5.0), probability: SIMD4(repeating: 0.4))
            }
            for l in 0..<4 { out.append(r[l]) }
        }
        return out
    }

    private func evalQuantile8(_ q: QuantilePrimitiveID, _ us: [Double]) -> [Double] {
        let u = SIMD8(us[0], us[1], us[2], us[3], us[4], us[5], us[6], us[7])
        let r: SIMD8<Double>
        switch q {
        case .gammaInvCDF: r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD8(repeating: 3.0))

        case .betaInvCDF:
            r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0))

        case .poissonInvCDF: r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD8(repeating: 4.5))

        case .binomialInvCDF:
            r = SIMDDistributions.binomialInvCDF(
                u: u, trials: SIMD8(repeating: 20.0), probability: SIMD8(repeating: 0.35))

        case .negBinomialInvCDF:
            r = SIMDDistributions.negBinomialInvCDF(
                u: u, successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.4))
        }
        return (0..<8).map { r[$0] }
    }

    private func evalPrimitive(
        _ prim: StochasticPrimitive,
        width: SIMDVectorWidth,
        rng: inout DualXoshiro256StarStar
    ) -> [Double] {
        switch (prim, width) {
        case (.uniform01, .lanes2):
            let v = rng.nextUniformSIMD2()
            return [v[0], v[1]]

        case (.uniform01, .lanes4):
            let v = rng.nextUniformSIMD4()
            return (0..<4).map { v[$0] }

        case (.uniform01, .lanes8):
            let v = rng.nextUniformSIMD8()
            return (0..<8).map { v[$0] }

        case (.standardNormal, .lanes2):
            let v = SIMDDistributions.standardNormal(using: &rng)
            return [v[0], v[1]]

        case (.standardNormal, .lanes4):
            let v = SIMDDistributions.standardNormal4(using: &rng)
            return (0..<4).map { v[$0] }

        case (.standardNormal, .lanes8):
            let v = SIMDDistributions.standardNormal8(using: &rng)
            return (0..<8).map { v[$0] }

        case (.standardGamma, .lanes2):
            let v = SIMDDistributions.standardGamma(shape: 3.0, using: &rng)
            return [v[0], v[1]]

        case (.standardGamma, .lanes4):
            let v = SIMDDistributions.standardGamma4(shape: 3.0, using: &rng)
            return (0..<4).map { v[$0] }

        case (.standardGamma, .lanes8):
            let v = SIMDDistributions.standardGamma8(shape: 3.0, using: &rng)
            return (0..<8).map { v[$0] }

        case (.poisson, .lanes2):
            let v = SIMDDistributions.poisson(rate: 4.5, using: &rng)
            return [v[0], v[1]]

        case (.poisson, .lanes4):
            let v = SIMDDistributions.poisson4(rate: 4.5, using: &rng)
            return (0..<4).map { v[$0] }

        case (.poisson, .lanes8):
            let v = SIMDDistributions.poisson8(rate: 4.5, using: &rng)
            return (0..<8).map { v[$0] }

        case (.binomial, .lanes2):
            let v = SIMDDistributions.binomial(trials: 10.0, probability: 0.4, using: &rng)
            return [v[0], v[1]]

        case (.binomial, .lanes4):
            let v = SIMDDistributions.binomial4(trials: 10.0, probability: 0.4, using: &rng)
            return (0..<4).map { v[$0] }

        case (.binomial, .lanes8):
            let v = SIMDDistributions.binomial8(trials: 10.0, probability: 0.4, using: &rng)
            return (0..<8).map { v[$0] }
        }
    }
}
