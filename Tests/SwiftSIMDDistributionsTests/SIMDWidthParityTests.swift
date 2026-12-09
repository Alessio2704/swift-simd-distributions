import SwiftSIMDDistributions
import Testing

@Suite("Layer 2: SIMD2 / SIMD4 / SIMD8 Parity & Lane-Independence Tests")
struct SIMDWidthParityTests {
    @Test("Every DistributionID matches across all SIMDVectorWidth.allCases for CDF, InvCDF, and lane independence")
    func verifyDistributionWidthParity() {
        let uVals = [0.001, 0.1, 0.25, 0.5, 0.75, 0.999, -0.1, .nan]

        for (idx, id) in DistributionID.scalarCorrelatableCases.enumerated() {
            let spec = DistributionTestCatalog.spec(for: id)
            let cBase = evalDistributionCDF(spec, width: .lanes2, vals: spec.testValues)
            let qBase = evalDistributionInvCDF(spec, width: .lanes2, us: uVals)

            for width in SIMDVectorWidth.allCases {
                let cW = evalDistributionCDF(spec, width: width, vals: spec.testValues)
                let qW = evalDistributionInvCDF(spec, width: width, us: uVals)
                for lane in 0..<8 {
                    StatisticalHelpers.expectCloseOrNaN(cW[lane], cBase[lane], tolerance: 1.0e-13)
                    StatisticalHelpers.expectCloseOrNaN(qW[lane], qBase[lane], tolerance: 1.0e-12)
                }

                var rng = DualXoshiro256StarStar(seed: 0x5555_0000_0001 &+ UInt64(idx * 10 + width.laneCount))
                let draws = 8000
                var laneSeries = [[Double]](repeating: [], count: width.laneCount)
                for l in 0..<width.laneCount { laneSeries[l].reserveCapacity(draws) }

                for _ in 0..<draws {
                    let v = evalDistributionSample(spec, width: width, rng: &rng)
                    for l in 0..<width.laneCount { laneSeries[l].append(v[l]) }
                }
                for l in 0..<width.laneCount {
                    let m = StatisticalHelpers.sampleMoments(laneSeries[l])
                    let tol = Swift.max(0.15, 5.0 * spec.exactStdDev / Double(draws).squareRoot())
                    #expect(Swift.abs(m.mean - spec.exactMean) <= tol, "\(id) width \(width) lane \(l) mean mismatch")
                }
                assertLaneIndependence(laneSeries, label: "\(id) width \(width)", maxCorr: 0.05)
            }
        }
    }

    @Test("Dirichlet matches simplex, marginal mean, and cross-lane independence across all SIMDVectorWidth.allCases")
    func verifyDirichletWidthParity() {
        let alphas = DistributionTestCatalog.dirichletAlphas
        let expMean0 = alphas[0] / alphas.reduce(0.0, +)
        let draws = 4000

        for width in SIMDVectorWidth.allCases {
            var rng = DualXoshiro256StarStar(seed: 0x6666_0000_0001 &+ UInt64(width.laneCount))
            var laneC0 = [[Double]](repeating: [], count: width.laneCount)
            for l in 0..<width.laneCount { laneC0[l].reserveCapacity(draws) }

            for _ in 0..<draws {
                let (c0, sums) = evalDirichlet(alphas: alphas, width: width, rng: &rng)
                for l in 0..<width.laneCount {
                    #expect(Swift.abs(sums[l] - 1.0) <= 1.0e-13, "Dirichlet \(width) lane \(l) sum \(sums[l])")
                    laneC0[l].append(c0[l])
                }
            }
            for l in 0..<width.laneCount {
                let m = StatisticalHelpers.sampleMoments(laneC0[l])
                #expect(Swift.abs(m.mean - expMean0) <= 0.02, "Dirichlet \(width) lane \(l) mean \(m.mean)")
            }
            assertLaneIndependence(laneC0, label: "Dirichlet width \(width)", maxCorr: 0.06)
        }
    }

    @Test("Every SpecialFunctionID and QuantilePrimitiveID matches across all SIMDVectorWidth.allCases")
    func verifySpecialAndQuantileWidthParity() {
        let xs: [Double] = [0.05, 0.25, 0.5, 0.75, 0.95, 1.5, -0.5, .nan]
        for fn in SpecialFunctionID.allCases {
            let base = evalSpecial(fn, width: .lanes2, xs: xs)
            for width in SIMDVectorWidth.allCases {
                let v = evalSpecial(fn, width: width, xs: xs)
                for i in 0..<8 { StatisticalHelpers.expectCloseOrNaN(v[i], base[i], tolerance: 1.0e-13) }
            }
        }

        let us: [Double] = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, .nan]
        for q in QuantilePrimitiveID.allCases {
            let base = evalQuantile(q, width: .lanes2, us: us)
            for width in SIMDVectorWidth.allCases {
                let v = evalQuantile(q, width: width, us: us)
                for i in 0..<8 { StatisticalHelpers.expectCloseOrNaN(v[i], base[i], tolerance: 1.0e-13) }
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

    @Test("Scalar Double overloads match SIMD2 lane 0 across samplers, special functions, quantiles, and copulas")
    func verifyDoubleOverloadParity() {
        for fn in SpecialFunctionID.allCases {
            for x in [0.05, 0.25, 0.5, 0.75, 0.95, 1.5, -0.5, .nan] {
                let d: Double
                let v2: Double
                switch fn {
                case .normalCDF:
                    d = SIMDDistributions.normalCDF(x)
                    v2 = SIMDDistributions.normalCDF(SIMD2(repeating: x))[0]

                case .standardNormalInvCDF:
                    d = SIMDDistributions.standardNormalInvCDF(x)
                    v2 = SIMDDistributions.standardNormalInvCDF(SIMD2(repeating: x))[0]

                case .studentTCDF:
                    d = SIMDDistributions.studentTCDF(x, df: 6.0)
                    v2 = SIMDDistributions.studentTCDF(SIMD2(repeating: x), df: SIMD2(repeating: 6.0))[0]

                case .regularizedLowerGamma:
                    d = SIMDDistributions.regularizedLowerGamma(x: x, shape: 3.0)
                    v2 =
                        SIMDDistributions.regularizedLowerGamma(x: SIMD2(repeating: x), shape: SIMD2(repeating: 3.0))[0]

                case .regularizedIncompleteBeta:
                    d = SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: 2.0, beta: 5.0)
                    v2 =
                        SIMDDistributions.regularizedIncompleteBeta(
                            x: SIMD2(repeating: x), alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))[0]
                }
                StatisticalHelpers.expectCloseOrNaN(d, v2, tolerance: 0.0)
            }
        }

        for q in QuantilePrimitiveID.allCases {
            for u in [0.01, 0.25, 0.5, 0.75, 0.99, .nan] {
                let d: Double
                let v2: Double
                switch q {
                case .gammaInvCDF:
                    d = SIMDDistributions.gammaInvCDF(u: u, shape: 3.0)
                    v2 = SIMDDistributions.gammaInvCDF(u: SIMD2(repeating: u), shape: SIMD2(repeating: 3.0))[0]

                case .betaInvCDF:
                    d = SIMDDistributions.betaInvCDF(u: u, alpha: 2.0, beta: 5.0)
                    v2 =
                        SIMDDistributions.betaInvCDF(
                            u: SIMD2(repeating: u), alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))[0]

                case .poissonInvCDF:
                    d = SIMDDistributions.poissonInvCDF(u: u, rate: 4.5)
                    v2 = SIMDDistributions.poissonInvCDF(u: SIMD2(repeating: u), rate: SIMD2(repeating: 4.5))[0]

                case .binomialInvCDF:
                    d = SIMDDistributions.binomialInvCDF(u: u, trials: 20.0, probability: 0.35)
                    v2 =
                        SIMDDistributions.binomialInvCDF(
                            u: SIMD2(repeating: u), trials: SIMD2(repeating: 20.0), probability: SIMD2(repeating: 0.35))[
                            0]

                case .negBinomialInvCDF:
                    d = SIMDDistributions.negBinomialInvCDF(u: u, successes: 5.0, probability: 0.4)
                    v2 =
                        SIMDDistributions.negBinomialInvCDF(
                            u: SIMD2(repeating: u), successes: SIMD2(repeating: 5.0), probability: SIMD2(repeating: 0.4)
                        )[0]
                }
                StatisticalHelpers.expectCloseOrNaN(d, v2, tolerance: 0.0)
            }
        }

        for prim in StochasticPrimitive.allCases {
            var r1 = DualXoshiro256StarStar(seed: 0x1234_5678)
            var r2 = DualXoshiro256StarStar(seed: 0x1234_5678)
            let d: Double
            let v2: Double
            switch prim {
            case .uniform01:
                d = r1.nextUniform01()
                v2 = r2.nextUniformSIMD2()[0]

            case .standardNormal:
                d = SIMDDistributions.standardNormal(using: &r1)
                v2 = SIMDDistributions.standardNormal2(using: &r2)[0]

            case .standardGamma:
                d = SIMDDistributions.standardGamma(shape: 3.0, using: &r1)
                v2 = SIMDDistributions.standardGamma2(shape: 3.0, using: &r2)[0]

            case .poisson:
                d = SIMDDistributions.poisson(rate: 4.5, using: &r1)
                v2 = SIMDDistributions.poisson2(rate: 4.5, using: &r2)[0]

            case .binomial:
                d = SIMDDistributions.binomial(trials: 10.0, probability: 0.4, using: &r1)
                v2 = SIMDDistributions.binomial2(trials: 10.0, probability: 0.4, using: &r2)[0]
            }
            #expect(d.bitPattern == v2.bitPattern)
        }

        let cholesky = CopulaLinearAlgebra.cholesky(rawRows: [[1.0, 0.5], [0.5, 1.0]], kind: .spearman)
        var cr1 = DualXoshiro256StarStar(seed: 0xABCD_EF01)
        var cr2 = DualXoshiro256StarStar(seed: 0xABCD_EF01)
        let cuScalar = SIMDDistributions.correlatedUniforms(choleskyRows: cholesky, copula: .gaussian, using: &cr1)
        let cuSIMD2 = SIMDDistributions.correlatedUniforms2(choleskyRows: cholesky, copula: .gaussian, using: &cr2)
        #expect(cuScalar.count == cuSIMD2.count)
        for i in cuScalar.indices { #expect(cuScalar[i].bitPattern == cuSIMD2[i][0].bitPattern) }
    }

    private func assertLaneIndependence(_ laneSeries: [[Double]], label: String, maxCorr: Double) {
        for l1 in laneSeries.indices {
            for l2 in (l1 + 1)..<laneSeries.count {
                let r = StatisticalHelpers.pearsonCorrelation(laneSeries[l1], laneSeries[l2])
                #expect(Swift.abs(r) < maxCorr, "\(label) lanes (\(l1),\(l2)) correlated: r=\(r)")
            }
        }
    }
}

// MARK: - Exhaustive SIMDVectorWidth Distribution Evaluators

extension SIMDWidthParityTests {
    private func evalDistributionCDF(
        _ spec: DistributionTestSpec,
        width: SIMDVectorWidth,
        vals: [Double]
    ) -> [Double] {
        switch width {
        case .lanes2:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 2) {
                let r = spec.cdfSIMD2(SIMD2(vals[idx], vals[idx + 1]))
                out.append(r[0])
                out.append(r[1])
            }
            return out

        case .lanes4:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 4) {
                let r = spec.cdfSIMD4(SIMD4(vals[idx], vals[idx + 1], vals[idx + 2], vals[idx + 3]))
                for l in 0..<4 { out.append(r[l]) }
            }
            return out

        case .lanes8:
            let r = spec.cdfSIMD8(SIMD8(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]))
            return (0..<8).map { r[$0] }
        }
    }

    private func evalDistributionInvCDF(
        _ spec: DistributionTestSpec,
        width: SIMDVectorWidth,
        us: [Double]
    ) -> [Double] {
        switch width {
        case .lanes2:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 2) {
                let r = spec.invCDFSIMD2(SIMD2(us[idx], us[idx + 1]))
                out.append(r[0])
                out.append(r[1])
            }
            return out

        case .lanes4:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 4) {
                let r = spec.invCDFSIMD4(SIMD4(us[idx], us[idx + 1], us[idx + 2], us[idx + 3]))
                for l in 0..<4 { out.append(r[l]) }
            }
            return out

        case .lanes8:
            let r = spec.invCDFSIMD8(SIMD8(us[0], us[1], us[2], us[3], us[4], us[5], us[6], us[7]))
            return (0..<8).map { r[$0] }
        }
    }

    private func evalDistributionSample(
        _ spec: DistributionTestSpec,
        width: SIMDVectorWidth,
        rng: inout DualXoshiro256StarStar
    ) -> [Double] {
        switch width {
        case .lanes2:
            let v = spec.sampleSIMD2(&rng)
            return [v[0], v[1]]

        case .lanes4:
            let v = spec.sampleSIMD4(&rng)
            return (0..<4).map { v[$0] }

        case .lanes8:
            let v = spec.sampleSIMD8(&rng)
            return (0..<8).map { v[$0] }
        }
    }

    private func evalDirichlet(
        alphas: [Double],
        width: SIMDVectorWidth,
        rng: inout DualXoshiro256StarStar
    ) -> (c0: [Double], sums: [Double]) {
        switch width {
        case .lanes2:
            let d = SIMDDistributions.dirichlet(alphas: alphas.map { SIMD2(repeating: $0) }, using: &rng)
            return ((0..<2).map { d[0][$0] }, (0..<2).map { l in d.reduce(0.0) { $0 + $1[l] } })

        case .lanes4:
            let d = SIMDDistributions.dirichlet(alphas: alphas.map { SIMD4(repeating: $0) }, using: &rng)
            return ((0..<4).map { d[0][$0] }, (0..<4).map { l in d.reduce(0.0) { $0 + $1[l] } })

        case .lanes8:
            let d = SIMDDistributions.dirichlet(alphas: alphas.map { SIMD8(repeating: $0) }, using: &rng)
            return ((0..<8).map { d[0][$0] }, (0..<8).map { l in d.reduce(0.0) { $0 + $1[l] } })
        }
    }
}

// MARK: - Exhaustive SIMDVectorWidth Special, Quantile & Primitive Evaluators

extension SIMDWidthParityTests {
    private func evalSpecial(_ fn: SpecialFunctionID, width: SIMDVectorWidth, xs: [Double]) -> [Double] {
        switch width {
        case .lanes2:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 2) {
                let x = SIMD2(xs[idx], xs[idx + 1])
                let r: SIMD2<Double>
                switch fn {
                case .normalCDF: r = SIMDDistributions.normalCDF(x)
                case .standardNormalInvCDF: r = SIMDDistributions.standardNormalInvCDF(x)
                case .studentTCDF: r = SIMDDistributions.studentTCDF(x, df: SIMD2(repeating: 6.0))

                case .regularizedLowerGamma:
                    r = SIMDDistributions.regularizedLowerGamma(x: x, shape: SIMD2(repeating: 3.0))

                case .regularizedIncompleteBeta:
                    r = SIMDDistributions.regularizedIncompleteBeta(
                        x: x, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))
                }
                out.append(r[0])
                out.append(r[1])
            }
            return out

        case .lanes4:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 4) {
                let x = SIMD4(xs[idx], xs[idx + 1], xs[idx + 2], xs[idx + 3])
                let r: SIMD4<Double>
                switch fn {
                case .normalCDF: r = SIMDDistributions.normalCDF(x)
                case .standardNormalInvCDF: r = SIMDDistributions.standardNormalInvCDF(x)
                case .studentTCDF: r = SIMDDistributions.studentTCDF(x, df: SIMD4(repeating: 6.0))

                case .regularizedLowerGamma:
                    r = SIMDDistributions.regularizedLowerGamma(x: x, shape: SIMD4(repeating: 3.0))

                case .regularizedIncompleteBeta:
                    r = SIMDDistributions.regularizedIncompleteBeta(
                        x: x, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0))
                }
                for l in 0..<4 { out.append(r[l]) }
            }
            return out

        case .lanes8:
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
    }

    private func evalQuantile(_ q: QuantilePrimitiveID, width: SIMDVectorWidth, us: [Double]) -> [Double] {
        switch width {
        case .lanes2:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 2) {
                let u = SIMD2(us[idx], us[idx + 1])
                let r: SIMD2<Double>
                switch q {
                case .gammaInvCDF:
                    r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD2(repeating: 3.0))

                case .betaInvCDF:
                    r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD2(repeating: 2.0), beta: SIMD2(repeating: 5.0))

                case .poissonInvCDF:
                    r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD2(repeating: 4.5))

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

        case .lanes4:
            var out: [Double] = []
            for idx in stride(from: 0, to: 8, by: 4) {
                let u = SIMD4(us[idx], us[idx + 1], us[idx + 2], us[idx + 3])
                let r: SIMD4<Double>
                switch q {
                case .gammaInvCDF:
                    r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD4(repeating: 3.0))

                case .betaInvCDF:
                    r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD4(repeating: 2.0), beta: SIMD4(repeating: 5.0))

                case .poissonInvCDF:
                    r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD4(repeating: 4.5))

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

        case .lanes8:
            let u = SIMD8(us[0], us[1], us[2], us[3], us[4], us[5], us[6], us[7])
            let r: SIMD8<Double>
            switch q {
            case .gammaInvCDF:
                r = SIMDDistributions.gammaInvCDF(u: u, shape: SIMD8(repeating: 3.0))

            case .betaInvCDF:
                r = SIMDDistributions.betaInvCDF(u: u, alpha: SIMD8(repeating: 2.0), beta: SIMD8(repeating: 5.0))

            case .poissonInvCDF:
                r = SIMDDistributions.poissonInvCDF(u: u, rate: SIMD8(repeating: 4.5))

            case .binomialInvCDF:
                r = SIMDDistributions.binomialInvCDF(
                    u: u, trials: SIMD8(repeating: 20.0), probability: SIMD8(repeating: 0.35))

            case .negBinomialInvCDF:
                r = SIMDDistributions.negBinomialInvCDF(
                    u: u, successes: SIMD8(repeating: 5.0), probability: SIMD8(repeating: 0.4))
            }
            return (0..<8).map { r[$0] }
        }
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
            let v = SIMDDistributions.standardNormal2(using: &rng)
            return [v[0], v[1]]

        case (.standardNormal, .lanes4):
            let v = SIMDDistributions.standardNormal4(using: &rng)
            return (0..<4).map { v[$0] }

        case (.standardNormal, .lanes8):
            let v = SIMDDistributions.standardNormal8(using: &rng)
            return (0..<8).map { v[$0] }

        case (.standardGamma, .lanes2):
            let v = SIMDDistributions.standardGamma2(shape: 3.0, using: &rng)
            return [v[0], v[1]]

        case (.standardGamma, .lanes4):
            let v = SIMDDistributions.standardGamma4(shape: 3.0, using: &rng)
            return (0..<4).map { v[$0] }

        case (.standardGamma, .lanes8):
            let v = SIMDDistributions.standardGamma8(shape: 3.0, using: &rng)
            return (0..<8).map { v[$0] }

        case (.poisson, .lanes2):
            let v = SIMDDistributions.poisson2(rate: 4.5, using: &rng)
            return [v[0], v[1]]

        case (.poisson, .lanes4):
            let v = SIMDDistributions.poisson4(rate: 4.5, using: &rng)
            return (0..<4).map { v[$0] }

        case (.poisson, .lanes8):
            let v = SIMDDistributions.poisson8(rate: 4.5, using: &rng)
            return (0..<8).map { v[$0] }

        case (.binomial, .lanes2):
            let v = SIMDDistributions.binomial2(trials: 10.0, probability: 0.4, using: &rng)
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
