import SwiftSIMDDistributions
import Testing

@Suite("Layer 6: Exhaustive Pairwise & Multivariate Copula Correlation Tests")
struct CopulaCorrelationTests {
    @Test("Exhaustive pairwise correlation matrix across all scalar DistributionIDs and CopulaKind.allCases")
    func verifyExhaustivePairwiseCopulaMatrix() {
        let dists = DistributionID.scalarCorrelatableCases
        let rhos: [Double] = [-1.0, -0.8, -0.3, 0.0, 0.3, 0.8, 1.0]
        let n = 4000
        let batches = n / 8

        for copulaKind in CopulaKind.allCases {
            let copulaSpec: CopulaSpec =
                switch copulaKind {
                case .gaussian: .gaussian
                case .studentT: .studentT(df: 5.0)
                }

            for i in dists.indices {
                for j in i..<dists.count {
                    let idA = dists[i]
                    let idB = dists[j]
                    let specA = DistributionTestCatalog.spec(for: idA)
                    let specB = DistributionTestCatalog.spec(for: idB)

                    for rho in rhos {
                        var b = SIMD8DistributionBackend(
                            rng: DualXoshiro256StarStar(seed: 0xCAFE_0001 &+ UInt64(i * 31 + j)))
                        var xs: [Double] = []
                        var ys: [Double] = []
                        xs.reserveCapacity(n)
                        ys.reserveCapacity(n)

                        var u0s: [Double] = []
                        var u1s: [Double] = []
                        u0s.reserveCapacity(n)
                        u1s.reserveCapacity(n)

                        for _ in 0..<batches {
                            let (u0, u1) = CopulaRecipes.bivariateUniforms(
                                rho: rho, kind: .spearman, copula: copulaSpec, using: &b)
                            let vx = DistributionTestCatalog.invCDFGeneric(
                                id: idA, u: u0, using: SIMD8DistributionBackend.self)
                            let vy = DistributionTestCatalog.invCDFGeneric(
                                id: idB, u: u1, using: SIMD8DistributionBackend.self)
                            for lane in 0..<8 {
                                u0s.append(u0[lane])
                                u1s.append(u1[lane])
                                xs.append(vx[lane])
                                ys.append(vy[lane])
                            }
                        }

                        // Marginals preserved
                        let mA = StatisticalHelpers.sampleMoments(xs)
                        let mB = StatisticalHelpers.sampleMoments(ys)
                        #expect(
                            Swift.abs(mA.mean - specA.exactMean)
                                <= Swift.max(0.2, 6.0 * specA.exactStdDev / Double(n).squareRoot()))
                        #expect(
                            Swift.abs(mB.mean - specB.exactMean)
                                <= Swift.max(0.2, 6.0 * specB.exactStdDev / Double(n).squareRoot()))

                        // Rank correlation check
                        let copulaRho = StatisticalHelpers.spearmanCorrelation(u0s, u1s)
                        let empRho = StatisticalHelpers.spearmanCorrelation(xs, ys)
                        if rho == 1.0 || rho == -1.0 {
                            #expect(
                                Swift.abs(copulaRho - rho) <= 0.005,
                                "\(copulaKind) copula uniform (\(idA),\(idB)) rho=\(rho) got \(copulaRho)")
                            for a in stride(from: 0, to: 512, by: 2) {
                                let prod = (xs[a] - xs[a + 1]) * (ys[a] - ys[a + 1])
                                #expect(
                                    rho > 0 ? prod >= 0.0 : prod <= 0.0,
                                    "\(copulaKind) (\(idA),\(idB)) inversion at rho=\(rho)")
                            }
                        } else {
                            #expect(
                                Swift.abs(copulaRho - rho) <= 0.08,
                                "\(copulaKind) copula uniform (\(idA),\(idB)) rho=\(rho) got \(copulaRho)")
                            let isTiedDiscrete = idA.isDiscrete || idB.isDiscrete
                            if !isTiedDiscrete {
                                #expect(
                                    Swift.abs(empRho - rho) <= 0.08,
                                    "\(copulaKind) (\(idA),\(idB)) rho=\(rho) got \(empRho)")
                            } else if Swift.abs(rho) >= 0.3 {
                                #expect(
                                    rho > 0 ? empRho > 0.08 : empRho < -0.08,
                                    "\(copulaKind) discrete (\(idA),\(idB)) rho=\(rho) wrong sign/mag: \(empRho)")
                            }
                        }
                    }
                }
            }
        }
    }

    @Test("Student-t copula exhibits strong joint upper/lower tail dependence exceeding Gaussian copula")
    func verifyStudentTTailDependence() {
        let n = 80_000
        let batches = n / 8
        let rho = 0.5
        let q = 0.01

        var gaussLower = 0
        var gaussUpper = 0
        var tLower = 0
        var tUpper = 0

        var bg = SIMD8DistributionBackend(rng: DualXoshiro256StarStar(seed: 0x1010_2020))
        var bt = SIMD8DistributionBackend(rng: DualXoshiro256StarStar(seed: 0x1010_2020))

        for _ in 0..<batches {
            let (gu0, gu1) = CopulaRecipes.bivariateUniforms(
                rho: rho, kind: .gaussian, copula: .gaussian, using: &bg)
            let (tu0, tu1) = CopulaRecipes.bivariateUniforms(
                rho: rho, kind: .gaussian, copula: .studentT(df: 3.0), using: &bt)
            for lane in 0..<8 {
                if gu0[lane] < q, gu1[lane] < q { gaussLower += 1 }
                if gu0[lane] > 1.0 - q, gu1[lane] > 1.0 - q { gaussUpper += 1 }
                if tu0[lane] < q, tu1[lane] < q { tLower += 1 }
                if tu0[lane] > 1.0 - q, tu1[lane] > 1.0 - q { tUpper += 1 }
            }
        }

        let gaussLamL = Double(gaussLower) / (Double(n) * q)
        let gaussLamU = Double(gaussUpper) / (Double(n) * q)
        let tLamL = Double(tLower) / (Double(n) * q)
        let tLamU = Double(tUpper) / (Double(n) * q)

        // Theoretical Student-t(df=3, rho=0.5) tail dependence lambda = 2 * t_4(-sqrt(4 * 0.5 / 1.5)) = ~0.273
        #expect(tLamL > 0.20 && tLamL < 0.36, "Student-t lower tail dependence \(tLamL) out of range")
        #expect(tLamU > 0.20 && tLamU < 0.36, "Student-t upper tail dependence \(tLamU) out of range")
        #expect(tLamL > gaussLamL + 0.10, "Student-t lower tail \(tLamL) must exceed Gaussian \(gaussLamL)")
        #expect(tLamU > gaussLamU + 0.10, "Student-t upper tail \(tLamU) must exceed Gaussian \(gaussLamU)")
    }

    @Test("3-variable and 4-variable correlation matrices work across both Gaussian and Student-t copulas")
    func verifyMultivariateCopulas() {
        let raw4: [[Double]] = [
            [1.0, 0.7, -0.4, 0.2],
            [0.7, 1.0, -0.2, 0.5],
            [-0.4, -0.2, 1.0, -0.3],
            [0.2, 0.5, -0.3, 1.0]
        ]
        let chol = CopulaLinearAlgebra.cholesky(rawRows: raw4, kind: .spearman)
        let n = 16_000
        let batches = n / 8

        for copulaKind in CopulaKind.allCases {
            let copula: CopulaSpec = copulaKind == .gaussian ? .gaussian : .studentT(df: 6.0)
            var rng = DualXoshiro256StarStar(seed: 0x4444_8888)
            var cols = [[Double]](repeating: [], count: 4)
            for i in 0..<4 { cols[i].reserveCapacity(n) }

            for _ in 0..<batches {
                let u = SIMDDistributions.correlatedUniforms8(choleskyRows: chol, copula: copula, using: &rng)
                let x0 = SIMDDistributions.pertInvCDF(
                    u: u[0], min: SIMD8(repeating: 1.0), mode: SIMD8(repeating: 3.0), max: SIMD8(repeating: 7.0))
                let x1 = SIMDDistributions.logNormalInvCDF(
                    u: u[1], mu: SIMD8(repeating: 0.0), sigma: SIMD8(repeating: 0.5))
                let x2 = SIMDDistributions.poissonInvCDF(u: u[2], rate: SIMD8(repeating: 6.0))
                let x3 = SIMDDistributions.gammaInvCDF(
                    u: u[3], shape: SIMD8(repeating: 3.0), scale: SIMD8(repeating: 2.0))
                for lane in 0..<8 {
                    cols[0].append(x0[lane])
                    cols[1].append(x1[lane])
                    cols[2].append(x2[lane])
                    cols[3].append(x3[lane])
                }
            }

            for r in 0..<4 {
                for c in (r + 1)..<4 {
                    let emp = StatisticalHelpers.spearmanCorrelation(cols[r], cols[c])
                    #expect(
                        Swift.abs(emp - raw4[r][c]) <= 0.05,
                        "\(copulaKind) 4D pair (\(r),\(c)) expected \(raw4[r][c]), got \(emp)")
                }
            }
        }
    }
}
