import SwiftSIMDDistributions
import Testing

@Suite("Layer 10: PRNG & Ziggurat Primitive Integrity Tests")
struct PRNGTests {
    @Test("Xoshiro256StarStar and DualXoshiro256StarStar determinism and zero-seed safety")
    func verifyDeterminismAndZeroSeed() {
        var r1 = Xoshiro256StarStar(seed: 12_345)
        var r2 = Xoshiro256StarStar(seed: 12_345)
        for _ in 0..<1000 {
            #expect(r1.nextUInt64() == r2.nextUInt64())
        }

        var d1 = DualXoshiro256StarStar(seed: 98_765)
        var d2 = DualXoshiro256StarStar(seed: 98_765)
        for _ in 0..<250 {
            #expect(d1.nextUniformSIMD2() == d2.nextUniformSIMD2())
            #expect(d1.nextUniformSIMD4() == d2.nextUniformSIMD4())
            #expect(d1.nextUniformSIMD8() == d2.nextUniformSIMD8())
            #expect(SIMDDistributions.standardNormal8(using: &d1) == SIMDDistributions.standardNormal8(using: &d2))
        }

        // Seed 0 must expand via splitmix64 into a non-degenerate uniform stream
        var zeroRng = Xoshiro256StarStar(seed: 0)
        var sum = 0.0
        var sumSq = 0.0
        let count = 20_000
        for _ in 0..<count {
            let u = zeroRng.nextUniform01()
            #expect(u >= 0.0 && u < 1.0 && u.isFinite)
            sum += u
            sumSq += u * u
        }
        let mean = sum / Double(count)
        let stdDev = (sumSq / Double(count) - mean * mean).squareRoot()
        #expect(Swift.abs(mean - 0.5) < 0.01)
        #expect(Swift.abs(stdDev - (1.0 / 12.0.squareRoot())) < 0.01)
    }

    @Test("jump() and longJump() produce disjoint, uncorrelated streams and DualXoshiro matches manual jump")
    func verifyJumpsAndStreamIndependence() {
        let seed: UInt64 = 0xDEAD_BEEF_CAFE_BABE
        var dualAuto = DualXoshiro256StarStar(seed: seed)
        let s0 = Xoshiro256StarStar(seed: seed)
        var s1 = s0
        s1.jump()
        var dualManual = DualXoshiro256StarStar(rng0: s0, rng1: s1)

        for _ in 0..<100 {
            #expect(dualAuto.nextUniformSIMD2() == dualManual.nextUniformSIMD2())
        }
        dualAuto.jump()
        dualManual.jump()
        for _ in 0..<100 {
            #expect(dualAuto.nextUniformSIMD4() == dualManual.nextUniformSIMD4())
        }

        var base = Xoshiro256StarStar(seed: 42)
        var jumped = base
        jumped.jump()
        var longJumped = base
        longJumped.longJump()

        var seen = Set<UInt64>()
        seen.reserveCapacity(30_000)
        for _ in 0..<10_000 {
            #expect(seen.insert(base.nextUInt64()).inserted)
            #expect(seen.insert(jumped.nextUInt64()).inserted)
            #expect(seen.insert(longJumped.nextUInt64()).inserted)
        }

        var uBase: [Double] = []
        var uJump: [Double] = []
        var uLong: [Double] = []
        uBase.reserveCapacity(40_000)
        uJump.reserveCapacity(40_000)
        uLong.reserveCapacity(40_000)
        for _ in 0..<40_000 {
            uBase.append(base.nextUniform01())
            uJump.append(jumped.nextUniform01())
            uLong.append(longJumped.nextUniform01())
        }
        #expect(Swift.abs(StatisticalHelpers.pearsonCorrelation(uBase, uJump)) < 0.02)
        #expect(Swift.abs(StatisticalHelpers.pearsonCorrelation(uBase, uLong)) < 0.02)
        #expect(Swift.abs(StatisticalHelpers.pearsonCorrelation(uJump, uLong)) < 0.02)
    }

    @Test("Uniform bit balance, lag-1 independence, and 10-bin Chi-squared uniformity")
    func verifyBitBalanceAndUniformity() {
        var rng = Xoshiro256StarStar(seed: 0x1357_9BDF_2468_ACE0)
        var bitCounts = [Int](repeating: 0, count: 64)
        var bins = [Int](repeating: 0, count: 10)
        let n = 100_000
        var prev = rng.nextUniform01()
        var xs: [Double] = []
        var ys: [Double] = []
        xs.reserveCapacity(n)
        ys.reserveCapacity(n)

        for _ in 0..<n {
            let w = rng.nextUInt64()
            for b in 0..<64 where (w & (UInt64(1) << b)) != 0 {
                bitCounts[b] += 1
            }
            let u = Double(w >> 11) * 0x1.0p-53
            #expect(u >= 0.0 && u < 1.0)
            bins[min(Int(u * 10.0), 9)] += 1
            xs.append(prev)
            ys.append(u)
            prev = u
        }

        for b in 0..<64 {
            let freq = Double(bitCounts[b]) / Double(n)
            #expect(Swift.abs(freq - 0.5) < 0.015, "Bit \(b) imbalance: \(freq)")
        }
        let expected = Double(n) / 10.0
        let chi2 = bins.reduce(0.0) { acc, obs in
            let d = Double(obs) - expected
            return acc + (d * d) / expected
        }
        #expect(chi2 < 28.0, "10-bin uniformity Chi2 too high: \(chi2)")
        #expect(Swift.abs(StatisticalHelpers.pearsonCorrelation(xs, ys)) < 0.015)

        var dual = DualXoshiro256StarStar(seed: 0x2468_ACE0_1357_9BDF)
        var evenLanes: [Double] = []
        var oddLanes: [Double] = []
        evenLanes.reserveCapacity(40_000)
        oddLanes.reserveCapacity(40_000)
        for _ in 0..<10_000 {
            let v = dual.nextUniformSIMD8()
            for pair in 0..<4 {
                evenLanes.append(v[pair * 2])
                oddLanes.append(v[pair * 2 + 1])
            }
        }
        #expect(Swift.abs(StatisticalHelpers.pearsonCorrelation(evenLanes, oddLanes)) < 0.015)
    }

    @Test("Ziggurat standardNormal8 exercises deep tail fallback accurately")
    func verifyZigguratTailFallback() {
        var rng = DualXoshiro256StarStar(seed: 0xFACE_B00C_0000_0001)
        let batches = 50_000
        let total = batches * 8
        var samples: [Double] = []
        samples.reserveCapacity(total)
        var tailHits = 0

        for _ in 0..<batches {
            let v = SIMDDistributions.standardNormal8(using: &rng)
            for lane in 0..<8 {
                let z = v[lane]
                #expect(z.isFinite)
                if Swift.abs(z) > 3.65 { tailHits += 1 }
                samples.append(z)
            }
        }

        // P(|Z| > 3.65) ≈ 2.62e-4 -> ~105 hits in 400_000 draws
        #expect(tailHits >= 50 && tailHits <= 200, "Unexpected Ziggurat tail hit count: \(tailHits)")
        let m = StatisticalHelpers.sampleMoments(samples)
        #expect(Swift.abs(m.mean) < 0.01)
        #expect(Swift.abs(m.stdDev - 1.0) < 0.01)
        #expect(Swift.abs(m.skewness) < 0.05)
        #expect(Swift.abs(m.excessKurtosis) < 0.08)
        let ks = StatisticalHelpers.kolmogorovSmirnovD(samples) { x in
            SIMDDistributions.normalCDF(SIMD2(repeating: x), mean: .zero, std: .one)[0]
        }
        #expect(ks <= 1.95 / Double(total).squareRoot(), "Ziggurat KS \(ks)")
    }
}
