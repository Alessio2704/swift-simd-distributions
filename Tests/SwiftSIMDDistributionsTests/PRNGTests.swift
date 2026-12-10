import SwiftSIMDDistributions
import Testing

@Suite("PRNG Reference Conformance & Dual-Stream Tests")
struct PRNGTests {
    @Test("Xoshiro256StarStar matches Vigna splitmix64 + xoshiro256** C reference bit-for-bit")
    func verifyVignaReferenceKATs() {
        let seedKATs: [(seed: UInt64, first4: [UInt64], call1000: UInt64)] = [
            (
                seed: 0,
                first4: [
                    0x99EC_5F36_CB75_F2B4,
                    0xBF6E_1F78_4956_452A,
                    0x1A5F_849D_4933_E6E0,
                    0x6AA5_94F1_262D_2D2C
                ],
                call1000: 0x7AAC_8C48_3A2E_DD2F
            ),
            (
                seed: 1,
                first4: [
                    0xB3F2_AF6D_0FC7_10C5,
                    0x853B_5596_4736_4CEA,
                    0x92F8_9756_082A_4514,
                    0x642E_1C7B_C266_A3A7
                ],
                call1000: 0xB851_7C33_C344_D153
            ),
            (
                seed: 0xDEAD_BEEF_CAFE_BABE,
                first4: [
                    0x2299_B342_1AA7_8B66,
                    0x9AF6_5504_83E0_2887,
                    0xDA05_9CB5_EEC5_C979,
                    0xCF86_BD29_360F_FF98
                ],
                call1000: 0x228E_76AA_54DA_DA68
            )
        ]

        for entry in seedKATs {
            var rng = Xoshiro256StarStar(seed: entry.seed)
            for (idx, expected) in entry.first4.enumerated() {
                #expect(
                    rng.nextUInt64() == expected,
                    "Mismatch for seed \(entry.seed) at call \(idx + 1)")
            }
            for _ in 5..<1000 { _ = rng.nextUInt64() }
            #expect(rng.nextUInt64() == entry.call1000, "Mismatch for seed \(entry.seed) at call 1000")
        }

        let expectedDoubleBits: [UInt64] = [
            0x3FB5_780B_2E0C_2EC0,
            0x3FD8_4136_619B_444E,
            0x3FE5_C2EA_6647_3C93,
            0x3FED_9715_A8E0_766C
        ]
        var dblRng = Xoshiro256StarStar(seed: 42)
        for expectedBits in expectedDoubleBits {
            let u = dblRng.nextUniform01()
            #expect(u >= 0.0 && u < 1.0 && u.bitPattern == expectedBits)
        }
    }

    @Test("Xoshiro256StarStar jump() and longJump() match Vigna C reference bit-for-bit")
    func verifyVignaJumpAndLongJumpKATs() {
        var jRng = Xoshiro256StarStar(seed: 0xDEAD_BEEF_CAFE_BABE)
        jRng.jump()
        #expect(jRng.nextUInt64() == 0xA053_6E52_179F_5585)
        #expect(jRng.nextUInt64() == 0xAA5D_CBD7_8A31_63AF)
        #expect(jRng.nextUInt64() == 0xF4F6_9095_8E94_2D02)
        jRng.jump()
        #expect(jRng.nextUInt64() == 0xF6C1_1C49_6294_F89A)
        #expect(jRng.nextUInt64() == 0xA9EA_0683_C2CA_24AE)

        var ljRng = Xoshiro256StarStar(seed: 0xDEAD_BEEF_CAFE_BABE)
        ljRng.longJump()
        #expect(ljRng.nextUInt64() == 0xB2D3_87E5_507F_30FB)
        #expect(ljRng.nextUInt64() == 0x1041_E554_4B54_D988)
        #expect(ljRng.nextUInt64() == 0x1C46_A4AF_5C7F_D00E)
        ljRng.longJump()
        #expect(ljRng.nextUInt64() == 0xD542_C2CE_AF59_AE67)
        #expect(ljRng.nextUInt64() == 0x0AA6_589A_71E1_91FE)
    }

    @Test("DualXoshiro256StarStar pairs jumped streams and interleaves SIMD2/4/8 lanes bit-for-bit")
    func verifyDualStreamPairingAndInterleaving() {
        let seed: UInt64 = 0xDEAD_BEEF_CAFE_BABE
        var dualAuto = DualXoshiro256StarStar(seed: seed)
        var s0 = Xoshiro256StarStar(seed: seed)
        var s1 = s0
        s1.jump()
        var dualManual = DualXoshiro256StarStar(rng0: s0, rng1: s1)

        var scalarDual = dualAuto
        #expect(scalarDual.nextUniform01() == dualManual.rng0.nextUniform01())

        let v2 = dualAuto.nextUniformSIMD2()
        #expect(v2 == SIMD2(s0.nextUniform01(), s1.nextUniform01()))

        let v4 = dualAuto.nextUniformSIMD4()
        #expect(v4 == SIMD4(s0.nextUniform01(), s1.nextUniform01(), s0.nextUniform01(), s1.nextUniform01()))

        let v8 = dualAuto.nextUniformSIMD8()
        #expect(
            v8
                == SIMD8(
                    s0.nextUniform01(), s1.nextUniform01(), s0.nextUniform01(), s1.nextUniform01(),
                    s0.nextUniform01(), s1.nextUniform01(), s0.nextUniform01(), s1.nextUniform01()
                ))

        dualAuto.jump()
        s0.jump()
        s1.jump()
        #expect(dualAuto.nextUniformSIMD2() == SIMD2(s0.nextUniform01(), s1.nextUniform01()))
    }
}
