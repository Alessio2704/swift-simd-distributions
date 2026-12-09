/// Lock-free Xoshiro256** pseudo-random number generator with `2^128` jump support.
public struct Xoshiro256StarStar: Sendable {
    private var s0: UInt64
    private var s1: UInt64
    private var s2: UInt64
    private var s3: UInt64

    public init(seed: UInt64) {
        var z = seed
        func splitmix64() -> UInt64 {
            z &+= 0x9E37_79B9_7F4A_7C15
            var x = z
            x = (x ^ (x >> 30)) &* 0xBF58_476D_1CE4_E5B9
            x = (x ^ (x >> 27)) &* 0x94D0_49BB_1331_11EB
            return x ^ (x >> 31)
        }
        s0 = splitmix64()
        s1 = splitmix64()
        s2 = splitmix64()
        s3 = splitmix64()
    }

    /// Advances the generator state by `2^128` steps for disjoint parallel substreams.
    public mutating func jump() {
        applyJumpConstants([
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c
        ])
    }

    /// Advances the generator state by `2^192` steps for long-horizon parallel partitioning.
    public mutating func longJump() {
        applyJumpConstants([
            0x76e1_5d3e_fefd_cbbf,
            0xc500_4e44_1c52_2fb3,
            0x7771_0069_854e_e241,
            0x3910_9bb0_2acb_e635
        ])
    }

    private mutating func applyJumpConstants(_ jumpConstants: [UInt64]) {
        var t0: UInt64 = 0
        var t1: UInt64 = 0
        var t2: UInt64 = 0
        var t3: UInt64 = 0
        for word in jumpConstants {
            for bit in 0..<64 {
                if (word & (UInt64(1) << bit)) != 0 {
                    t0 ^= s0
                    t1 ^= s1
                    t2 ^= s2
                    t3 ^= s3
                }
                _ = nextUInt64()
            }
        }
        s0 = t0
        s1 = t1
        s2 = t2
        s3 = t3
    }

    /// Generates the next 64-bit unsigned integer.
    @inline(__always)
    public mutating func nextUInt64() -> UInt64 {
        let s1_5 = s1 &* 5
        let result = ((s1_5 << 7) | (s1_5 >> 57)) &* 9
        let t = s1 << 17
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = (s3 << 45) | (s3 >> 19)
        return result
    }

    /// Generates a uniform Double in `[0, 1)`.
    @inline(__always)
    public mutating func nextUniform01() -> Double {
        Double(nextUInt64() >> 11) * 0x1.0p-53
    }
}

/// Paired `jump()`-separated Xoshiro256** streams interleaved across even/odd SIMD lanes
/// to break serial PRNG dependency chains.
public struct DualXoshiro256StarStar: Sendable {
    public var rng0: Xoshiro256StarStar
    public var rng1: Xoshiro256StarStar

    public init(rng0: Xoshiro256StarStar, rng1: Xoshiro256StarStar) {
        self.rng0 = rng0
        self.rng1 = rng1
    }

    public init(seed: UInt64) {
        let first = Xoshiro256StarStar(seed: seed)
        var second = first
        second.jump()
        self.rng0 = first
        self.rng1 = second
    }

    /// Advances both interleaved streams by `2^128` steps.
    public mutating func jump() {
        rng0.jump()
        rng1.jump()
    }

    /// Generates a uniform Double in `[0, 1)`.
    @inline(__always)
    public mutating func nextUniform01() -> Double {
        nextUniformSIMD2()[0]
    }

    /// Generates 2 independent uniform Doubles in `[0, 1)`.
    @inline(__always)
    public mutating func nextUniformSIMD2() -> SIMD2<Double> {
        SIMD2<Double>(rng0.nextUniform01(), rng1.nextUniform01())
    }

    /// Generates 4 independent uniform Doubles in `[0, 1)`.
    @inline(__always)
    public mutating func nextUniformSIMD4() -> SIMD4<Double> {
        let a0 = rng0.nextUniform01()
        let b0 = rng1.nextUniform01()
        let a1 = rng0.nextUniform01()
        let b1 = rng1.nextUniform01()
        return SIMD4<Double>(a0, b0, a1, b1)
    }

    /// Generates 8 independent uniform Doubles in `[0, 1)`.
    @inline(__always)
    public mutating func nextUniformSIMD8() -> SIMD8<Double> {
        let a0 = rng0.nextUniform01()
        let b0 = rng1.nextUniform01()
        let a1 = rng0.nextUniform01()
        let b1 = rng1.nextUniform01()
        let a2 = rng0.nextUniform01()
        let b2 = rng1.nextUniform01()
        let a3 = rng0.nextUniform01()
        let b3 = rng1.nextUniform01()
        return SIMD8<Double>(a0, b0, a1, b1, a2, b2, a3, b3)
    }
}
