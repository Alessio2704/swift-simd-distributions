import SwiftSIMDMath

#if !arch(arm64)
    #error("SwiftSIMDDistributions is only verified and supported on arm64.")
#endif

/// Namespace for pure-Swift, cross-platform ARM64 SIMD probability distributions,
/// primitive samplers, special functions, quantiles, truncation, and copulas.
public enum SIMDDistributions {}

// MARK: - Internal Scalar Transcendental Helpers (Backed by SwiftSIMDMath)

@inline(__always)
func scalarExp(_ x: Double) -> Double {
    SIMDMath.exp(SIMD2<Double>(repeating: x))[0]
}

@inline(__always)
func scalarLog(_ x: Double) -> Double {
    SIMDMath.log(SIMD2<Double>(repeating: x))[0]
}

@inline(__always)
func scalarLog1p(_ x: Double) -> Double {
    SIMDMath.log1p(SIMD2<Double>(repeating: x))[0]
}

@inline(__always)
func scalarPow(_ x: Double, _ y: Double) -> Double {
    SIMDMath.pow(SIMD2<Double>(repeating: x), SIMD2<Double>(repeating: y))[0]
}

@inline(__always)
func scalarErfc(_ x: Double) -> Double {
    SIMDMath.erfc(SIMD2<Double>(repeating: x))[0]
}

@inline(__always)
func scalarLogGamma(_ x: Double) -> Double {
    SIMDMath.lgamma(SIMD2<Double>(repeating: x))[0]
}

@inline(__always)
func scalarSinPi(_ x: Double) -> Double {
    SIMDMath.sinpi(SIMD2<Double>(repeating: x))[0]
}
