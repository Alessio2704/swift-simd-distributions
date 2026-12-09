#if !arch(arm64)
    #error("SwiftSIMDDistributions is only verified and supported on arm64.")
#endif

/// Namespace for pure-Swift, cross-platform ARM64 SIMD probability distributions,
/// primitive samplers, special functions, quantiles, truncation, and copulas.
public enum SIMDDistributions {}
