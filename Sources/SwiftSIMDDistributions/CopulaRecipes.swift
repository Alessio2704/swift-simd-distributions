import SwiftSIMDMath

// MARK: - Correlation & Copula Specification

/// Specifies how target correlation coefficients map to the underlying copula correlation matrix.
public enum CorrelationKind: String, CaseIterable, Sendable {
    /// Spearman rank correlation `rho_s` (mapped via `2 * sin(pi * rho_s / 6)`).
    case spearman
    /// Direct linear latent correlation `rho_g`.
    case gaussian

    /// Maps target correlation `rho` in `[-1, 1]` to the latent Gaussian/Student-t Cholesky correlation.
    @inline(__always)
    public func toLatentCorrelation(_ rho: Double) -> Double {
        switch self {
        case .spearman:
            if rho == 1.0 { return 1.0 }
            if rho == -1.0 { return -1.0 }
            if rho == 0.0 { return 0.0 }
            return 2.0 * SIMDMath.sinpi(rho / 6.0)

        case .gaussian:
            return rho
        }
    }
}

/// Parameterized copula family for correlated multivariate sampling.
public enum CopulaSpec: Sendable, Equatable {
    case gaussian
    case studentT(df: Double)

    /// Exhaustive `CopulaKind` tag for this specification.
    public var kind: CopulaKind {
        switch self {
        case .gaussian: .gaussian
        case .studentT: .studentT
        }
    }

    /// Validates copula parameters (e.g., finite `df > 0` for Student-t).
    public func validate() {
        switch self {
        case .gaussian:
            break

        case let .studentT(df):
            precondition(df.isFinite && df > 0.0, "Student-t copula requires finite degrees of freedom > 0 (got \(df))")
        }
    }
}

// MARK: - Copula Linear Algebra

/// Positive semi-definite Cholesky decomposition for correlation matrices.
public enum CopulaLinearAlgebra {
    /// Computes the lower-triangular Cholesky factor `L` (`L * L^T = R_latent`) for a symmetric correlation matrix.
    public static func cholesky(rawRows: [[Double]], kind: CorrelationKind) -> [[Double]] {
        let n = rawRows.count
        precondition(n >= 1, "Correlation matrix requires at least 1 row")
        for i in 0..<n {
            precondition(rawRows[i].count == n, "Correlation matrix must be square")
            precondition(
                rawRows[i][i].isFinite && Swift.abs(rawRows[i][i] - 1.0) <= 1.0e-12,
                "Correlation matrix diagonal[\(i)] must be 1.0 (got \(rawRows[i][i]))"
            )
            for j in (i + 1)..<n {
                let a = rawRows[i][j]
                let b = rawRows[j][i]
                precondition(
                    a.isFinite && b.isFinite && a >= -1.0 && a <= 1.0 && Swift.abs(a - b) <= 1.0e-12,
                    "Correlation matrix must be symmetric with entries in -1...1 ([\(i), \(j)]=\(a), [\(j), \(i)]=\(b))"
                )
            }
        }

        var gRows = [[Double]](repeating: [Double](repeating: 0.0, count: n), count: n)
        for i in 0..<n {
            gRows[i][i] = 1.0
            for j in (i + 1)..<n {
                let g = kind.toLatentCorrelation(rawRows[i][j])
                gRows[i][j] = g
                gRows[j][i] = g
            }
        }

        var lower = [[Double]](repeating: [Double](repeating: 0.0, count: n), count: n)
        for j in 0..<n {
            var diagSq = gRows[j][j]
            for k in 0..<j { diagSq -= lower[j][k] * lower[j][k] }
            precondition(
                diagSq.isFinite && diagSq >= -1.0e-12,
                "Correlation matrix is not positive semi-definite at index \(j) (pivot = \(diagSq))"
            )
            let diag = diagSq <= 0.0 ? 0.0 : diagSq.squareRoot()
            lower[j][j] = diag
            guard j + 1 < n, diag > 0.0 else { continue }
            for i in (j + 1)..<n {
                var sum = gRows[i][j]
                for k in 0..<j { sum -= lower[i][k] * lower[j][k] }
                lower[i][j] = sum / diag
            }
        }
        return lower
    }
}

// MARK: - Transparent Copula Recipes

/// Single-source-of-truth transparent copula recipes for correlated normal & uniform generation.
public enum CopulaRecipes {
    /// Generates `N` correlated standard normals `W = L * Z` from lower-triangular `choleskyRows`.
    @inlinable
    public static func correlatedStandardNormals<B: DistributionBackend>(
        choleskyRows: [[Double]],
        using backend: inout B
    ) -> [B.Value] {
        let n = choleskyRows.count
        let indep = (0..<n).map { _ in backend.drawStandardNormal() }
        return (0..<n).map { row in
            var terms: [B.Value] = []
            terms.reserveCapacity(row + 1)
            for col in 0...row {
                let coeff = choleskyRows[row][col]
                if coeff != 0.0 {
                    terms.append(coeff == 1.0 ? indep[col] : B.mul(B.constant(coeff), indep[col]))
                }
            }
            if terms.isEmpty { return B.constant(0.0) }
            var acc = terms[0]
            for term in terms.dropFirst() { acc = B.add(acc, term) }
            return acc
        }
    }

    /// Generates `N` correlated uniforms `U_i in (0, 1)` under a Gaussian or Student-t copula.
    @inlinable
    public static func correlatedUniforms<B: DistributionBackend>(
        choleskyRows: [[Double]],
        copula: CopulaSpec,
        using backend: inout B
    ) -> [B.Value] {
        copula.validate()
        let w = correlatedStandardNormals(choleskyRows: choleskyRows, using: &backend)
        switch copula {
        case .gaussian:
            return w.map { DistributionRecipes.standardNormalCDF($0, using: B.self) }

        case let .studentT(df):
            let g = backend.drawStandardGamma(shape: B.constant(0.5 * df))
            let invScale = B.sqrt(B.div(B.constant(df), B.mul(B.constant(2.0), g)))
            let dfVal = B.constant(df)
            return w.map { wi in B.studentTCDF(B.mul(wi, invScale), df: dfVal) }
        }
    }

    /// Fast bivariate correlated standard normal pair `(z0, z1)` avoiding matrix allocation.
    @inlinable
    public static func bivariateStandardNormals<B: DistributionBackend>(
        rho: Double,
        kind: CorrelationKind = .spearman,
        using backend: inout B
    ) -> (B.Value, B.Value) {
        precondition(rho.isFinite && rho >= -1.0 && rho <= 1.0, "Correlation rho must be in -1...1 (got \(rho))")
        let rG = kind.toLatentCorrelation(rho)
        let z0 = backend.drawStandardNormal()
        let z1: B.Value
        if rG == 1.0 {
            z1 = z0
        } else if rG == -1.0 {
            z1 = B.neg(z0)
        } else if rG == 0.0 {
            z1 = backend.drawStandardNormal()
        } else {
            let z1Indep = backend.drawStandardNormal()
            let ortho = (Swift.max(0.0, 1.0 - rG * rG)).squareRoot()
            z1 = B.add(B.mul(B.constant(rG), z0), B.mul(B.constant(ortho), z1Indep))
        }
        return (z0, z1)
    }

    /// Fast bivariate correlated uniform pair `(u0, u1)` under Gaussian or Student-t copula.
    @inlinable
    public static func bivariateUniforms<B: DistributionBackend>(
        rho: Double,
        kind: CorrelationKind = .spearman,
        copula: CopulaSpec = .gaussian,
        using backend: inout B
    ) -> (B.Value, B.Value) {
        copula.validate()
        let (z0, z1) = bivariateStandardNormals(rho: rho, kind: kind, using: &backend)
        switch copula {
        case .gaussian:
            return (
                DistributionRecipes.standardNormalCDF(z0, using: B.self),
                DistributionRecipes.standardNormalCDF(z1, using: B.self)
            )

        case let .studentT(df):
            let g = backend.drawStandardGamma(shape: B.constant(0.5 * df))
            let invScale = B.sqrt(B.div(B.constant(df), B.mul(B.constant(2.0), g)))
            let dfVal = B.constant(df)
            return (
                B.studentTCDF(B.mul(z0, invScale), df: dfVal),
                B.studentTCDF(B.mul(z1, invScale), df: dfVal)
            )
        }
    }
}
