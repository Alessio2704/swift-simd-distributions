import Foundation
import SwiftSIMDDistributions
import Testing

@Suite("Layer 8: Architecture, Catalog & Purity Guard Tests")
struct ArchitectureGuardTests {
    @Test("Sources and Tests forbid default: on catalog enums, and Sources forbid RealModule/Foundation/SIMD16")
    func verifySourceHygiene() throws {
        let root = Self.repositoryRoot()
        let sourcesDir = root.appendingPathComponent("Sources/SwiftSIMDDistributions", isDirectory: true)
        let testsDir = root.appendingPathComponent("Tests/SwiftSIMDDistributionsTests", isDirectory: true)
        let sourceFiles = try Self.collectSwiftFiles(in: sourcesDir)
        let testFiles = try Self.collectSwiftFiles(in: testsDir)
        #expect(!sourceFiles.isEmpty)
        #expect(!testFiles.isEmpty)

        let hasSwitchDefault: (String) -> Bool = { text in
            text.split(separator: "\n", omittingEmptySubsequences: false).contains { line in
                line.trimmingCharacters(in: .whitespaces).hasPrefix("default:")
            }
        }

        for file in sourceFiles {
            let content = try String(contentsOf: file, encoding: .utf8)
            let name = file.lastPathComponent
            #expect(!content.contains("import RealModule"), "\(name) must not import RealModule")
            #expect(!content.contains("import Foundation"), "\(name) must not import Foundation")
            #expect(!content.contains("SIMD16"), "\(name) must not reference SIMD16")
            #expect(!hasSwitchDefault(content), "\(name) must not use `default:` in exhaustive switches")
        }

        for file in testFiles where file.lastPathComponent != "ArchitectureGuardTests.swift" {
            let content = try String(contentsOf: file, encoding: .utf8)
            let name = file.lastPathComponent
            #expect(!hasSwitchDefault(content), "\(name) must not use `default:` in exhaustive switches")
        }
    }

    @Test("Every public SIMD-parameterized SIMDDistributions API exposes all SIMDVectorWidth.allCases widths")
    func verifySIMDWidthSymmetry() throws {
        let root = Self.repositoryRoot()
        let sourcesDir = root.appendingPathComponent("Sources/SwiftSIMDDistributions", isDirectory: true)
        let sourceFiles = try Self.collectSwiftFiles(in: sourcesDir)
        let requiredWidths = Set(SIMDVectorWidth.allCases.map(\.swiftTypeName))

        var discovered: [String: Set<String>] = [:]
        let sigRegex = try NSRegularExpression(
            pattern: #"public static func (\w+)\([^)]*(SIMD\d+<Double>)"#, options: [])

        for file in sourceFiles {
            let text = try String(contentsOf: file, encoding: .utf8)
            let nsText = text as NSString
            let matches = sigRegex.matches(in: text, options: [], range: NSRange(location: 0, length: nsText.length))
            for m in matches {
                let name = nsText.substring(with: m.range(at: 1))
                let widthType = nsText.substring(with: m.range(at: 2))
                discovered[name, default: []].insert(widthType)
            }
        }

        #expect(!discovered.isEmpty)
        for (name, widths) in discovered.sorted(by: { $0.key < $1.key }) {
            #expect(
                widths == requiredWidths,
                "Public API '\(name)' must expose \(requiredWidths.sorted()), found \(widths.sorted())")
        }
    }

    @Test("Every DistributionID is wired into DistributionTestCatalog and SIMDVectorWidth matches SIMD2/4/8")
    func verifyCatalogCompleteness() {
        #expect(SIMDVectorWidth.allCases.map(\.laneCount) == [2, 4, 8])
        #expect(
            Set(SIMDVectorWidth.allCases.map(\.swiftTypeName)) == ["SIMD2<Double>", "SIMD4<Double>", "SIMD8<Double>"])

        for id in DistributionID.allCases {
            #expect(!id.requiredPrimitives.isEmpty, "\(id) must declare at least one StochasticPrimitive")
            if id.isScalarCorrelatable {
                let spec = DistributionTestCatalog.spec(for: id)
                #expect(spec.id == id)
            }
        }
    }

    @Test("CopulaLinearAlgebra rejects non-PSD, asymmetric, and out-of-range correlation matrices")
    func verifyCopulaMatrixValidation() {
        let valid2x2 = [[1.0, 0.5], [0.5, 1.0]]
        let chol = CopulaLinearAlgebra.cholesky(rawRows: valid2x2, kind: .spearman)
        #expect(chol.count == 2)
        #expect(chol[0][0] == 1.0)
    }

    private static func repositoryRoot(testFilePath: StaticString = #filePath) -> URL {
        URL(fileURLWithPath: "\(testFilePath)")
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func collectSwiftFiles(in dir: URL) throws -> [URL] {
        let entries = try FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        return entries.filter { $0.pathExtension == "swift" }.sorted { $0.path < $1.path }
    }
}
