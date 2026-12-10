// swift-tools-version: 6.0
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility")
]

#if os(macOS)
    let boostIncludeFlags = ["-isystem", "/opt/homebrew/include", "-isystem", "/usr/local/include"]
#else
    let boostIncludeFlags: [String] = []
#endif

let package = Package(
    name: "stat-audit",
    platforms: [
        .macOS(.v15)
    ],
    dependencies: [
        .package(path: "../..")
    ],
    targets: [
        .systemLibrary(
            name: "CGMP",
            pkgConfig: "gmp",
            providers: [
                .brew(["gmp"]),
                .apt(["libgmp-dev"]),
                .yum(["gmp-devel"])
            ]
        ),
        .systemLibrary(
            name: "CMPFR",
            pkgConfig: "mpfr",
            providers: [
                .brew(["mpfr"]),
                .apt(["libmpfr-dev"]),
                .yum(["mpfr-devel"])
            ]
        ),
        .target(
            name: "CBoostMPFRBridge",
            dependencies: ["CGMP", "CMPFR"],
            cxxSettings: [
                .unsafeFlags(["-O3"] + boostIncludeFlags)
            ],
            linkerSettings: [.linkedLibrary("m", .when(platforms: [.linux]))]
        ),
        .target(
            name: "StatAuditCore",
            dependencies: [
                "CBoostMPFRBridge",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "StatAudit",
            dependencies: [
                "CBoostMPFRBridge",
                "StatAuditCore",
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "StatAuditTests",
            dependencies: [
                "CBoostMPFRBridge",
                "StatAuditCore",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        )
    ],
    cxxLanguageStandard: .cxx17
)
