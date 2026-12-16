// Build identity for the minimal A04 target (docs/engine/tasks/A.md, card A04).
// C++20; no project-specific dependencies, only the standard library.
#include "build_info.h"
#include "build_info_config.hpp"

#include <cstdlib>
#include <new>
#include <string>
#include <string_view>

namespace a04::build_info {

namespace {

// The identity is a compile-time constant string_view; only the storage for a
// stable const char* return has to be provided by this translation unit.

// True when a build-system placeholder survived configuration. The substituted
// compiler id legitimately contains '@' (AppleClang 21.0.0.21000101), so the
// check looks for the exact "@A04_...@" wrapper rather than for any '@' character.
bool containsUnsubstitutedPlaceholder(std::string_view value) noexcept {
    constexpr std::string_view kMarkerBegin = "@A04_";
    constexpr std::string_view kMarkerEnd = "@";
    const std::size_t begin = value.find(kMarkerBegin);
    if (begin == std::string_view::npos) return false;
    return value.find(kMarkerEnd, begin + kMarkerBegin.size()) != std::string_view::npos;
}

[[noreturn]] void failMissingToolchainMetadata() { std::abort(); }

// Returns a pointer to static storage holding `value`, so the const char* the
// API promises stays valid for the lifetime of the process.
const char* store(std::string_view value) noexcept {
    static std::string held;
    held.assign(value);
    return held.c_str();
}

}  // namespace

bool toolchainMetadataComplete() noexcept {
    // A literal still containing a placeholder means the configure step did not
    // run its verification: that is a broken build, not a value we can work
    // around.
    if (containsUnsubstitutedPlaceholder(kCompilerId) ||
        containsUnsubstitutedPlaceholder(kCompilerVersion) ||
        containsUnsubstitutedPlaceholder(kTargetSystem) ||
        containsUnsubstitutedPlaceholder(kBuildType)) {
        return false;
    }
    return !kCompilerId.empty() && !kCompilerVersion.empty() &&
           !kTargetSystem.empty() && !kBuildType.empty();
}

const char* compilerId() {
    if (!toolchainMetadataComplete()) failMissingToolchainMetadata();
    return store(kCompilerId);
}

const char* compilerVersion() {
    if (!toolchainMetadataComplete()) failMissingToolchainMetadata();
    return store(kCompilerVersion);
}

const char* targetSystem() {
    if (!toolchainMetadataComplete()) failMissingToolchainMetadata();
    return store(kTargetSystem);
}

const char* buildType() {
    if (!toolchainMetadataComplete()) failMissingToolchainMetadata();
    return store(kBuildType);
}

}  // namespace a04::build_info
