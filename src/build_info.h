#ifndef A04_BUILD_INFO_H
#define A04_BUILD_INFO_H

#include <cstddef>

namespace a04::build_info {

// True only when the build system filled every field. A half-configured build
// must not report a plausible-looking identity.
bool toolchainMetadataComplete() noexcept;

const char* compilerId();
const char* compilerVersion();
const char* targetSystem();
const char* buildType();

}  // namespace a04::build_info

#endif  // A04_BUILD_INFO_H
