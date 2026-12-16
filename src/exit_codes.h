// Exit codes shared by the minimal A04 target and its offline test entry.
//
// docs/engine/verification.md (V0) requires that a clean build and a positive
// plus a negative input are distinguishable by exit code, and that an empty or
// skipped test set never counts as a pass. A fixed, documented code table is
// therefore part of the deliverable rather than an implementation detail.
#ifndef A04_EXIT_CODES_H
#define A04_EXIT_CODES_H

namespace a04 {

// Process exit code for a successful run.
inline constexpr int kExitOk = 0;

// Usage / input-shape problem, reported without aborting.
inline constexpr int kExitInvalidUsage = 2;

// A runtime invariant was violated (for example unexpected numeric overflow).
inline constexpr int kExitRuntimeError = 3;

// The test binary reported at least one failed or missing check.
inline constexpr int kExitTestFailure = 4;

// The test binary was not asked to run any case. A green run that executed
// nothing is reported here and is not accepted as a pass (V0).
inline constexpr int kExitNoTestsRun = 5;

// The executable was invoked in self-test mode without a case to execute.
inline constexpr int kExitNoSelfTestCases = 6;

}  // namespace a04

#endif  // A04_EXIT_CODES_H
