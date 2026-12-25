// Copyright © 2026 Apple Inc.

import MLX

/// Check the current device on every call. Other GPU backends cannot run Metal source.
package var canUseMetalKernels: Bool {
    #if canImport(Metal)
    Device.defaultDevice().deviceType == .gpu
    #else
    false
    #endif
}
