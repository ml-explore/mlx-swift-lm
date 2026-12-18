// Copyright © 2026 Apple Inc.

import Foundation
import MLXCXGrammar
import Testing

/// The shim compiles grammars on a thread of its own, with a stack large enough for
/// xgrammar's recursion limit to throw first.
struct CompileThreadTests {

    private final class Report: @unchecked Sendable {
        var status = XG_ERR_INTERNAL
        var stackSize = 0
        var compileQOS: Int32 = 0
        var callerQOS: Int32 = 0
    }

    /// Calls `xg_compile_thread_info` from a thread with `qualityOfService`.
    private func compileThreadInfo(from qualityOfService: QualityOfService) -> Report {
        let report = Report()
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            var stackSize = 0
            var compileQOS: Int32 = 0
            report.status = xg_compile_thread_info(&stackSize, &compileQOS)
            report.stackSize = stackSize
            report.compileQOS = compileQOS
            #if canImport(Darwin)
            report.callerQOS = Int32(bitPattern: qos_class_self().rawValue)
            #endif
            done.signal()
        }
        thread.qualityOfService = qualityOfService
        thread.start()
        done.wait()
        return report
    }

    @Test
    func compileThreadHasALargeStack() {
        let report = compileThreadInfo(from: .default)
        #expect(report.status == XG_OK)
        #expect(report.stackSize >= 16 * 1024 * 1024)
    }

    #if canImport(Darwin)
    @Test(arguments: [QualityOfService.userInteractive, .userInitiated, .utility, .background])
    func compileThreadKeepsTheCallersQualityOfService(_ qualityOfService: QualityOfService) {
        let report = compileThreadInfo(from: qualityOfService)
        #expect(report.status == XG_OK)
        #expect(report.compileQOS == report.callerQOS)
    }
    #endif
}
