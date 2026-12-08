// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

@Suite struct ImageArrayIntegerTests {
    @Test func integerArraysClipToBytes() throws {
        try Device.withDefaultDevice(.cpu) { () throws in
            let int8 = MLXArray([-128, -1, 0, 7, 100, 127] as [Int8], [2, 1, 3])
            #expect(try RGB8Image(array: int8).bytes == [0, 0, 0, 7, 100, 127])

            let int16 = MLXArray([-300, 0, 255, 256, 1000, 9] as [Int16], [2, 1, 3])
            #expect(try RGB8Image(array: int16).bytes == [0, 0, 255, 255, 255, 9])

            let int64 = MLXArray([.min, -1, 17, 255, .max, 4] as [Int64], [2, 1, 3])
            #expect(try RGB8Image(array: int64).bytes == [0, 0, 17, 255, 255, 4])

            let uint32 = MLXArray([0, 1, 255, 256, .max, 30] as [UInt32], [2, 1, 3])
            #expect(try RGB8Image(array: uint32).bytes == [0, 1, 255, 255, 255, 30])

            let uint64 = MLXArray([0, 2, 255, 256, .max, 40] as [UInt64], [2, 1, 3])
            #expect(try RGB8Image(array: uint64).bytes == [0, 2, 255, 255, 255, 40])
        }
    }
}
