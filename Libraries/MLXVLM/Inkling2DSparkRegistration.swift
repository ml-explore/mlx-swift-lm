// Copyright © 2026 Apple Inc.

import MLXLMCommon

@available(*, deprecated, message: "MTPDrafterTypeRegistry includes Inkling2DSparkDraftModel.")
public enum Inkling2DSparkRegistration {
    public static func register() async {
        await MTPDrafterTypeRegistry.register(Inkling2DSparkDraftModel.self)
    }
}
