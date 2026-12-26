// shim.cc -- extern "C" interface between Swift and the vendored xgrammar
// C++ source under xgrammar/. Covers TokenizerInfo construction,
// discriminated error statuses, the Grammar::FromJSONSchema wrapper, the
// tokenizer-aware GrammarCompiler path, and GrammarMatcher.
//
// Warning-treatment policy. The CXGrammar SPM target globally suppresses a
// curated set of warnings (`-Wno-unused-parameter`, `-Wno-shadow`,
// `-Wno-sign-compare`, `-Wno-unused-but-set-variable`,
// `-Wno-deprecated-declarations`) because unmodified upstream triggers them.
// Those suppressions must not mask defects in our own shim code. The pragma
// block directly after the #includes re-enables and promotes the first four
// to errors for everything that follows in this translation unit. The
// `deprecated-declarations` path is left as a warning -- it can surface from
// Apple SDK detritus included transitively and is not a correctness signal
// for shim code either way.

#include "xgrammar_c.h"

#include <dlpack/dlpack.h>
#include <xgrammar/compiler.h>
#include <xgrammar/exception.h>
#include <xgrammar/grammar.h>
#include <xgrammar/matcher.h>
#include <xgrammar/tokenizer_info.h>

#include <grammar_impl.h>
#include <grammar_parser.h>
#include <picojson.h>
#include <support/json_parse.h>

#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#include <any>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <typeinfo>
#include <unordered_set>
#include <utility>
#include <vector>

// Keep shim code held to a stricter bar than vendored upstream. See the
// file-level comment above for why these four are promoted.
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wunused-parameter"
#pragma clang diagnostic error "-Wshadow"
#pragma clang diagnostic error "-Wsign-compare"
#pragma clang diagnostic error "-Wunused-but-set-variable"

namespace {
// The pinned upstream commit sha, kept in sync with
// Libraries/MLXCXGrammar/xgrammar/VERSION by scripts/sync-xgrammar-source.sh.
constexpr const char kXGrammarVersion[] = "v0.2.9";

xgrammar::VocabType MapVocabType(XGVocabType type) {
    switch (type) {
        case XG_VOCAB_TYPE_RAW:
            return xgrammar::VocabType::RAW;
        case XG_VOCAB_TYPE_BYTE_FALLBACK:
            return xgrammar::VocabType::BYTE_FALLBACK;
        case XG_VOCAB_TYPE_BYTE_LEVEL:
            return xgrammar::VocabType::BYTE_LEVEL;
    }
    return xgrammar::VocabType::RAW;
}

// Thread-local error message buffer surfaced via xg_last_error_message.
// Each WithExceptionBoundary path that caught an xgrammar exception
// overwrites this with the exception's what(); successful paths clear it
// so stale messages don't leak across calls on the same thread.
thread_local std::string g_last_error_message;

// Thread-local jump-forward string buffer. xgrammar returns the forced
// suffix as a std::string by value; the shim stashes it here so the
// extern "C" layer can hand Swift a stable pointer without either
// allocating caller-visible memory or forcing a two-phase query.
// Overwritten on every xg_matcher_find_jump_forward_string call; the
// caller must consume the previous value before the next call on the
// same thread.
thread_local std::string g_jump_forward_buffer;

void ClearLastErrorMessage() { g_last_error_message.clear(); }

void SetLastErrorMessage(const char *what_message) {
    if (what_message == nullptr) {
        g_last_error_message.clear();
    } else {
        g_last_error_message.assign(what_message);
    }
}

// Every xgrammar call can throw. `extern "C"` functions must catch
// everything before returning to Swift -- an uncaught C++ exception
// unwinding through the Swift ABI is undefined behavior on every Apple
// triple we ship. This helper is the single boundary: every shim
// function routes its xgrammar interaction through WithExceptionBoundary
// so there is exactly one catch clause the reviewer has to audit.
//
// Typed xgrammar exceptions with a dedicated XG_ERR_* status are listed
// in kExceptionMappings (single source of truth -- add a new exception
// type = one line). Anything else deriving from std::exception
// (including `LogFatalError`, which xgrammar's XGRAMMAR_CHECK macros
// throw for schema validation failures) maps to the calling function's
// `default_error`, documenting that function's "error domain". The
// bottom-most catch-all clears the buffer and returns XG_ERR_INTERNAL;
// it should only fire for non-std::exception throws, which xgrammar is
// not expected to produce.

// Thrown when the compile thread cannot be set up. Compiling on the calling
// thread instead could overflow its stack on deeply nested input.
struct CompileThreadError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Thrown for a schema `pattern` xgrammar would compile wrongly or not survive:
// a lookahead or lookbehind is dropped, which widens the pattern
// (mlc-ai/xgrammar#1001); a repetition bound past INT32_MAX wraps; and its
// regex converter recurses once per nested group with no depth limit.
struct UnsupportedPatternError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Thrown for a schema that nests deeper than `kMaxSchemaDepth`.
struct UnsupportedSchemaError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Thrown for a grammar with a `Regex(...)` the pattern checks refuse, or with a
// repetition count xgrammar narrows to an int. Like a grammar that does not
// parse, it maps to the calling function's default error.
struct UnsupportedGrammarError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ExceptionMapping {
    const std::type_info *type;
    XGStatus status;
};

const ExceptionMapping kExceptionMappings[] = {
    {&typeid(xgrammar::InvalidJSONSchemaError), XG_ERR_INVALID_JSON_SCHEMA},
    {&typeid(xgrammar::InvalidStructuralTagError), XG_ERR_INVALID_STRUCTURAL_TAG},
    {&typeid(xgrammar::InvalidJSONError), XG_ERR_INVALID_JSON},
    {&typeid(UnsupportedPatternError), XG_ERR_INVALID_JSON_SCHEMA},
    {&typeid(UnsupportedSchemaError), XG_ERR_INVALID_JSON_SCHEMA},
    // Not an input error, whatever the calling function's error domain.
    {&typeid(CompileThreadError), XG_ERR_INTERNAL},
};

XGStatus MapException(const std::exception &e, XGStatus default_error) {
    SetLastErrorMessage(e.what());
    const std::type_info &actual = typeid(e);
    for (const auto &mapping : kExceptionMappings) {
        if (actual == *mapping.type) return mapping.status;
    }
    return default_error;
}

template <typename F>
XGStatus WithExceptionBoundary(XGStatus default_error, F &&body) noexcept {
    try {
        ClearLastErrorMessage();
        return std::forward<F>(body)();
    } catch (const std::exception &e) {
        return MapException(e, default_error);
    } catch (...) {
        ClearLastErrorMessage();
        return XG_ERR_INTERNAL;
    }
}

// xgrammar parses and normalizes grammars and schemas recursively, as deep as
// the input nests. Its recursion limit throws before an 8 MB main-thread stack
// runs out, but a 512 KB secondary thread, such as a Swift concurrency worker,
// overflows first. Compiling on a thread with this stack lets the limit throw
// in Debug builds too, whatever thread the caller is on.
constexpr size_t kCompileStackSize = 16 * 1024 * 1024;

// Runs `body` on a thread with kCompileStackSize of stack and returns its
// result, or rethrows its exception on the calling thread.
template <typename F>
auto OnCompileStack(F &&body) -> decltype(body()) {
    using Result = decltype(body());
    struct Job {
        F &run;
        std::optional<Result> result;
        std::exception_ptr error;
    } job{body, std::nullopt, nullptr};

    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes) != 0) {
        throw CompileThreadError("Cannot initialize the grammar compile thread attributes");
    }
    if (pthread_attr_setstacksize(&attributes, kCompileStackSize) != 0) {
        pthread_attr_destroy(&attributes);
        throw CompileThreadError("Cannot set the grammar compile thread stack size");
    }
#if defined(__APPLE__)
    // A new thread starts at the default QOS class whatever its creator's,
    // and joining it does not raise it. Give it the caller's class so the
    // caller does not wait on lower-priority work.
    pthread_attr_set_qos_class_np(&attributes, qos_class_self(), 0);
#endif
    pthread_t thread;
    int created = pthread_create(
        &thread,
        &attributes,
        [](void *context) -> void * {
            auto &pending = *static_cast<Job *>(context);
            try {
                pending.result.emplace(pending.run());
            } catch (...) {
                pending.error = std::current_exception();
            }
            return nullptr;
        },
        &job
    );
    pthread_attr_destroy(&attributes);
    if (created != 0) throw CompileThreadError("Cannot start the grammar compile thread");

    pthread_join(thread, nullptr);
    if (job.error) std::rethrow_exception(job.error);
    return std::move(*job.result);
}

// Shared scaffolding for every shim function whose contract is
// "consume a schema source string, hand back a heap-allocated opaque
// wrapper, treat any failure as a JSON-schema error". Both
// xg_grammar_from_json_schema (no tokenizer) and xg_compile_json_schema
// (tokenizer-aware) share this shape, and the regex / structural-tag /
// ebnf compile paths follow it too with a different error domain plugged
// in via default_error.
//
// Factory returns an xgrammar value (Grammar / CompiledGrammar / ...)
// by value; `XGWrapper` is the matching opaque struct from this file
// (XGGrammar / XGCompiledGrammar / ...). The factory receives a
// fully-formed std::string so it can pass it into xgrammar by
// const-ref. We delay the std::string construction until inside the
// boundary because it can throw on allocation failure.
// Whether a regular expression has a lookahead or lookbehind outside a
// character class.
bool HasLookaround(const std::string &pattern) {
    bool in_class = false;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '\\') {
            ++i;
        } else if (in_class) {
            in_class = c != ']';
        } else if (c == '[') {
            in_class = true;
        } else if (c == '(' && pattern.compare(i, 2, "(?") == 0) {
            const std::string kind = pattern.substr(i + 2, 2);
            if (kind[0] == '=' || kind[0] == '!' || kind == "<=" || kind == "<!") return true;
        }
    }
    return false;
}

// The most groups a pattern may nest. Far above any written pattern, and far
// below the depth that overflows the compile thread's stack.
constexpr size_t kMaxPatternGroupDepth = 1000;

// Whether a regular expression nests groups deeper than `kMaxPatternGroupDepth`
// or has a repetition bound that does not fit in an int.
bool HasUnsupportedSize(const std::string &pattern) {
    bool in_class = false;
    bool in_bound = false;
    size_t depth = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == '\\') {
            ++i;
        } else if (in_class) {
            in_class = c != ']';
        } else if (c == '[') {
            in_class = true;
        } else if (c == '(') {
            if (++depth > kMaxPatternGroupDepth) return true;
        } else if (c == ')') {
            if (depth > 0) --depth;
        } else if (c == '}') {
            in_bound = false;
        } else if (c == '{' || (c == ',' && in_bound)) {
            // The digits of a bound, in `{n}`, `{n,}` or `{n,m}`.
            in_bound = true;
            uint64_t bound = 0;
            for (size_t j = i + 1; j < pattern.size(); ++j) {
                if (!std::isdigit(static_cast<unsigned char>(pattern[j]))) break;
                bound = bound * 10 + static_cast<uint64_t>(pattern[j] - '0');
                if (bound > static_cast<uint64_t>(INT32_MAX)) return true;
            }
        }
    }
    return false;
}

// Why the checks above refuse `pattern`, or nothing when they accept it.
std::optional<std::string> UnsupportedPatternReason(
    const std::string &pattern, const char *keyword
) {
    if (HasLookaround(pattern)) {
        // A pattern can be megabytes long; its start is enough to find it.
        return std::string("Lookahead and lookbehind are not supported in ") + keyword + ": "
            + pattern.substr(0, 80);
    }
    if (HasUnsupportedSize(pattern)) {
        return std::string("Groups nested past ") + std::to_string(kMaxPatternGroupDepth)
            + " levels or a repetition bound past INT32_MAX in " + keyword;
    }
    return std::nullopt;
}

void ThrowIfLookaround(const std::string &pattern, const char *keyword) {
    if (const auto reason = UnsupportedPatternReason(pattern, keyword)) {
        throw UnsupportedPatternError(*reason);
    }
}

// Throws UnsupportedGrammarError for an EBNF grammar with a `Regex(...)` the
// pattern checks refuse: xgrammar compiles it like a schema `pattern`. Also
// throws for a repetition count past INT32_MAX, which the parser narrows to an
// int, so `"a"{4294967297}` would match one "a". Leaves a grammar that does
// not parse to xgrammar, which reports it.
void RejectUnsupportedGrammar(const std::string &ebnf, const std::string &root_rule_name) {
    std::vector<xgrammar::EBNFLexer::Token> tokens;
    std::optional<xgrammar::Grammar> parsed;
    try {
        tokens = xgrammar::EBNFLexer().Tokenize(ebnf);
        parsed = xgrammar::ParseEBNF(ebnf, root_rule_name);
    } catch (const std::exception &) {
        return;
    }
    for (const auto &token : tokens) {
        if (token.type != xgrammar::EBNFLexer::TokenType::IntegerLiteral) continue;
        const auto *count = std::any_cast<int64_t>(&token.value);
        if (count != nullptr && *count > static_cast<int64_t>(INT32_MAX)) {
            throw UnsupportedGrammarError(
                "A repetition count past INT32_MAX in a grammar: " + token.lexeme
            );
        }
    }
    const xgrammar::Grammar &grammar = *parsed;
    for (int32_t id = 0; id < grammar->NumGrammarExprs(); ++id) {
        const auto expression = grammar->GetGrammarExpr(id);
        if (expression.type != xgrammar::Grammar::Impl::GrammarExprType::kRegex) continue;
        const std::string pattern = grammar->GetRegexString(expression);
        if (const auto reason = UnsupportedPatternReason(pattern, "Regex")) {
            throw UnsupportedGrammarError(*reason);
        }
    }
}

// `text` with each "%XX" escape replaced by its byte, as xgrammar decodes a
// `$ref` fragment before it splits the pointer.
std::string PercentDecode(const std::string &text) {
    std::string result;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size()
            && std::isxdigit(static_cast<unsigned char>(text[i + 1]))
            && std::isxdigit(static_cast<unsigned char>(text[i + 2]))) {
            result += static_cast<char>(std::stoi(text.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            result += text[i];
        }
    }
    return result;
}

// The schema a local `$ref` such as "#/$defs/name" points to in `root`, or
// nullptr. Decodes and follows the JSON Pointer through objects and arrays,
// as xgrammar's resolver does.
const picojson::value *ResolveLocalRef(const picojson::value &root, const std::string &ref) {
    if (ref == "#") return &root;
    if (ref.compare(0, 2, "#/") != 0) return nullptr;
    const std::string pointer = PercentDecode(ref.substr(2));
    const picojson::value *current = &root;
    size_t start = 0;
    while (true) {
        const size_t end = pointer.find('/', start);
        std::string token =
            pointer.substr(start, end == std::string::npos ? std::string::npos : end - start);
        for (size_t at = 0; (at = token.find('~', at)) != std::string::npos; ++at) {
            if (at + 1 < token.size() && token[at + 1] == '1') token.replace(at, 2, "/");
            else if (at + 1 < token.size() && token[at + 1] == '0') token.replace(at, 2, "~");
        }
        if (current->is<picojson::object>()) {
            const auto &object = current->get<picojson::object>();
            const auto found = object.find(token);
            if (found == object.end()) return nullptr;
            current = &found->second;
        } else if (current->is<picojson::array>()) {
            const auto &array = current->get<picojson::array>();
            if (token.empty() || token.find_first_not_of("0123456789") != std::string::npos
                || token.size() > 9 || (token.size() > 1 && token[0] == '0')) {
                return nullptr;
            }
            const size_t index = std::stoul(token);
            if (index >= array.size()) return nullptr;
            current = &array[index];
        } else {
            return nullptr;
        }
        if (end == std::string::npos) return current;
        start = end + 1;
    }
}

// Whether xgrammar reads the `pattern` of `schema`. `$ref`, `const` and `enum`
// each take the whole schema before its type is looked at, and only a string
// has a pattern.
bool ReadsPattern(const picojson::object &schema) {
    if (schema.count("$ref") || schema.count("const") || schema.count("enum")) return false;
    const auto type = schema.find("type");
    return type == schema.end() || !type->second.is<std::string>()
        || type->second.get<std::string>() == "string";
}

// Throws UnsupportedPatternError for a lookaround in a `pattern` or a
// `patternProperties` key that xgrammar compiles from `schema`. Follows the
// keywords xgrammar compiles subschemas from and the local `$ref`s it
// resolves, so a pattern reached only through a reference is checked, and one
// in an unreferenced definition, an annotation or a keyword xgrammar ignores,
// such as `not`, is not. Walks with a work list, so a long chain of
// references costs neither stack nor quadratic time.
void RejectLookaroundPatterns(const picojson::value &root) {
    std::vector<const picojson::value *> pending{&root};
    std::unordered_set<const picojson::value *> visited;
    const auto walk = [&](const picojson::value &subschema) { pending.push_back(&subschema); };
    while (!pending.empty()) {
        const picojson::value &schema = *pending.back();
        pending.pop_back();
        if (!schema.is<picojson::object>() || !visited.insert(&schema).second) continue;
        const bool reads_pattern = ReadsPattern(schema.get<picojson::object>());
        for (const auto &[key, member] : schema.get<picojson::object>()) {
            if (key == "pattern" && member.is<std::string>()) {
                if (reads_pattern) ThrowIfLookaround(member.get<std::string>(), "pattern");
            } else if (key == "$ref" && member.is<std::string>()) {
                if (const auto *target = ResolveLocalRef(root, member.get<std::string>())) {
                    walk(*target);
                }
            } else if (key == "properties" || key == "patternProperties") {
                if (!member.is<picojson::object>()) continue;
                for (const auto &[name, subschema] : member.get<picojson::object>()) {
                    if (key == "patternProperties") ThrowIfLookaround(name, "patternProperties");
                    walk(subschema);
                }
            } else if (key == "allOf" || key == "anyOf" || key == "oneOf"
                       || key == "prefixItems" || key == "items") {
                if (member.is<picojson::array>()) {
                    for (const auto &subschema : member.get<picojson::array>()) walk(subschema);
                } else {
                    walk(member);
                }
            } else if (key == "additionalProperties" || key == "unevaluatedProperties"
                       || key == "unevaluatedItems" || key == "propertyNames") {
                walk(member);
            }
        }
    }
}

// The most levels of objects and arrays a JSON schema may nest. xgrammar's
// compile time grows with the cube of the depth, to about 7 seconds at 400
// levels and 53 at 800 in a debug build on an M4 Max, long before its
// recursion limit of 10,000.
constexpr size_t kMaxSchemaDepth = 256;

// The most bytes a key may have. The compile time grows with the length of a
// property name, up to 3.8 seconds at 4,096 bytes in a debug build on an M4 Max.
constexpr size_t kMaxSchemaKeyBytes = 4096;

// What a value inside a schema is: a schema, a map from names to schemas, or a
// value that xgrammar compiles only if a `$ref` points into it.
enum class SchemaPart { kSchema, kNames, kAnnotation };

struct PendingSchemaValue {
    const picojson::value *value;
    size_t depth;
    SchemaPart part;
};

// The part a member of an object is, given the part of the object.
SchemaPart PartOfMember(SchemaPart part, const std::string &key) {
    if (part == SchemaPart::kNames) return SchemaPart::kSchema;
    if (part == SchemaPart::kAnnotation) return part;
    for (const char *names :
         {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}) {
        if (key == names) return SchemaPart::kNames;
    }
    return key == "examples" || key == "default" ? SchemaPart::kAnnotation : part;
}

// Whether `ref` can only point to the whole schema or to a named definition.
// xgrammar percent-decodes a reference before it splits it, so one with a `%`
// may have more parts than it shows.
bool PointsToDefinition(const std::string &ref) {
    if (ref == "#") return true;
    for (const char *prefix : {"#/$defs/", "#/definitions/"}) {
        const std::string start = prefix;
        if (ref.compare(0, start.size(), start) == 0) {
            return ref.find_first_of("/%", start.size()) == std::string::npos;
        }
    }
    return false;
}

// Throws UnsupportedSchemaError when `schema` nests objects and arrays deeper
// than `kMaxSchemaDepth` or has a key longer than `kMaxSchemaKeyBytes`. The
// keys of an example or a default value are no property names, so they count
// only when the schema has a `$ref` that may point to them.
void RejectDeepSchema(const picojson::value &schema) {
    const auto reject_long_key = [] {
        throw UnsupportedSchemaError(
            "The schema has a key longer than " + std::to_string(kMaxSchemaKeyBytes) + " bytes"
        );
    };
    bool has_long_annotation_key = false;
    bool has_other_ref = false;
    std::vector<PendingSchemaValue> pending{{&schema, 1, SchemaPart::kSchema}};
    while (!pending.empty()) {
        const auto [value, depth, part] = pending.back();
        pending.pop_back();
        const bool is_array = value->is<picojson::array>();
        if (!is_array && !value->is<picojson::object>()) continue;
        if (depth > kMaxSchemaDepth) {
            throw UnsupportedSchemaError(
                "The schema nests deeper than " + std::to_string(kMaxSchemaDepth) + " levels"
            );
        }
        if (is_array) {
            for (const auto &item : value->get<picojson::array>()) {
                pending.push_back({&item, depth + 1, part});
            }
        } else {
            for (const auto &member : value->get<picojson::object>()) {
                if (member.first.size() > kMaxSchemaKeyBytes) {
                    if (part != SchemaPart::kAnnotation) reject_long_key();
                    has_long_annotation_key = true;
                }
                if (member.first == "$ref" && member.second.is<std::string>()) {
                    has_other_ref |= !PointsToDefinition(member.second.get<std::string>());
                }
                pending.push_back({&member.second, depth + 1, PartOfMember(part, member.first)});
            }
        }
    }
    if (has_long_annotation_key && has_other_ref) reject_long_key();
}

// What a JSON schema must pass before xgrammar compiles it.
void CheckSchema(const picojson::value &schema) {
    RejectDeepSchema(schema);
    RejectLookaroundPatterns(schema);
}

// Applies CheckSchema to every `json_schema` of a structural
// tag, the same checks to the pattern of every `regex` format, and
// RejectUnsupportedGrammar to every EBNF `grammar` format. Refuses a `grammar`
// format in the Lark syntax.
void RejectLookaroundPatternsInTag(const picojson::value &tag) {
    if (tag.is<picojson::array>()) {
        for (const auto &item : tag.get<picojson::array>()) RejectLookaroundPatternsInTag(item);
        return;
    }
    if (!tag.is<picojson::object>()) return;
    const auto &object = tag.get<picojson::object>();
    const auto type = object.find("type");
    const std::string format = type != object.end() && type->second.is<std::string>()
        ? type->second.get<std::string>()
        : "";
    const auto pattern = object.find("pattern");
    if (format == "regex" && pattern != object.end() && pattern->second.is<std::string>()) {
        ThrowIfLookaround(pattern->second.get<std::string>(), "pattern");
    }
    const auto grammar = object.find("grammar");
    const auto syntax = object.find("syntax");
    const bool is_lark = syntax != object.end() && syntax->second.is<std::string>()
        && syntax->second.get<std::string>() == "lark";
    if (format == "grammar" && is_lark) {
        // A Lark grammar embeds schemas in `%json` and regular expressions in
        // `/.../`, and xgrammar exposes neither to check them: a lookahead in
        // such a schema is dropped, and `/a{4294967297}/` matches one "a".
        throw UnsupportedGrammarError("The Lark syntax of a grammar format is not supported");
    }
    if (format == "grammar" && grammar != object.end() && grammar->second.is<std::string>()) {
        RejectUnsupportedGrammar(grammar->second.get<std::string>(), "root");
    }
    for (const auto &[key, member] : object) {
        if (key == "json_schema") {
            CheckSchema(member);
        } else {
            RejectLookaroundPatternsInTag(member);
        }
    }
}

// Parses `json` with xgrammar's depth limit and passes it to `check`.
// Leaves JSON that is malformed or nested too deeply to xgrammar, which
// rejects it with its own message.
template <typename Check>
void CheckParsedJSON(const std::string &json, Check &&check) {
    picojson::value value;
    if (xgrammar::ParseJSON(value, json).empty()) check(value);
}

template <typename XGWrapper, typename Factory>
XGStatus CompileSchemaInto(
    const char *schema_json,
    XGWrapper **out_wrapper,
    XGStatus default_error,
    Factory &&factory
) {
    if (out_wrapper == nullptr) return XG_ERR_INTERNAL;
    if (schema_json == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(default_error, [&]() -> XGStatus {
        *out_wrapper = new XGWrapper{
            OnCompileStack([&] {
                std::string schema(schema_json);
                CheckParsedJSON(schema, [](const picojson::value &value) { CheckSchema(value); });
                return factory(schema);
            })
        };
        return XG_OK;
    });
}

// Build a DLTensor view over a caller-owned int32 bitmask buffer in
// the exact shape xgrammar's matcher APIs expect: 1-D, CPU, compact,
// dtype from xgrammar::GetBitmaskDLType(). The returned tensor aliases
// both `data` and `shape_storage`; both must outlive every xgrammar
// call that reads or writes through the tensor.
DLTensor MakeBitmaskTensor(int32_t *data, int64_t *shape_storage) {
    DLTensor tensor{};
    tensor.data = data;
    tensor.device = DLDevice{kDLCPU, 0};
    tensor.ndim = 1;
    tensor.dtype = xgrammar::GetBitmaskDLType();
    tensor.shape = shape_storage;
    tensor.strides = nullptr;
    tensor.byte_offset = 0;
    return tensor;
}

// Unified rejection handling for xgrammar matcher operations that
// return bool (true = accepted; false = rejected by grammar). Every
// such operation -- AcceptToken today, AcceptString / BatchAcceptToken
// / similar paths added later -- maps the bool the same way, so
// the mapping lives in exactly one place. Callers that also need to
// handle exceptions wrap the call in WithExceptionBoundary; this
// helper is orthogonal.
XGStatus StatusFromAcceptance(bool accepted) {
    return accepted ? XG_OK : XG_ERR_INVALID_ARG;
}
}  // namespace

struct XGTokenizerInfo {
    xgrammar::TokenizerInfo inner;
};

struct XGGrammar {
    xgrammar::Grammar inner;
};

struct XGGrammarCompiler {
    xgrammar::GrammarCompiler inner;
    // The compiler keeps no public accessor for its tokenizer; structural
    // tags need it to resolve `token` elements.
    xgrammar::TokenizerInfo tokenizer_info;
};

struct XGCompiledGrammar {
    xgrammar::CompiledGrammar inner;
};

struct XGMatcher {
    xgrammar::GrammarMatcher inner;
};

extern "C" {

const char *xg_version(void) { return kXGrammarVersion; }

const char *xg_last_error_message(void) {
    if (g_last_error_message.empty()) return nullptr;
    return g_last_error_message.c_str();
}

XGStatus xg_tokenizer_info_new(
    const char *const *vocab,
    size_t vocab_count,
    XGVocabType vocab_type,
    const int32_t *stop_token_ids,
    size_t stop_token_ids_count,
    XGTokenizerInfo **out_info
) {
    // Fast-fail nullptr arg checks stay outside the boundary -- they
    // never throw and keeping them here makes the boundary body a pure
    // xgrammar interaction.
    if (out_info == nullptr) return XG_ERR_INTERNAL;
    if (vocab == nullptr && vocab_count != 0) return XG_ERR_INTERNAL;
    if (stop_token_ids == nullptr && stop_token_ids_count != 0) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        std::vector<std::string> encoded_vocab;
        encoded_vocab.reserve(vocab_count);
        for (size_t i = 0; i < vocab_count; ++i) {
            const char *entry = vocab[i];
            if (entry == nullptr) {
                return XG_ERR_INTERNAL;
            }
            encoded_vocab.emplace_back(entry);
        }

        std::optional<std::vector<int32_t>> stop_tokens;
        if (stop_token_ids_count > 0) {
            stop_tokens = std::vector<int32_t>(
                stop_token_ids, stop_token_ids + stop_token_ids_count
            );
        }

        xgrammar::TokenizerInfo info(
            encoded_vocab,
            MapVocabType(vocab_type),
            /*vocab_size=*/std::nullopt,
            stop_tokens,
            /*add_prefix_space=*/false
        );

        *out_info = new XGTokenizerInfo{std::move(info)};
        return XG_OK;
    });
}

void xg_tokenizer_info_free(XGTokenizerInfo *info) {
    // `delete nullptr` is well-defined, but guarding makes the intent
    // obvious and documents the null-safety contract in the header.
    if (info == nullptr) return;
    delete info;
}

XGStatus xg_grammar_from_json_schema(
    const char *schema_json,
    XGGrammar **out_grammar
) {
    return CompileSchemaInto(
        schema_json,
        out_grammar,
        XG_ERR_INVALID_JSON_SCHEMA,
        [](const std::string &s) { return xgrammar::Grammar::FromJSONSchema(s); }
    );
}

void xg_grammar_free(XGGrammar *grammar) {
    if (grammar == nullptr) return;
    delete grammar;
}

XGStatus xg_grammar_compiler_new(
    XGTokenizerInfo *tokenizer_info,
    XGGrammarCompiler **out_compiler
) {
    if (out_compiler == nullptr) return XG_ERR_INTERNAL;
    if (tokenizer_info == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        xgrammar::GrammarCompiler compiler(tokenizer_info->inner);
        *out_compiler = new XGGrammarCompiler{std::move(compiler), tokenizer_info->inner};
        return XG_OK;
    });
}

void xg_grammar_compiler_free(XGGrammarCompiler *compiler) {
    if (compiler == nullptr) return;
    delete compiler;
}

XGStatus xg_compile_json_schema(
    XGGrammarCompiler *compiler,
    const char *schema_json,
    XGCompiledGrammar **out_compiled
) {
    return xg_compile_json_schema_with_whitespace(
        compiler, schema_json, 1, out_compiled
    );
}

XGStatus xg_compile_json_schema_with_whitespace(
    XGGrammarCompiler *compiler,
    const char *schema_json,
    int32_t any_whitespace,
    XGCompiledGrammar **out_compiled
) {
    if (compiler == nullptr) return XG_ERR_INTERNAL;
    return CompileSchemaInto(
        schema_json,
        out_compiled,
        XG_ERR_INVALID_JSON_SCHEMA,
        [&](const std::string &s) {
            return compiler->inner.CompileJSONSchema(s, any_whitespace != 0);
        }
    );
}

void xg_compiled_grammar_free(XGCompiledGrammar *compiled) {
    if (compiled == nullptr) return;
    delete compiled;
}

XGStatus xg_compile_grammar_from_ebnf(
    XGGrammarCompiler *compiler,
    const char *ebnf_text,
    const char *root_rule_name,
    XGCompiledGrammar **out_compiled
) {
    if (compiler == nullptr) return XG_ERR_INTERNAL;
    if (ebnf_text == nullptr) return XG_ERR_INTERNAL;
    if (out_compiled == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        std::string ebnf(ebnf_text);
        // Default to xgrammar's built-in "root" if the caller does not
        // override. An empty string is treated as "no override" so Swift
        // callers that pass `nil` via a zero-length C string see the
        // same defaulted behavior as `nullptr`.
        std::string root = (root_rule_name != nullptr && *root_rule_name != '\0')
            ? std::string(root_rule_name)
            : std::string("root");
        *out_compiled = new XGCompiledGrammar{OnCompileStack([&] {
            RejectUnsupportedGrammar(ebnf, root);
            return compiler->inner.CompileGrammar(xgrammar::Grammar::FromEBNF(ebnf, root));
        })};
        return XG_OK;
    });
}

XGStatus xg_compile_structural_tag(
    XGGrammarCompiler *compiler,
    const char *structural_tag_json,
    XGCompiledGrammar **out_compiled
) {
    if (compiler == nullptr) return XG_ERR_INTERNAL;
    if (structural_tag_json == nullptr) return XG_ERR_INTERNAL;
    if (out_compiled == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        // Parse and compile on one compile thread. The tokenizer resolves
        // `token` elements of the tag to their ids.
        using Outcome = std::variant<xgrammar::CompiledGrammar, xgrammar::StructuralTagError>;
        Outcome outcome = OnCompileStack([&]() -> Outcome {
            CheckParsedJSON(std::string(structural_tag_json), [](const picojson::value &value) {
                RejectLookaroundPatternsInTag(value);
            });
            auto parsed = xgrammar::Grammar::FromStructuralTag(
                std::string(structural_tag_json), compiler->tokenizer_info);
            if (auto *error = std::get_if<xgrammar::StructuralTagError>(&parsed)) {
                return *error;
            }
            return compiler->inner.CompileGrammar(std::get<xgrammar::Grammar>(parsed));
        });
        // The error arm is itself a `std::variant` over three exception
        // types (InvalidJSONError, InvalidJSONSchemaError,
        // InvalidStructuralTagError); visit it so we pick the right
        // discriminated status for each case, matching how
        // `kExceptionMappings` routes the same types when they throw from
        // the JSON-schema compile path.
        if (auto *error_variant = std::get_if<xgrammar::StructuralTagError>(&outcome)) {
            return std::visit(
                [](const auto &err) -> XGStatus {
                    SetLastErrorMessage(err.what());
                    using E = std::decay_t<decltype(err)>;
                    if constexpr (std::is_same_v<E, xgrammar::InvalidJSONError>) {
                        return XG_ERR_INVALID_JSON;
                    } else if constexpr (std::is_same_v<E, xgrammar::InvalidJSONSchemaError>) {
                        return XG_ERR_INVALID_JSON_SCHEMA;
                    } else {
                        return XG_ERR_INVALID_STRUCTURAL_TAG;
                    }
                },
                *error_variant
            );
        }
        *out_compiled = new XGCompiledGrammar{
            std::move(std::get<xgrammar::CompiledGrammar>(outcome))
        };
        return XG_OK;
    });
}

int32_t xg_bitmask_size(int32_t vocab_size) {
    return xgrammar::GetBitmaskSize(vocab_size);
}

XGStatus xg_matcher_new(
    XGCompiledGrammar *compiled,
    XGMatcher **out_matcher
) {
    if (out_matcher == nullptr) return XG_ERR_INTERNAL;
    if (compiled == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        xgrammar::GrammarMatcher matcher(compiled->inner);
        *out_matcher = new XGMatcher{std::move(matcher)};
        return XG_OK;
    });
}

void xg_matcher_free(XGMatcher *matcher) {
    if (matcher == nullptr) return;
    delete matcher;
}

XGStatus xg_matcher_fill_next_token_bitmask(
    XGMatcher *matcher,
    int32_t *bitmask,
    size_t bitmask_words,
    int32_t vocab_size,
    int32_t *out_needs_apply
) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;
    if (bitmask == nullptr) return XG_ERR_INTERNAL;
    if (vocab_size < 0) return XG_ERR_INTERNAL;

    const int32_t expected_words = xgrammar::GetBitmaskSize(vocab_size);
    if (expected_words < 0) return XG_ERR_INTERNAL;
    if (bitmask_words != static_cast<size_t>(expected_words)) {
        return XG_ERR_INTERNAL;
    }

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        int64_t shape = static_cast<int64_t>(bitmask_words);
        DLTensor tensor = MakeBitmaskTensor(bitmask, &shape);

        bool needs_apply = matcher->inner.FillNextTokenBitmask(&tensor);
        if (out_needs_apply != nullptr) {
            *out_needs_apply = needs_apply ? 1 : 0;
        }
        return XG_OK;
    });
}

XGStatus xg_matcher_accept_token(XGMatcher *matcher, int32_t token_id) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        return StatusFromAcceptance(matcher->inner.AcceptToken(token_id));
    });
}

XGStatus xg_matcher_rollback(XGMatcher *matcher, int32_t num_tokens) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;
    if (num_tokens < 0) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        matcher->inner.Rollback(static_cast<int>(num_tokens));
        return XG_OK;
    });
}

XGStatus xg_matcher_is_terminated(XGMatcher *matcher, int32_t *out_is_terminated) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;
    if (out_is_terminated == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        *out_is_terminated = matcher->inner.IsTerminated() ? 1 : 0;
        return XG_OK;
    });
}

XGStatus xg_matcher_find_jump_forward_string(
    XGMatcher *matcher,
    const char **out_ptr,
    size_t *out_length
) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;
    if (out_ptr == nullptr) return XG_ERR_INTERNAL;
    if (out_length == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        g_jump_forward_buffer = matcher->inner.FindJumpForwardString();
        *out_ptr = g_jump_forward_buffer.data();
        *out_length = g_jump_forward_buffer.size();
        return XG_OK;
    });
}

XGStatus xg_matcher_fork(XGMatcher *matcher, XGMatcher **out_matcher) {
    if (matcher == nullptr) return XG_ERR_INTERNAL;
    if (out_matcher == nullptr) return XG_ERR_INTERNAL;
    SetLastErrorMessage("xg_matcher_fork: matcher cloning is unsupported by this shim");
    return XG_ERR_INTERNAL;
}

XGStatus xg_compile_thread_info(size_t *out_stack_size, int32_t *out_qos_class) {
    if (out_stack_size == nullptr) return XG_ERR_INTERNAL;
    if (out_qos_class == nullptr) return XG_ERR_INTERNAL;

    return WithExceptionBoundary(XG_ERR_INTERNAL, [&]() -> XGStatus {
        auto info = OnCompileStack([] {
#if defined(__APPLE__)
            return std::make_pair(
                pthread_get_stacksize_np(pthread_self()),
                static_cast<int32_t>(qos_class_self())
            );
#else
            size_t stack_size = 0;
            pthread_attr_t attributes;
            if (pthread_getattr_np(pthread_self(), &attributes) == 0) {
                pthread_attr_getstacksize(&attributes, &stack_size);
                pthread_attr_destroy(&attributes);
            }
            return std::make_pair(stack_size, int32_t{0});
#endif
        });
        *out_stack_size = info.first;
        *out_qos_class = info.second;
        return XG_OK;
    });
}

}  // extern "C"

#pragma clang diagnostic pop
