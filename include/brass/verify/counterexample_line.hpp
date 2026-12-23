#pragma once

// A failed check as one line of JSON on stderr, for programs that read a test's
// output: bro's scripts/verify-formal.sh --json gathers these lines from every
// gate. What people read is printed beside it by whoever failed.
//
//   FORMAL_COUNTEREXAMPLE_JSON: {"kind":"check-failure","summary":"...","file":"...","line":12}

#include <cstdio>
#include <string>
#include <string_view>

namespace brass::verify {

struct CounterexampleLine {
    std::string_view kind;      ///< what sort of failure: "check-failure", "oracle-failure", ...
    std::string_view summary;   ///< what was expected and what came
    std::string_view name = {}; ///< the test, scenario or suite it is of
    std::string_view file = {};
    int line = 0;
};

inline void append_json_string(std::string& out, std::string_view s) {
    out += '"';
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += ch;
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += ch;
        }
    }
    out += '"';
}

inline std::string counterexample_line(const CounterexampleLine& c) {
    std::string out = "FORMAL_COUNTEREXAMPLE_JSON: {\"kind\":";
    append_json_string(out, c.kind);
    out += ",\"summary\":";
    append_json_string(out, c.summary);
    if (!c.name.empty()) {
        out += ",\"name\":";
        append_json_string(out, c.name);
    }
    if (!c.file.empty()) {
        out += ",\"file\":";
        append_json_string(out, c.file);
    }
    if (c.line > 0) out += ",\"line\":" + std::to_string(c.line);
    out += "}\n";
    return out;
}

/// Written whole, so that lines of several threads stay lines.
inline void print_counterexample_line(const CounterexampleLine& c) {
    const std::string line = counterexample_line(c);
    std::fflush(stdout);
    std::fwrite(line.data(), 1, line.size(), stderr);
}

} // namespace brass::verify
