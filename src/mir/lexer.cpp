#include <brass/mir/lexer.hpp>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <string>
#include <ostream>

namespace brass {

std::string_view token_kind_name(TokenKind kind) noexcept {
    switch (kind) {
        case TokenKind::Eof: return "EOF";
        case TokenKind::Invalid: return "invalid";
        case TokenKind::Kw_func: return "func";
        case TokenKind::Kw_extern: return "extern";
        case TokenKind::Kw_module: return "module";
        case TokenKind::Kw_resume_table: return "resume_table";
        case TokenKind::Kw_entry: return "entry";
        case TokenKind::Kw_ret: return "ret";
        case TokenKind::Kw_br: return "br";
        case TokenKind::Kw_br_if: return "br_if";
        case TokenKind::Kw_guard: return "guard";
        case TokenKind::Kw_resume_point: return "resume_point";
        case TokenKind::Kw_safepoint: return "safepoint";
        case TokenKind::Kw_unreachable: return "unreachable";
        case TokenKind::Kw_i8: return "i8";
        case TokenKind::Kw_i16: return "i16";
        case TokenKind::Kw_i32: return "i32";
        case TokenKind::Kw_i64: return "i64";
        case TokenKind::Kw_f16: return "f16";
        case TokenKind::Kw_bf16: return "bf16";
        case TokenKind::Kw_f32: return "f32";
        case TokenKind::Kw_f64: return "f64";
        case TokenKind::Kw_ptr: return "ptr";
        case TokenKind::Kw_gcref: return "gcref";
        case TokenKind::Kw_tagged: return "tagged";
        case TokenKind::Kw_void: return "void";
        case TokenKind::Kw_i8x16: return "i8x16";
        case TokenKind::Kw_i16x8: return "i16x8";
        case TokenKind::Kw_f32x4: return "f32x4";
        case TokenKind::Kw_f64x2: return "f64x2";
        case TokenKind::Kw_i32x4: return "i32x4";
        case TokenKind::Kw_i64x2: return "i64x2";
        case TokenKind::Kw_f32x8: return "f32x8";
        case TokenKind::Kw_f64x4: return "f64x4";
        case TokenKind::Kw_i32x8: return "i32x8";
        case TokenKind::Kw_i64x4: return "i64x4";
        case TokenKind::Ident: return "identifier";
        case TokenKind::ValueIdent: return "value identifier";
        case TokenKind::SymbolIdent: return "symbol identifier";
        case TokenKind::IntLiteral: return "integer literal";
        case TokenKind::FloatLiteral: return "float literal";
        case TokenKind::StringLiteral: return "string literal";
        case TokenKind::LParen: return "(";
        case TokenKind::RParen: return ")";
        case TokenKind::LBrace: return "{";
        case TokenKind::RBrace: return "}";
        case TokenKind::LBracket: return "[";
        case TokenKind::RBracket: return "]";
        case TokenKind::Comma: return ",";
        case TokenKind::Colon: return ":";
        case TokenKind::Arrow: return "->";
        case TokenKind::Equal: return "=";
    }
    return "unknown";
}

std::ostream& operator<<(std::ostream& os, TokenKind kind) {
    return os << token_kind_name(kind);
}

Lexer::Lexer(std::string_view source, std::string_view filename) noexcept
    : source_(source), filename_(filename), cursor_(0), line_(1), col_(1) {}

SourceLocation Lexer::current_location() const noexcept {
    return SourceLocation(std::string(filename_), line_, col_);
}

char Lexer::peek() const noexcept {
    if (cursor_ >= source_.size()) return '\0';
    return source_[cursor_];
}

char Lexer::peek(size_t offset) const noexcept {
    if (cursor_ + offset >= source_.size()) return '\0';
    return source_[cursor_ + offset];
}

char Lexer::advance() noexcept {
    if (cursor_ >= source_.size()) return '\0';
    char c = source_[cursor_++];
    if (c == '\n') {
        line_++;
        col_ = 1;
    } else {
        col_++;
    }
    return c;
}

bool Lexer::is_at_end() const noexcept {
    return cursor_ >= source_.size();
}

void Lexer::skip_whitespace_and_comments() {
    while (!is_at_end()) {
        char c = peek();
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            advance();
        } else if (c == ';') {
            // Line comment with ';'
            while (!is_at_end() && peek() != '\n') {
                advance();
            }
        } else if (c == '/' && peek(1) == '/') {
            // Line comment with '//'
            advance();
            advance();
            while (!is_at_end() && peek() != '\n') {
                advance();
            }
        } else {
            break;
        }
    }
}

Token Lexer::peek_token() {
    if (!has_peeked_) {
        peeked_token_ = next_token();
        has_peeked_ = true;
    }
    return peeked_token_;
}

Token Lexer::next_token() {
    if (has_peeked_) {
        has_peeked_ = false;
        return peeked_token_;
    }

    skip_whitespace_and_comments();

    if (is_at_end()) {
        Token tok;
        tok.kind = TokenKind::Eof;
        tok.text = "";
        tok.location = current_location();
        return tok;
    }

    SourceLocation loc = current_location();
    char c = peek();

    // Check punctuation
    if (c == '(') { advance(); return Token{TokenKind::LParen, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == ')') { advance(); return Token{TokenKind::RParen, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == '{') { advance(); return Token{TokenKind::LBrace, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == '}') { advance(); return Token{TokenKind::RBrace, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == '[') { advance(); return Token{TokenKind::LBracket, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == ']') { advance(); return Token{TokenKind::RBracket, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == ',') { advance(); return Token{TokenKind::Comma, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == ':') { advance(); return Token{TokenKind::Colon, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }
    if (c == '=') { advance(); return Token{TokenKind::Equal, source_.substr(cursor_ - 1, 1), loc, 0, 0.0}; }

    if (c == '-' && peek(1) == '>') {
        advance();
        advance();
        return Token{TokenKind::Arrow, source_.substr(cursor_ - 2, 2), loc, 0, 0.0};
    }

    if (c == '-' && peek(1) == 'i' && peek(2) == 'n' && peek(3) == 'f') {
        size_t start = cursor_;
        advance(); advance(); advance(); advance();
        if (peek() == 'i' && peek(1) == 'n' && peek(2) == 'i' && peek(3) == 't' && peek(4) == 'y') {
            for (int i = 0; i < 5; ++i) advance();
        }
        std::string_view text = source_.substr(start, cursor_ - start);
        return Token{TokenKind::FloatLiteral, text, loc, 0, -HUGE_VAL};
    }

    if (c == '-' && peek(1) == 'n' && peek(2) == 'a' && peek(3) == 'n') {
        size_t start = cursor_;
        advance(); advance(); advance(); advance();
        std::string_view text = source_.substr(start, cursor_ - start);
        return Token{TokenKind::FloatLiteral, text, loc, 0, -std::nan("")};
    }

    if (c == '%') {
        return scan_value_identifier();
    }

    if (c == '@') {
        return scan_symbol_identifier();
    }

    if (c == '"') {
        return scan_string_literal();
    }

    if (std::isdigit(static_cast<unsigned char>(c)) || (c == '-' && (std::isdigit(static_cast<unsigned char>(peek(1))) || (peek(1) == '.' && std::isdigit(static_cast<unsigned char>(peek(2))))))) {
        return scan_number_or_minus();
    }

    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
        return scan_identifier_or_keyword();
    }

    // Unrecognized character
    advance();
    return Token{TokenKind::Invalid, source_.substr(cursor_ - 1, 1), loc, 0, 0.0};
}

Token Lexer::scan_value_identifier() {
    SourceLocation loc = current_location();
    size_t start = cursor_;
    advance(); // Consume '%'

    while (!is_at_end()) {
        char c = peek();
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.') {
            advance();
        } else {
            break;
        }
    }

    std::string_view text = source_.substr(start, cursor_ - start);
    return Token{TokenKind::ValueIdent, text, loc, 0, 0.0};
}

Token Lexer::scan_symbol_identifier() {
    SourceLocation loc = current_location();
    size_t start = cursor_;
    advance(); // Consume '@'

    // Quoted form `@"..."` for names outside the bare charset; the token
    // text keeps the quotes and the parser unescapes it.
    if (!is_at_end() && peek() == '"') {
        advance(); // opening quote
        while (!is_at_end() && peek() != '"') {
            if (peek() == '\\') advance();
            if (!is_at_end()) advance();
        }
        if (is_at_end()) {
            return Token{TokenKind::Invalid, source_.substr(start, cursor_ - start), loc, 0, 0.0};
        }
        advance(); // closing quote
        return Token{TokenKind::SymbolIdent, source_.substr(start, cursor_ - start), loc, 0, 0.0};
    }

    while (!is_at_end()) {
        char c = peek();
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-') {
            advance();
        } else {
            break;
        }
    }

    std::string_view text = source_.substr(start, cursor_ - start);
    return Token{TokenKind::SymbolIdent, text, loc, 0, 0.0};
}

Token Lexer::scan_string_literal() {
    SourceLocation loc = current_location();
    size_t start = cursor_;
    advance(); // Consume opening quote '"'

    while (!is_at_end() && peek() != '"') {
        if (peek() == '\\' && !is_at_end()) {
            advance();
        }
        advance();
    }

    if (!is_at_end() && peek() == '"') {
        advance(); // Consume closing quote '"'
    }

    std::string_view text = source_.substr(start, cursor_ - start);
    return Token{TokenKind::StringLiteral, text, loc, 0, 0.0};
}

Token Lexer::scan_identifier_or_keyword() {
    SourceLocation loc = current_location();
    size_t start = cursor_;

    while (!is_at_end()) {
        char c = peek();
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.') {
            advance();
        } else {
            break;
        }
    }

    std::string_view text = source_.substr(start, cursor_ - start);

    // Check special float values
    if (text == "nan") {
        return Token{TokenKind::FloatLiteral, text, loc, 0, std::nan("")};
    }
    if (text == "inf" || text == "infinity") {
        return Token{TokenKind::FloatLiteral, text, loc, 0, HUGE_VAL};
    }

    // Check keywords
    if (text == "func") return Token{TokenKind::Kw_func, text, loc, 0, 0.0};
    if (text == "extern") return Token{TokenKind::Kw_extern, text, loc, 0, 0.0};
    if (text == "module") return Token{TokenKind::Kw_module, text, loc, 0, 0.0};
    if (text == "resume_table") return Token{TokenKind::Kw_resume_table, text, loc, 0, 0.0};
    if (text == "entry") return Token{TokenKind::Kw_entry, text, loc, 0, 0.0};
    if (text == "ret") return Token{TokenKind::Kw_ret, text, loc, 0, 0.0};
    if (text == "br") return Token{TokenKind::Kw_br, text, loc, 0, 0.0};
    if (text == "br_if") return Token{TokenKind::Kw_br_if, text, loc, 0, 0.0};
    if (text == "guard") return Token{TokenKind::Kw_guard, text, loc, 0, 0.0};
    if (text == "resume_point") return Token{TokenKind::Kw_resume_point, text, loc, 0, 0.0};
    if (text == "safepoint") return Token{TokenKind::Kw_safepoint, text, loc, 0, 0.0};
    if (text == "unreachable") return Token{TokenKind::Kw_unreachable, text, loc, 0, 0.0};

    // Types
    if (text == "i8") return Token{TokenKind::Kw_i8, text, loc, 0, 0.0};
    if (text == "i16") return Token{TokenKind::Kw_i16, text, loc, 0, 0.0};
    if (text == "i32") return Token{TokenKind::Kw_i32, text, loc, 0, 0.0};
    if (text == "i64") return Token{TokenKind::Kw_i64, text, loc, 0, 0.0};
    if (text == "f16") return Token{TokenKind::Kw_f16, text, loc, 0, 0.0};
    if (text == "bf16") return Token{TokenKind::Kw_bf16, text, loc, 0, 0.0};
    if (text == "f32") return Token{TokenKind::Kw_f32, text, loc, 0, 0.0};
    if (text == "f64") return Token{TokenKind::Kw_f64, text, loc, 0, 0.0};
    if (text == "ptr") return Token{TokenKind::Kw_ptr, text, loc, 0, 0.0};
    if (text == "gcref") return Token{TokenKind::Kw_gcref, text, loc, 0, 0.0};
    if (text == "tagged") return Token{TokenKind::Kw_tagged, text, loc, 0, 0.0};
    if (text == "void") return Token{TokenKind::Kw_void, text, loc, 0, 0.0};
    if (text == "i8x16") return Token{TokenKind::Kw_i8x16, text, loc, 0, 0.0};
    if (text == "i16x8") return Token{TokenKind::Kw_i16x8, text, loc, 0, 0.0};
    if (text == "f32x4") return Token{TokenKind::Kw_f32x4, text, loc, 0, 0.0};
    if (text == "f64x2") return Token{TokenKind::Kw_f64x2, text, loc, 0, 0.0};
    if (text == "i32x4") return Token{TokenKind::Kw_i32x4, text, loc, 0, 0.0};
    if (text == "i64x2") return Token{TokenKind::Kw_i64x2, text, loc, 0, 0.0};
    if (text == "f32x8") return Token{TokenKind::Kw_f32x8, text, loc, 0, 0.0};
    if (text == "f64x4") return Token{TokenKind::Kw_f64x4, text, loc, 0, 0.0};
    if (text == "i32x8") return Token{TokenKind::Kw_i32x8, text, loc, 0, 0.0};
    if (text == "i64x4") return Token{TokenKind::Kw_i64x4, text, loc, 0, 0.0};

    return Token{TokenKind::Ident, text, loc, 0, 0.0};
}

Token Lexer::scan_number_or_minus() {
    SourceLocation loc = current_location();
    size_t start = cursor_;

    if (peek() == '-') {
        advance();
    }

    bool is_hex = false;
    if (peek() == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
        is_hex = true;
        advance();
        advance();
    }

    bool is_float = false;

    if (is_hex) {
        // Hexadecimal integer or hex float (e.g. 0x1.5p+3)
        while (!is_at_end()) {
            char c = peek();
            if (std::isxdigit(static_cast<unsigned char>(c))) {
                advance();
            } else if (c == '.') {
                is_float = true;
                advance();
            } else if (c == 'p' || c == 'P') {
                is_float = true;
                advance();
                if (peek() == '+' || peek() == '-') {
                    advance();
                }
            } else {
                break;
            }
        }
    } else {
        // Decimal integer or decimal float
        while (!is_at_end()) {
            char c = peek();
            if (std::isdigit(static_cast<unsigned char>(c))) {
                advance();
            } else if (c == '.') {
                // Ensure dot is part of number and not something else
                is_float = true;
                advance();
            } else if (c == 'e' || c == 'E') {
                is_float = true;
                advance();
                if (peek() == '+' || peek() == '-') {
                    advance();
                }
            } else {
                break;
            }
        }
    }

    std::string_view text = source_.substr(start, cursor_ - start);
    std::string str(text);

    if (is_float) {
        char* endptr = nullptr;
        double fval = std::strtod(str.c_str(), &endptr);
        return Token{TokenKind::FloatLiteral, text, loc, 0, fval};
    } else {
        // Accumulate the magnitude digit by digit so an overflowing literal
        // is flagged rather than saturated (strtoll clamps to INT64_MAX).
        const bool negative = !str.empty() && str[0] == '-';
        size_t digits = negative ? 1 : 0;
        if (is_hex) digits += 2;
        const uint64_t base = is_hex ? 16 : 10;
        uint64_t mag = 0;
        bool overflow = false;
        for (size_t i = digits; i < str.size(); ++i) {
            const char c = str[i];
            uint64_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
            else d = static_cast<uint64_t>(c - 'A' + 10);
            if (mag > (UINT64_MAX - d) / base) {
                overflow = true;
                break;
            }
            mag = mag * base + d;
        }
        // The most negative literal is -2^63.
        if (negative && mag > (uint64_t{1} << 63)) overflow = true;
        const int64_t ival = overflow ? 0 : static_cast<int64_t>(negative ? (uint64_t{0} - mag) : mag);
        Token tok{TokenKind::IntLiteral, text, loc, ival, static_cast<double>(ival)};
        tok.int_magnitude = mag;
        tok.int_negative = negative;
        tok.int_hex = is_hex;
        tok.int_overflow = overflow;
        return tok;
    }
}

bool Lexer::is_block_header_ahead() const noexcept {
    size_t pos = cursor_;
    // Skip identifier characters if cursor is not at end of token
    if (!has_peeked_) {
        while (pos < source_.size() && (std::isalnum(static_cast<unsigned char>(source_[pos])) || source_[pos] == '_' || source_[pos] == '.')) {
            pos++;
        }
    }

    auto skip_ws_comments = [&]() {
        while (pos < source_.size()) {
            char c = source_[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                pos++;
            } else if (c == ';' || (c == '/' && pos + 1 < source_.size() && source_[pos + 1] == '/')) {
                while (pos < source_.size() && source_[pos] != '\n') {
                    pos++;
                }
            } else {
                break;
            }
        }
    };
    auto consume_cold_before_colon = [&]() {
        if (pos + 4 <= source_.size() && source_.compare(pos, 4, "cold") == 0) {
            size_t after = pos + 4;
            bool ident_end = (after >= source_.size()) ||
                             !(std::isalnum(static_cast<unsigned char>(source_[after])) || source_[after] == '_' ||
                               source_[after] == '.');
            if (ident_end) {
                pos = after;
                skip_ws_comments();
            }
        }
    };

    skip_ws_comments();
    consume_cold_before_colon();

    if (pos < source_.size() && source_[pos] == ':') {
        return true;
    }

    if (pos < source_.size() && source_[pos] == '(') {
        int depth = 0;
        while (pos < source_.size()) {
            if (source_[pos] == '(') depth++;
            else if (source_[pos] == ')') {
                depth--;
                if (depth == 0) {
                    pos++;
                    break;
                }
            }
            pos++;
        }

        skip_ws_comments();
        consume_cold_before_colon();

        if (pos < source_.size() && source_[pos] == ':') {
            return true;
        }
    }

    return false;
}

} // namespace brass
