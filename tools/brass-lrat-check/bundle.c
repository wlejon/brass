/*
 * brass-lrat-check: Pure-C11 FIPS 180-4 SHA-256 & strict manifest verifier for
 * `brass-proof-bundle-v1` bundles. Zero dependency on libbrass or third-party libs.
 */

#include "lrat_check.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ===================== Pure-C11 FIPS 180-4 SHA-256 ===================== */

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               (uint32_t)block[i * 4u + 3u];
    }
    for (size_t i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (size_t i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void lrat_sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    if ((uint64_t)len > UINT64_MAX / 8ULL) lrat_die("SHA-256 input bit length overflow");
    uint64_t total_bits = (uint64_t)len * 8ULL;

    size_t offset = 0;
    while (len - offset >= 64u) {
        sha256_compress(state, data + offset);
        offset += 64u;
    }

    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - offset;
    if (rem > 0u) memcpy(tail, data + offset, rem);
    tail[rem] = 0x80u;

    size_t padded_len = (rem + 1u + 8u <= 64u) ? 64u : 128u;
    for (size_t i = 0; i < 8u; ++i) {
        tail[padded_len - 1u - i] = (uint8_t)((total_bits >> (i * 8u)) & 0xffULL);
    }
    sha256_compress(state, tail);
    if (padded_len == 128u) sha256_compress(state, tail + 64u);

    for (size_t i = 0; i < 8u; ++i) {
        out[i * 4u]      = (uint8_t)((state[i] >> 24) & 0xffu);
        out[i * 4u + 1u] = (uint8_t)((state[i] >> 16) & 0xffu);
        out[i * 4u + 2u] = (uint8_t)((state[i] >> 8) & 0xffu);
        out[i * 4u + 3u] = (uint8_t)(state[i] & 0xffu);
    }
}

void lrat_sha256_to_hex(const uint8_t digest[32], char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < 32u; ++i) {
        out_hex[i * 2u]      = HEX[(digest[i] >> 4) & 0x0fu];
        out_hex[i * 2u + 1u] = HEX[digest[i] & 0x0fu];
    }
    out_hex[64] = '\0';
}

/* ===================== Strict Manifest JSON Parser ===================== */

typedef struct {
    const char* cur;
    const char* end;
} JsonScanner;

static void json_skip_ws(JsonScanner* js) {
    while (js->cur < js->end) {
        char c = *js->cur;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++js->cur;
        else break;
    }
}

static bool json_expect_char(JsonScanner* js, char expected) {
    json_skip_ws(js);
    if (js->cur >= js->end || *js->cur != expected) return false;
    ++js->cur;
    return true;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Parses a JSON string into a freshly heap-allocated NUL-terminated buffer. */
static char* json_parse_string(JsonScanner* js) {
    json_skip_ws(js);
    if (js->cur >= js->end || *js->cur != '"') lrat_die("manifest JSON: expected string");
    ++js->cur;

    size_t cap = 64u;
    size_t len = 0u;
    char* out = (char*)lrat_xmalloc_array(cap, 1u);

    while (js->cur < js->end) {
        unsigned char c = (unsigned char)*js->cur++;
        if (c == '"') {
            out[len] = '\0';
            return out;
        }
        if (c < 0x20u) {
            free(out);
            lrat_die("manifest JSON: unescaped control character in string");
        }
        char decoded = (char)c;
        if (c == '\\') {
            if (js->cur >= js->end) {
                free(out);
                lrat_die("manifest JSON: truncated escape sequence");
            }
            char esc = *js->cur++;
            switch (esc) {
                case '"':  decoded = '"';  break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/';  break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                case 'u': {
                    if ((size_t)(js->end - js->cur) < 4u) {
                        free(out);
                        lrat_die("manifest JSON: truncated \\uXXXX escape");
                    }
                    int d0 = hex_val(js->cur[0]);
                    int d1 = hex_val(js->cur[1]);
                    int d2 = hex_val(js->cur[2]);
                    int d3 = hex_val(js->cur[3]);
                    if (d0 < 0 || d1 < 0 || d2 < 0 || d3 < 0) {
                        free(out);
                        lrat_die("manifest JSON: invalid hex in \\uXXXX escape");
                    }
                    uint32_t cp = ((uint32_t)d0 << 12) | ((uint32_t)d1 << 8) |
                                  ((uint32_t)d2 << 4) | (uint32_t)d3;
                    if (cp == 0u || cp > 0x7fu) {
                        free(out);
                        lrat_die("manifest JSON: unsupported non-ASCII or NUL \\uXXXX escape");
                    }
                    decoded = (char)cp;
                    js->cur += 4;
                    break;
                }
                default:
                    free(out);
                    lrat_die("manifest JSON: invalid escape sequence");
            }
        }
        if (len + 2u > cap) {
            if (cap > SIZE_MAX / 2u) {
                free(out);
                lrat_die("manifest JSON: string length overflow");
            }
            cap *= 2u;
            out = (char*)lrat_xrealloc_array(out, cap, 1u);
        }
        out[len++] = decoded;
    }
    free(out);
    lrat_die("manifest JSON: unterminated string");
    return NULL;
}

static uint64_t json_parse_u64(JsonScanner* js) {
    json_skip_ws(js);
    if (js->cur >= js->end) lrat_die("manifest JSON: expected unsigned integer");
    if (*js->cur < '0' || *js->cur > '9') lrat_die("manifest JSON: invalid unsigned integer");
    if (*js->cur == '0' && js->cur + 1 < js->end && js->cur[1] >= '0' && js->cur[1] <= '9') {
        lrat_die("manifest JSON: leading zero in integer");
    }
    uint64_t v = 0;
    while (js->cur < js->end && *js->cur >= '0' && *js->cur <= '9') {
        uint64_t d = (uint64_t)(*js->cur - '0');
        if (v > (UINT64_MAX - d) / 10ULL) lrat_die("manifest JSON: uint64 overflow");
        v = v * 10ULL + d;
        ++js->cur;
    }
    if (js->cur < js->end && (*js->cur == '.' || *js->cur == 'e' || *js->cur == 'E')) {
        lrat_die("manifest JSON: expected integer, got floating-point number");
    }
    return v;
}

static bool is_valid_hex64(const char* s, bool* out_all_zero) {
    if (strlen(s) != 64u) return false;
    bool all_zero = true;
    for (size_t i = 0; i < 64u; ++i) {
        char c = s[i];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
        if (c != '0') all_zero = false;
    }
    *out_all_zero = all_zero;
    return true;
}

/*
 * Restricts bundle filenames to safe flat basenames inside <bundle_dir>.
 * Uses a strict allowlist ([A-Za-z0-9._-]), rejects parent traversal (".."),
 * leading dots, and Windows reserved DOS device names (CON, PRN, AUX, NUL,
 * COM1..COM9, LPT1..LPT9) before the first '.'.
 */
static bool is_win_reserved_stem(const char* name, size_t stem_len) {
    char upper[8];
    if (stem_len == 0u || stem_len > 4u) return false;
    for (size_t i = 0; i < stem_len; ++i) {
        char c = name[i];
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        upper[i] = c;
    }
    upper[stem_len] = '\0';
    if (strcmp(upper, "CON") == 0 || strcmp(upper, "PRN") == 0 ||
        strcmp(upper, "AUX") == 0 || strcmp(upper, "NUL") == 0) {
        return true;
    }
    if (stem_len == 4u &&
        (memcmp(upper, "COM", 3u) == 0 || memcmp(upper, "LPT", 3u) == 0) &&
        upper[3] >= '1' && upper[3] <= '9') {
        return true;
    }
    return false;
}

static bool is_safe_bundle_filename(const char* name, const char* required_suffix) {
    size_t n = strlen(name);
    size_t sfx = strlen(required_suffix);
    if (n <= sfx || name[0] == '.') return false;
    if (memcmp(name + (n - sfx), required_suffix, sfx) != 0) return false;
    size_t first_dot = n;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)name[i];
        bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
        if (c == '.' && first_dot == n) first_dot = i;
        if (c == '.' && i + 1u < n && name[i + 1u] == '.') return false;
    }
    if (is_win_reserved_stem(name, first_dot)) return false;
    return true;
}

static char* join_dir_file(const char* dir, const char* file) {
    size_t dlen = strlen(dir);
    size_t flen = strlen(file);
    bool need_sep = (dlen > 0u && dir[dlen - 1u] != '/' && dir[dlen - 1u] != '\\');
    size_t sep = need_sep ? 1u : 0u;
    if (flen > SIZE_MAX - sep - 1u || dlen > SIZE_MAX - sep - 1u - flen) {
        lrat_die("path length overflow");
    }
    char* out = (char*)lrat_xmalloc_array(dlen + sep + flen + 1u, 1u);
    memcpy(out, dir, dlen);
    if (need_sep) out[dlen] = '/';
    memcpy(out + dlen + sep, file, flen);
    out[dlen + sep + flen] = '\0';
    return out;
}

typedef struct {
    char* stage;
    char* function_name;
    char* vc;
    char* cert_kind;
    char* cnf_file;
    char* lrat_file;
    char* vc_smt2_sha256;
    char* cnf_sha256;
    uint64_t proof_steps;
    uint64_t proof_hints;
    uint32_t seen_mask;
} ManifestEntry;

static void free_manifest_entry(ManifestEntry* e) {
    free(e->stage);
    free(e->function_name);
    free(e->vc);
    free(e->cert_kind);
    free(e->cnf_file);
    free(e->lrat_file);
    free(e->vc_smt2_sha256);
    free(e->cnf_sha256);
    memset(e, 0, sizeof(*e));
}

enum {
    F_STAGE          = 1u << 0,
    F_FUNCTION       = 1u << 1,
    F_VC             = 1u << 2,
    F_CERT_KIND      = 1u << 3,
    F_CNF_FILE       = 1u << 4,
    F_LRAT_FILE      = 1u << 5,
    F_VC_SMT2_SHA256 = 1u << 6,
    F_CNF_SHA256     = 1u << 7,
    F_PROOF_STEPS    = 1u << 8,
    F_PROOF_HINTS    = 1u << 9,
    F_ALL_REQUIRED   = (1u << 10) - 1u
};

static void parse_manifest_entry(JsonScanner* js, ManifestEntry* e) {
    memset(e, 0, sizeof(*e));
    if (!json_expect_char(js, '{')) lrat_die("manifest JSON: expected '{' for entry");

    json_skip_ws(js);
    if (js->cur < js->end && *js->cur == '}') {
        lrat_die("manifest JSON: empty entry object");
    }

    for (;;) {
        char* key = json_parse_string(js);
        if (!json_expect_char(js, ':')) {
            free(key);
            free_manifest_entry(e);
            lrat_die("manifest JSON: expected ':' after entry key");
        }
        uint32_t bit = 0;
        if (strcmp(key, "stage") == 0)                bit = F_STAGE;
        else if (strcmp(key, "function") == 0)        bit = F_FUNCTION;
        else if (strcmp(key, "vc") == 0)              bit = F_VC;
        else if (strcmp(key, "cert_kind") == 0)       bit = F_CERT_KIND;
        else if (strcmp(key, "cnf_file") == 0)        bit = F_CNF_FILE;
        else if (strcmp(key, "lrat_file") == 0)       bit = F_LRAT_FILE;
        else if (strcmp(key, "vc_smt2_sha256") == 0)  bit = F_VC_SMT2_SHA256;
        else if (strcmp(key, "cnf_sha256") == 0)      bit = F_CNF_SHA256;
        else if (strcmp(key, "proof_steps") == 0)     bit = F_PROOF_STEPS;
        else if (strcmp(key, "proof_hints") == 0)     bit = F_PROOF_HINTS;
        else {
            free(key);
            free_manifest_entry(e);
            lrat_die("manifest JSON: unknown key in entry object");
        }
        free(key);

        if ((e->seen_mask & bit) != 0u) {
            free_manifest_entry(e);
            lrat_die("manifest JSON: duplicate key in entry object");
        }
        e->seen_mask |= bit;

        switch (bit) {
            case F_STAGE:          e->stage = json_parse_string(js); break;
            case F_FUNCTION:       e->function_name = json_parse_string(js); break;
            case F_VC:             e->vc = json_parse_string(js); break;
            case F_CERT_KIND:      e->cert_kind = json_parse_string(js); break;
            case F_CNF_FILE:       e->cnf_file = json_parse_string(js); break;
            case F_LRAT_FILE:      e->lrat_file = json_parse_string(js); break;
            case F_VC_SMT2_SHA256: e->vc_smt2_sha256 = json_parse_string(js); break;
            case F_CNF_SHA256:     e->cnf_sha256 = json_parse_string(js); break;
            case F_PROOF_STEPS:    e->proof_steps = json_parse_u64(js); break;
            case F_PROOF_HINTS:    e->proof_hints = json_parse_u64(js); break;
            default: break;
        }

        json_skip_ws(js);
        if (js->cur >= js->end) {
            free_manifest_entry(e);
            lrat_die("manifest JSON: unexpected EOF in entry object");
        }
        if (*js->cur == ',') {
            ++js->cur;
            continue;
        }
        if (*js->cur == '}') {
            ++js->cur;
            break;
        }
        free_manifest_entry(e);
        lrat_die("manifest JSON: expected ',' or '}' in entry object");
    }

    if (e->seen_mask != F_ALL_REQUIRED) {
        free_manifest_entry(e);
        lrat_die("manifest JSON: entry object missing one or more required fields");
    }
}

static void verify_manifest_entry(const char* bundle_dir,
                                  const ManifestEntry* e,
                                  bool require_lrat,
                                  uint64_t* out_lrat_entries,
                                  uint64_t* out_const_false_entries,
                                  uint64_t* out_total_steps,
                                  uint64_t* out_total_hints) {
    if (e->stage[0] == '\0' || e->function_name[0] == '\0' || e->vc[0] == '\0') {
        lrat_die("manifest entry has empty stage, function, or vc");
    }

    bool vc_sha_zero = false;
    if (!is_valid_hex64(e->vc_smt2_sha256, &vc_sha_zero) || vc_sha_zero) {
        lrat_die("manifest entry has invalid or all-zero vc_smt2_sha256");
    }

    bool cnf_sha_zero = false;
    if (!is_valid_hex64(e->cnf_sha256, &cnf_sha_zero)) {
        lrat_die("manifest entry has invalid cnf_sha256 hex digest");
    }

    if (strcmp(e->cert_kind, "LratSatProof") == 0) {
        if (cnf_sha_zero) {
            lrat_die("LratSatProof entry has all-zero cnf_sha256");
        }
        if (!is_safe_bundle_filename(e->cnf_file, ".cnf") ||
            !is_safe_bundle_filename(e->lrat_file, ".lrat")) {
            lrat_die("LratSatProof entry has unsafe or invalid cnf_file/lrat_file name");
        }

        char* cnf_path = join_dir_file(bundle_dir, e->cnf_file);
        char* lrat_path = join_dir_file(bundle_dir, e->lrat_file);

        uint64_t steps = 0, hints = 0;
        uint8_t actual_sha[32];
        lrat_verify_pair(cnf_path, lrat_path, NULL, NULL, &steps, &hints, actual_sha);

        free(cnf_path);
        free(lrat_path);

        char actual_hex[65];
        lrat_sha256_to_hex(actual_sha, actual_hex);
        if (strcmp(actual_hex, e->cnf_sha256) != 0) {
            fprintf(stderr,
                    "brass-lrat-check: cnf_sha256 mismatch for '%s' (expected %s, got %s)\n",
                    e->cnf_file, e->cnf_sha256, actual_hex);
            exit(1);
        }
        if (steps != e->proof_steps || hints != e->proof_hints) {
            fprintf(stderr,
                    "brass-lrat-check: proof step/hint count mismatch for '%s' "
                    "(manifest %" PRIu64 "/%" PRIu64 ", actual %" PRIu64 "/%" PRIu64 ")\n",
                    e->lrat_file, e->proof_steps, e->proof_hints, steps, hints);
            exit(1);
        }
        *out_lrat_entries += 1u;
        *out_total_steps += steps;
        *out_total_hints += hints;
    } else if (strcmp(e->cert_kind, "ConstantFalse") == 0) {
        if (require_lrat) {
            lrat_die("ConstantFalse entry rejected under --require-lrat");
        }
        if (e->cnf_file[0] != '\0' || e->lrat_file[0] != '\0' || !cnf_sha_zero ||
            e->proof_steps != 0u || e->proof_hints != 0u) {
            lrat_die("ConstantFalse entry carries unexpected CNF/LRAT payload or counts");
        }
        *out_const_false_entries += 1u;
    } else {
        fprintf(stderr, "brass-lrat-check: unsupported or unchecked cert_kind '%s'\n", e->cert_kind);
        exit(1);
    }
}

int lrat_verify_bundle_dir(const char* bundle_dir, bool require_lrat) {
    if (!bundle_dir || bundle_dir[0] == '\0') lrat_die("empty bundle directory path");
    char* manifest_path = join_dir_file(bundle_dir, "manifest.json");
    size_t len = 0;
    char* text = lrat_read_file_text(manifest_path, &len);
    free(manifest_path);

    JsonScanner js = {text, text + len};
    if (!json_expect_char(&js, '{')) lrat_die("manifest JSON: expected top-level '{'");

    bool seen_format = false;
    bool seen_entries = false;
    uint64_t lrat_entries = 0;
    uint64_t cf_entries = 0;
    uint64_t total_steps = 0;
    uint64_t total_hints = 0;

    for (;;) {
        char* key = json_parse_string(&js);
        if (!json_expect_char(&js, ':')) {
            free(key);
            lrat_die("manifest JSON: expected ':' after top-level key");
        }
        if (strcmp(key, "format") == 0) {
            free(key);
            if (seen_format) lrat_die("manifest JSON: duplicate 'format' key");
            seen_format = true;
            char* fmt = json_parse_string(&js);
            if (strcmp(fmt, "brass-proof-bundle-v1") != 0) {
                free(fmt);
                lrat_die("manifest JSON: unsupported bundle format (expected brass-proof-bundle-v1)");
            }
            free(fmt);
        } else if (strcmp(key, "entries") == 0) {
            free(key);
            if (seen_entries) lrat_die("manifest JSON: duplicate 'entries' key");
            seen_entries = true;
            if (!json_expect_char(&js, '[')) lrat_die("manifest JSON: expected '[' for entries");
            json_skip_ws(&js);
            if (js.cur < js.end && *js.cur == ']') {
                lrat_die("manifest JSON: entries array must not be empty");
            }
            for (;;) {
                ManifestEntry entry;
                parse_manifest_entry(&js, &entry);
                verify_manifest_entry(bundle_dir, &entry, require_lrat,
                                      &lrat_entries, &cf_entries,
                                      &total_steps, &total_hints);
                free_manifest_entry(&entry);

                json_skip_ws(&js);
                if (js.cur >= js.end) lrat_die("manifest JSON: unexpected EOF in entries array");
                if (*js.cur == ',') {
                    ++js.cur;
                    continue;
                }
                if (*js.cur == ']') {
                    ++js.cur;
                    break;
                }
                lrat_die("manifest JSON: expected ',' or ']' in entries array");
            }
        } else {
            free(key);
            lrat_die("manifest JSON: unknown top-level key");
        }

        json_skip_ws(&js);
        if (js.cur >= js.end) lrat_die("manifest JSON: unexpected EOF in top-level object");
        if (*js.cur == ',') {
            ++js.cur;
            continue;
        }
        if (*js.cur == '}') {
            ++js.cur;
            break;
        }
        lrat_die("manifest JSON: expected ',' or '}' in top-level object");
    }

    json_skip_ws(&js);
    if (js.cur != js.end) lrat_die("manifest JSON: trailing garbage after top-level '}'");
    free(text);

    if (!seen_format || !seen_entries) {
        lrat_die("manifest JSON: missing required 'format' or 'entries' key");
    }
    uint64_t total_entries = lrat_entries + cf_entries;
    if (total_entries == 0u) {
        lrat_die("manifest JSON: zero verified entries");
    }
    if (require_lrat && (lrat_entries == 0u || cf_entries > 0u)) {
        lrat_die("bundle failed --require-lrat (must contain only verified LratSatProof entries)");
    }

    printf("VERIFIED BUNDLE (entries=%" PRIu64 ", lrat=%" PRIu64 ", const_false=%" PRIu64
           ", steps=%" PRIu64 ", hints=%" PRIu64 ")\n",
           total_entries, lrat_entries, cf_entries, total_steps, total_hints);
    return 0;
}
