/*
 * brass-lrat-check: Minimal standalone pure-C11 LRAT UNSAT & proof-bundle checker (TCB).
 * Zero dependency on libbrass, C++, or third-party libraries.
 *
 * Usage:
 *   brass-lrat-check <formula.cnf> <proof.lrat>
 *   brass-lrat-check --bundle [--require-lrat] <bundle_dir>
 * Exits 0 iff all checked LRAT refutations (and bundle SHA-256 digests) are sound.
 */

#include "lrat_check.h"

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t id;
    size_t offset;
    size_t len;
    uint8_t state; /* 0 = empty slot, 1 = active clause, 2 = deleted clause */
} ClauseSlot;

typedef struct {
    ClauseSlot* slots;
    size_t cap;
    size_t used;
    int32_t* arena;
    size_t arena_len;
    size_t arena_cap;
} ClauseDb;

void lrat_die(const char* msg) {
    fprintf(stderr, "brass-lrat-check: %s\n", msg);
    exit(1);
}

static void die(const char* msg) {
    lrat_die(msg);
}

static size_t checked_mul_size(size_t count, size_t elem_sz) {
    if (elem_sz != 0 && count > SIZE_MAX / elem_sz) die("allocation size overflow");
    return count * elem_sz;
}

void* lrat_xmalloc_array(size_t count, size_t elem_sz) {
    size_t bytes = checked_mul_size(count, elem_sz);
    void* p = malloc(bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static void* xmalloc_array(size_t count, size_t elem_sz) {
    return lrat_xmalloc_array(count, elem_sz);
}

static void* xcalloc_array(size_t count, size_t elem_sz) {
    (void)checked_mul_size(count, elem_sz);
    void* p = calloc(count ? count : 1, elem_sz ? elem_sz : 1);
    if (!p) die("out of memory");
    return p;
}

void* lrat_xrealloc_array(void* ptr, size_t count, size_t elem_sz) {
    size_t bytes = checked_mul_size(count, elem_sz);
    void* p = realloc(ptr, bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static void* xrealloc_array(void* ptr, size_t count, size_t elem_sz) {
    return lrat_xrealloc_array(ptr, count, elem_sz);
}

static size_t grow_cap_checked(size_t cur_cap, size_t min_needed, size_t elem_sz) {
    size_t max_elems = (elem_sz > 0) ? (SIZE_MAX / elem_sz) : SIZE_MAX;
    if (min_needed > max_elems) die("array capacity overflow");
    size_t cap = cur_cap ? cur_cap : 64;
    while (cap < min_needed) {
        if (cap > max_elems / 2) {
            cap = min_needed;
            break;
        }
        cap *= 2;
    }
    return cap;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void db_init(ClauseDb* db, size_t initial_hint) {
    /* Cap pre-allocation so an untrusted DIMACS header cannot trigger OOM DoS. */
    size_t capped = initial_hint > 4096 ? 4096 : initial_hint;
    size_t cap = 64;
    while (cap < capped && cap <= (SIZE_MAX / sizeof(ClauseSlot)) / 2) cap *= 2;
    db->slots = (ClauseSlot*)xcalloc_array(cap, sizeof(ClauseSlot));
    db->cap = cap;
    db->used = 0;
    db->arena_cap = 1024;
    db->arena_len = 0;
    db->arena = (int32_t*)xmalloc_array(db->arena_cap, sizeof(int32_t));
}

static void db_free(ClauseDb* db) {
    free(db->slots);
    free(db->arena);
    memset(db, 0, sizeof(*db));
}

static void db_rehash(ClauseDb* db, size_t new_cap) {
    ClauseSlot* old = db->slots;
    size_t old_cap = db->cap;
    db->slots = (ClauseSlot*)xcalloc_array(new_cap, sizeof(ClauseSlot));
    db->cap = new_cap;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < old_cap; ++i) {
        if (old[i].state == 0) continue;
        size_t pos = (size_t)hash_u64(old[i].id) & mask;
        while (db->slots[pos].state != 0) pos = (pos + 1) & mask;
        db->slots[pos] = old[i];
    }
    free(old);
}

static ClauseSlot* db_find(ClauseDb* db, uint64_t id) {
    if (id == 0) return NULL;
    size_t mask = db->cap - 1;
    size_t pos = (size_t)hash_u64(id) & mask;
    while (db->slots[pos].state != 0) {
        if (db->slots[pos].id == id) return &db->slots[pos];
        pos = (pos + 1) & mask;
    }
    return NULL;
}

static bool db_insert(ClauseDb* db, uint64_t id, const int32_t* lits, size_t len) {
    if (id == 0) return false;
    /* Keep load factor <= 70% without any multiplication overflow. */
    size_t threshold = (db->cap / 10) * 7;
    if (db->used >= threshold) {
        if (db->cap > (SIZE_MAX / sizeof(ClauseSlot)) / 2) die("clause table capacity overflow");
        db_rehash(db, db->cap * 2);
    }
    size_t mask = db->cap - 1;
    size_t pos = (size_t)hash_u64(id) & mask;
    while (db->slots[pos].state != 0) {
        if (db->slots[pos].id == id) return false; /* duplicate or reused id */
        pos = (pos + 1) & mask;
    }
    if (len > 0) {
        if (len > SIZE_MAX - db->arena_len) die("literal arena length overflow");
        size_t needed = db->arena_len + len;
        if (needed > db->arena_cap) {
            db->arena_cap = grow_cap_checked(db->arena_cap, needed, sizeof(int32_t));
            db->arena = (int32_t*)xrealloc_array(db->arena, db->arena_cap, sizeof(int32_t));
        }
        memcpy(db->arena + db->arena_len, lits, len * sizeof(int32_t));
    }
    db->slots[pos].id = id;
    db->slots[pos].offset = db->arena_len;
    db->slots[pos].len = len;
    db->slots[pos].state = 1;
    db->arena_len += len;
    db->used += 1;
    return true;
}

char* lrat_read_file_text(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "brass-lrat-check: cannot open '%s'\n", path);
        exit(1);
    }
    size_t cap = 4096;
    size_t len = 0;
    char* buf = (char*)xmalloc_array(cap + 1, 1);
    for (;;) {
        if (len == cap) {
            if (cap > (SIZE_MAX - 1) / 2) die("file too large");
            cap *= 2;
            buf = (char*)xrealloc_array(buf, cap + 1, 1);
        }
        size_t got = fread(buf + len, 1, cap - len, f);
        len += got;
        if (got == 0) {
            if (ferror(f)) {
                fclose(f);
                free(buf);
                die("file read error");
            }
            break;
        }
    }
    fclose(f);
    if (memchr(buf, '\0', len) != NULL) {
        free(buf);
        die("input file contains NUL byte");
    }
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static char* read_entire_file(const char* path, size_t* out_len) {
    return lrat_read_file_text(path, out_len);
}

typedef struct {
    const char* cur;
    const char* end;
    bool at_line_start;
} Scanner;

static void skip_ws_and_comments(Scanner* sc) {
    while (sc->cur < sc->end) {
        while (sc->cur < sc->end && isspace((unsigned char)*sc->cur)) {
            if (*sc->cur == '\n') sc->at_line_start = true;
            ++sc->cur;
        }
        if (sc->at_line_start && sc->cur < sc->end && *sc->cur == 'c' &&
            (sc->cur + 1 == sc->end || isspace((unsigned char)sc->cur[1]))) {
            while (sc->cur < sc->end && *sc->cur != '\n') ++sc->cur;
            if (sc->cur < sc->end && *sc->cur == '\n') {
                ++sc->cur;
                sc->at_line_start = true;
            }
        } else {
            break;
        }
    }
}

static bool next_token(Scanner* sc, const char** tok_start, size_t* tok_len) {
    while (sc->cur < sc->end && isspace((unsigned char)*sc->cur)) {
        if (*sc->cur == '\n') sc->at_line_start = true;
        ++sc->cur;
    }
    if (sc->cur >= sc->end) return false;
    *tok_start = sc->cur;
    while (sc->cur < sc->end && !isspace((unsigned char)*sc->cur)) ++sc->cur;
    *tok_len = (size_t)(sc->cur - *tok_start);
    sc->at_line_start = false;
    return true;
}

static bool consume_rest_of_line_blank(Scanner* sc) {
    while (sc->cur < sc->end && (*sc->cur == ' ' || *sc->cur == '\t' || *sc->cur == '\r')) ++sc->cur;
    if (sc->cur == sc->end) {
        sc->at_line_start = true;
        return true;
    }
    if (*sc->cur == '\n') {
        ++sc->cur;
        sc->at_line_start = true;
        return true;
    }
    return false;
}

static bool parse_u64_strict(const char* s, size_t n, uint64_t* out) {
    if (n == 0) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (ch < '0' || ch > '9') return false;
        uint64_t d = (uint64_t)(ch - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    *out = v;
    return true;
}

static bool parse_i32_lit_strict(const char* s, size_t n, int32_t* out) {
    if (n == 0) return false;
    bool neg = false;
    size_t i = 0;
    if (s[0] == '-') {
        neg = true;
        i = 1;
        if (i == n) return false;
    }
    uint64_t mag = 0;
    for (; i < n; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (ch < '0' || ch > '9') return false;
        uint64_t d = (uint64_t)(ch - '0');
        /* Reject anything > INT32_MAX (including -2147483648 == INT32_MIN). */
        if (mag > ((uint64_t)INT32_MAX - d) / 10ULL) return false;
        mag = mag * 10ULL + d;
    }
    if (neg && mag == 0) return false; /* reject "-0" */
    *out = neg ? -(int32_t)mag : (int32_t)mag;
    return true;
}

static int8_t eval_lit(int32_t lit, const int8_t* assigns) {
    uint32_t v = (lit > 0) ? (uint32_t)lit : (uint32_t)(-lit);
    int8_t a = assigns[v];
    return (lit > 0) ? a : (int8_t)(-a);
}

static void assign_lit(int32_t lit, int8_t* assigns, uint32_t* touched, size_t* n_touched) {
    uint32_t v = (lit > 0) ? (uint32_t)lit : (uint32_t)(-lit);
    if (assigns[v] == 0) {
        assigns[v] = (lit > 0) ? 1 : -1;
        touched[(*n_touched)++] = v;
    }
}

static void rollback(int8_t* assigns, const uint32_t* touched, size_t n_touched) {
    for (size_t i = 0; i < n_touched; ++i) assigns[touched[i]] = 0;
}

static void parse_dimacs_cnf(const char* path, ClauseDb* db,
                             uint32_t* out_num_vars, uint64_t* out_num_clauses,
                             uint8_t out_sha256[32]) {
    size_t len = 0;
    char* text = read_entire_file(path, &len);
    if (out_sha256 != NULL) {
        lrat_sha256((const uint8_t*)text, len, out_sha256);
    }
    Scanner sc = {text, text + len, true};
    skip_ws_and_comments(&sc);

    const char* tok = NULL;
    size_t tlen = 0;
    if (!next_token(&sc, &tok, &tlen) || tlen != 1 || tok[0] != 'p') die("CNF missing 'p' header");
    if (!next_token(&sc, &tok, &tlen) || tlen != 3 || memcmp(tok, "cnf", 3) != 0) die("CNF header missing 'cnf'");

    uint64_t nvars = 0, nclauses = 0;
    if (!next_token(&sc, &tok, &tlen) || !parse_u64_strict(tok, tlen, &nvars) || nvars > (uint64_t)INT32_MAX - 1ULL) {
        die("CNF invalid num_vars");
    }
    if (!next_token(&sc, &tok, &tlen) || !parse_u64_strict(tok, tlen, &nclauses)) {
        die("CNF invalid num_clauses");
    }
    if (!consume_rest_of_line_blank(&sc)) {
        die("CNF header has unexpected trailing tokens on 'p cnf' line");
    }

    size_t init_hint = (nclauses > 4096ULL) ? 4096u : (size_t)nclauses;
    db_init(db, init_hint > 64u ? init_hint : 64u);

    size_t lits_cap = 64;
    int32_t* lits = (int32_t*)xmalloc_array(lits_cap, sizeof(int32_t));
    uint64_t cid = 0;

    for (;;) {
        skip_ws_and_comments(&sc);
        if (!next_token(&sc, &tok, &tlen)) break;
        cid += 1;
        if (cid > nclauses) die("CNF contains more clauses than declared in header");

        size_t lits_len = 0;
        for (;;) {
            int32_t lit = 0;
            if (!parse_i32_lit_strict(tok, tlen, &lit)) die("CNF invalid literal");
            if (lit == 0) break;
            uint32_t var = (lit > 0) ? (uint32_t)lit : (uint32_t)(-lit);
            if (var > nvars) die("CNF literal variable exceeds declared num_vars");
            if (lits_len == lits_cap) {
                lits_cap = grow_cap_checked(lits_cap, lits_len + 1, sizeof(int32_t));
                lits = (int32_t*)xrealloc_array(lits, lits_cap, sizeof(int32_t));
            }
            lits[lits_len++] = lit;
            if (!next_token(&sc, &tok, &tlen)) die("CNF clause truncated before terminating 0");
        }
        if (!db_insert(db, cid, lits, lits_len)) die("CNF internal clause insertion failure");
    }

    if (cid != nclauses) die("CNF contains fewer clauses than declared in header");

    free(lits);
    free(text);
    *out_num_vars = (uint32_t)nvars;
    *out_num_clauses = nclauses;
}

static void verify_lrat_file(const char* path, ClauseDb* db, uint32_t num_vars, uint64_t num_orig_clauses,
                             uint64_t* out_steps, uint64_t* out_hints) {
    size_t len = 0;
    char* text = read_entire_file(path, &len);
    Scanner sc = {text, text + len, true};

    size_t var_slots = (size_t)num_vars + 1u;
    if (var_slots == 0) die("num_vars exceeds address space");
    int8_t* assigns = (int8_t*)xcalloc_array(var_slots, sizeof(int8_t));
    uint32_t* touched = (uint32_t*)xmalloc_array(var_slots, sizeof(uint32_t));

    size_t lits_cap = 64;
    int32_t* lits = (int32_t*)xmalloc_array(lits_cap, sizeof(int32_t));
    size_t hints_cap = 64;
    uint64_t* hints = (uint64_t*)xmalloc_array(hints_cap, sizeof(uint64_t));

    bool derived_empty = false;
    uint64_t steps = 0;
    uint64_t total_hints = 0;
    uint64_t max_id = num_orig_clauses;

    const char* tok = NULL;
    size_t tlen = 0;
    while (skip_ws_and_comments(&sc), next_token(&sc, &tok, &tlen)) {
        if (derived_empty) die("LRAT contains unexpected step after empty clause derivation");

        uint64_t step_id = 0;
        if (!parse_u64_strict(tok, tlen, &step_id) || step_id == 0) die("LRAT invalid step clause id");

        if (!next_token(&sc, &tok, &tlen)) die("LRAT truncated step");
        if (tlen == 1 && tok[0] == 'd') {
            size_t del_cnt = 0;
            for (;;) {
                if (!next_token(&sc, &tok, &tlen)) die("LRAT delete step truncated before 0");
                uint64_t did = 0;
                if (!parse_u64_strict(tok, tlen, &did)) die("LRAT invalid delete clause id");
                if (did == 0) break;
                ClauseSlot* slot = db_find(db, did);
                if (!slot || slot->state != 1) die("LRAT delete references unknown or already-deleted clause id");
                slot->state = 2;
                del_cnt += 1;
            }
            if (del_cnt == 0) die("LRAT delete step has no clause ids");
            steps += 1;
            continue;
        }

        if (step_id <= max_id) die("LRAT add step clause id is not strictly increasing");
        max_id = step_id;

        size_t lits_len = 0;
        for (;;) {
            int32_t lit = 0;
            if (!parse_i32_lit_strict(tok, tlen, &lit)) die("LRAT invalid literal in add step");
            if (lit == 0) break;
            uint32_t var = (lit > 0) ? (uint32_t)lit : (uint32_t)(-lit);
            if (var > num_vars) die("LRAT literal variable exceeds CNF num_vars");
            if (lits_len == lits_cap) {
                lits_cap = grow_cap_checked(lits_cap, lits_len + 1, sizeof(int32_t));
                lits = (int32_t*)xrealloc_array(lits, lits_cap, sizeof(int32_t));
            }
            lits[lits_len++] = lit;
            if (!next_token(&sc, &tok, &tlen)) die("LRAT add step truncated before literal terminator 0");
        }

        size_t hints_len = 0;
        for (;;) {
            if (!next_token(&sc, &tok, &tlen)) die("LRAT add step truncated before hint terminator 0");
            uint64_t hid = 0;
            if (!parse_u64_strict(tok, tlen, &hid)) die("LRAT invalid or negative hint id (RAT unsupported)");
            if (hid == 0) break;
            if (hints_len == hints_cap) {
                hints_cap = grow_cap_checked(hints_cap, hints_len + 1, sizeof(uint64_t));
                hints = (uint64_t*)xrealloc_array(hints, hints_cap, sizeof(uint64_t));
            }
            hints[hints_len++] = hid;
        }
        if (hints_len == 0) die("LRAT add step has empty hint list");

        size_t n_touched = 0;
        for (size_t i = 0; i < lits_len; ++i) {
            int8_t cur = eval_lit(lits[i], assigns);
            if (cur == -1) {
                rollback(assigns, touched, n_touched);
                die("LRAT add step contains duplicate literal");
            }
            if (cur == 1) {
                rollback(assigns, touched, n_touched);
                die("LRAT add step is tautological");
            }
            assign_lit(-lits[i], assigns, touched, &n_touched);
        }

        bool conflict = false;
        for (size_t hi = 0; hi < hints_len; ++hi) {
            ClauseSlot* hslot = db_find(db, hints[hi]);
            if (!hslot || hslot->state != 1) {
                rollback(assigns, touched, n_touched);
                die("LRAT add step references unknown or deleted hint clause");
            }
            total_hints += 1;

            const int32_t* hcl = db->arena + hslot->offset;
            bool sat = false;
            int32_t unit_lit = 0;
            uint32_t unassigned = 0;
            for (size_t j = 0; j < hslot->len; ++j) {
                int8_t v = eval_lit(hcl[j], assigns);
                if (v == 1) {
                    sat = true;
                    break;
                }
                if (v == 0) {
                    if (unassigned == 0) {
                        unit_lit = hcl[j];
                        unassigned = 1;
                    } else if (hcl[j] != unit_lit) {
                        unassigned = 2;
                        break;
                    }
                }
            }
            if (sat) {
                rollback(assigns, touched, n_touched);
                die("LRAT hint clause is already satisfied");
            }
            if (unassigned == 0) {
                if (hi + 1 != hints_len) {
                    rollback(assigns, touched, n_touched);
                    die("LRAT conflict occurred with trailing unused hints");
                }
                conflict = true;
                break;
            }
            if (unassigned == 1) {
                assign_lit(unit_lit, assigns, touched, &n_touched);
            } else {
                rollback(assigns, touched, n_touched);
                die("LRAT hint clause is neither unit nor falsified");
            }
        }

        rollback(assigns, touched, n_touched);
        if (!conflict) die("LRAT add step failed to derive conflict via RUP");

        if (!db_insert(db, step_id, lits, lits_len)) die("LRAT add step reuses existing clause id");
        steps += 1;
        if (lits_len == 0) derived_empty = true;
    }

    if (!derived_empty) die("LRAT proof ended without deriving the empty clause");

    free(hints);
    free(lits);
    free(touched);
    free(assigns);
    free(text);
    *out_steps = steps;
    *out_hints = total_hints;
}

void lrat_verify_pair(const char* cnf_path,
                      const char* lrat_path,
                      uint32_t* out_vars,
                      uint64_t* out_clauses,
                      uint64_t* out_steps,
                      uint64_t* out_hints,
                      uint8_t out_cnf_sha256[32]) {
    ClauseDb db;
    uint32_t num_vars = 0;
    uint64_t num_clauses = 0;
    parse_dimacs_cnf(cnf_path, &db, &num_vars, &num_clauses, out_cnf_sha256);

    uint64_t steps = 0, hints = 0;
    verify_lrat_file(lrat_path, &db, num_vars, num_clauses, &steps, &hints);
    db_free(&db);

    if (out_vars) *out_vars = num_vars;
    if (out_clauses) *out_clauses = num_clauses;
    if (out_steps) *out_steps = steps;
    if (out_hints) *out_hints = hints;
}

static void print_usage(const char* prog) {
    const char* name = (prog && prog[0] != '\0') ? prog : "brass-lrat-check";
    fprintf(stderr,
            "Usage:\n"
            "  %s [--] <formula.cnf> <proof.lrat>\n"
            "  %s --bundle [--require-lrat] [--] <bundle_dir>\n",
            name, name);
}

int main(int argc, char** argv) {
    const char* prog = (argc > 0 && argv[0] != NULL) ? argv[0] : "brass-lrat-check";
    bool bundle_mode = false;
    bool require_lrat = false;
    bool end_of_opts = false;
    const char* pos[2] = {NULL, NULL};
    int npos = 0;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (!end_of_opts && strcmp(arg, "--") == 0) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts && arg[0] == '-') {
            if (strcmp(arg, "--bundle") == 0) {
                if (bundle_mode) { print_usage(prog); return 2; }
                bundle_mode = true;
                continue;
            }
            if (strcmp(arg, "--require-lrat") == 0) {
                if (require_lrat) { print_usage(prog); return 2; }
                require_lrat = true;
                continue;
            }
            print_usage(prog);
            return 2;
        }
        if (npos >= 2) {
            print_usage(prog);
            return 2;
        }
        pos[npos++] = arg;
    }

    if (bundle_mode) {
        if (npos != 1) {
            print_usage(prog);
            return 2;
        }
        return lrat_verify_bundle_dir(pos[0], require_lrat);
    }

    if (require_lrat || npos != 2) {
        print_usage(prog);
        return 2;
    }

    uint32_t num_vars = 0;
    uint64_t num_clauses = 0, steps = 0, hints = 0;
    lrat_verify_pair(pos[0], pos[1], &num_vars, &num_clauses, &steps, &hints, NULL);

    printf("VERIFIED UNSAT (vars=%" PRIu32 ", clauses=%" PRIu64 ", steps=%" PRIu64 ", hints=%" PRIu64 ")\n",
           num_vars, num_clauses, steps, hints);
    return 0;
}
