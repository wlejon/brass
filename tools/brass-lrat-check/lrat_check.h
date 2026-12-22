/*
 * Internal header for brass-lrat-check (pure C11, zero external dependencies).
 */
#ifndef BRASS_LRAT_CHECK_INTERNAL_H
#define BRASS_LRAT_CHECK_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

void lrat_die(const char* msg);
void* lrat_xmalloc_array(size_t count, size_t elem_sz);
void* lrat_xrealloc_array(void* ptr, size_t count, size_t elem_sz);
char* lrat_read_file_text(const char* path, size_t* out_len);

/* Pure-C11 FIPS 180-4 SHA-256. */
void lrat_sha256(const uint8_t* data, size_t len, uint8_t out[32]);
void lrat_sha256_to_hex(const uint8_t digest[32], char out_hex[65]);

/*
 * Verify a single DIMACS CNF + LRAT proof pair.
 * Reads <cnf_path> once, computing out_cnf_sha256 (if non-NULL) over the exact
 * raw bytes parsed into the clause database (eliminating TOCTOU).
 */
void lrat_verify_pair(const char* cnf_path,
                      const char* lrat_path,
                      uint32_t* out_vars,
                      uint64_t* out_clauses,
                      uint64_t* out_steps,
                      uint64_t* out_hints,
                      uint8_t out_cnf_sha256[32]);

/*
 * Verify a brass-proof-bundle-v1 directory (<bundle_dir>/manifest.json + all
 * referenced .cnf/.lrat pairs and their SHA-256 digests & proof statistics).
 * Prints summary line to stdout and returns 0 on success; exits non-zero on error.
 */
int lrat_verify_bundle_dir(const char* bundle_dir, bool require_lrat);

#endif /* BRASS_LRAT_CHECK_INTERNAL_H */
