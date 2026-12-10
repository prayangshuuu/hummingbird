/* unicode_tables.h — Compact binary-searched Unicode character class tables (PROMT 17). */
#ifndef HB_UNICODE_TABLES_H
#define HB_UNICODE_TABLES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool hbi_unicode_is_lu(uint32_t cp);
bool hbi_unicode_is_ll(uint32_t cp);
bool hbi_unicode_is_lt(uint32_t cp);
bool hbi_unicode_is_lm(uint32_t cp);
bool hbi_unicode_is_lo(uint32_t cp);
bool hbi_unicode_is_letter(uint32_t cp); /* L  = Lu|Ll|Lt|Lm|Lo */
bool hbi_unicode_is_number(uint32_t cp); /* N  = Nd|Nl|No */
bool hbi_unicode_is_space(uint32_t cp);  /* Unicode White_Space */

uint8_t hbi_unicode_ccc(uint32_t cp);
/* Canonical decomposition (excluding algorithmic Hangul 0xAC00..0xD7A3).
 * Returns 0 if no decomposition, 1 (writes out[0]), or 2 (writes out[0], out[1]). */
uint32_t hbi_unicode_canonical_decomp(uint32_t cp, uint32_t out[2]);
/* Primary canonical composition (excluding algorithmic Hangul).
 * Returns composed code point or 0 if (c1, c2) does not compose. */
uint32_t hbi_unicode_canonical_comp(uint32_t c1, uint32_t c2);

#ifdef __cplusplus
}
#endif

#endif /* HB_UNICODE_TABLES_H */
