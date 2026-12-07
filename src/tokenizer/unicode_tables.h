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

#ifdef __cplusplus
}
#endif

#endif /* HB_UNICODE_TABLES_H */
