/* test_abi_c89.c — strict ISO C89/C90 compile & link verification for hummingbird.h. */
#include <hummingbird/hummingbird.h>

#include <stdio.h>
#include <string.h>

int main(void) {
    hb_model_params mp;
    hb_sampling_params sp;
    hb_generate_params gp;
    const char *ver;

    hb_model_params_default(&mp);
    hb_sampling_params_default(&sp);
    hb_generate_params_default(&gp);

    ver = hb_version_string();
    if (ver == NULL || strlen(ver) == 0 || hb_version() != HB_VERSION) {
        return 1;
    }
    if (mp.struct_size != (uint32_t)sizeof(mp) || gp.struct_size != (uint32_t)sizeof(gp)) {
        return 1;
    }
    if (hb_last_error_message() == NULL) {
        return 1;
    }
    printf("[ok] C89 ABI check passed (%s)\n", ver);
    return 0;
}
