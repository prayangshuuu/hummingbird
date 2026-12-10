// test_abi_cpp.cpp — C++17 compile & link verification for hummingbird.h.
#include <hummingbird/hummingbird.h>

#include <cstring>
#include <iostream>

int main() {
    hb_model_params mp;
    hb_generate_params gp;
    hb_model_params_default(&mp);
    hb_generate_params_default(&gp);

    const char *ver = hb_version_string();
    if (!ver || std::strlen(ver) == 0 || hb_version() != HB_VERSION) {
        return 1;
    }
    std::cout << "[ok] C++17 ABI check passed (" << ver << ")\n";
    return 0;
}
