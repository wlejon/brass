#include <brass/brass_c_api.h>
#include <brass/embedding/brass_c_api.h>

int brass_c_headers_check_anchor(void) {
    return (int)BRASS_OK + brass_version_major();
}
