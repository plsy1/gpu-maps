/* Emits a sum array lookup through the installed libgpu_maps_emit_c.so. */
#include "gpu_maps_c.h"
#include <stdio.h>
#include <string.h>

int main(void)
{
	char *t = gpu_maps_c_sum_lookup(0x7f0000000000ull, 8, 16, 256, 1, "%r_key", "%rd_ret");
	if (!t || !strstr(t, "sum-map lookup")) {
		printf("FAIL\n");
		return 1;
	}
	printf("gpu-maps %s: %zu bytes of PTX\nPASS\n", GPU_MAPS_VERSION_STRING, strlen(t));
	gpu_maps_c_free(t);
	return 0;
}
