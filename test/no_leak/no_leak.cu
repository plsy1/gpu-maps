// A host's own global names that are also the layer's internal names, used
// unqualified: compiles only while device/gpu_maps.cuh keeps the layer's names
// out of the global namespace (run.sh).
#include "gpu_maps.cuh"

typedef int u64;
typedef unsigned u32;
static int smid = 1, laneid = 2, to_global = 3, count_row = 4, ld_relaxed = 5;
static int MAGIC = 6, WORD_OFF = 7, RET_OK = 8, CTR_FULL = 9, HDR_MAGIC = 10;

int main()
{
	u64 a = smid + laneid + to_global + count_row + ld_relaxed;
	u32 b = MAGIC + WORD_OFF + RET_OK + CTR_FULL + HDR_MAGIC;
	return a + (int)b == 55 ? 0 : 1;
}
