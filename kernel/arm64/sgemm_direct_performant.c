#include "common.h"
#include "sme2_gemm_detect.h"
/* helper for the direct sgemm code adapted from Arjan van der Ven's x86_64 version */

int CNAME(BLASLONG M, BLASLONG N, BLASLONG K)
{
	if (M < 3 || N <= 0 || K <= 0)
		return 0;

	unsigned long long mnk = (unsigned long long)M * (unsigned long long)N * (unsigned long long)K;
#ifdef HAVE_SME2_GEMM
	/* the SME2 kernel behind SME_SGEMM_KERNEL is faster from about 64^3, and its NEON loops below about 22^3 (Apple M4) */
	if ((mnk >= 64ULL * 64ULL * 64ULL || mnk < 10000ULL) && s2_usable_any_vl())
		return 0;
#endif
#ifdef HAVE_SME2_GEMM
	if (s2_usable())
		return 1;
#endif
	/* Without SME2 the level-3 driver runs the SME1 kernels (Snapdragon X2 Elite, SVL 512). The direct kernels compute
	   C in blocks of 2 x 2 streaming vectors: with few rows or columns most of each outer product is wasted, and the
	   driver is up to 8x faster at 8 x 8. For large sizes packing pays off: the driver is faster from about 300^3. */
	if (M < 16 || N < 16 || M * N < 512)
		return 0;
	if (mnk >= 300ULL * 300ULL * 300ULL)
		return 0;

	return 1;
}
