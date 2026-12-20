#ifndef GPU_MAPS_MODEL_SNAPSHOT_PTX_H
#define GPU_MAPS_MODEL_SNAPSHOT_PTX_H
// The snapshot maps' delivery kernels (model_deliver.cpp loads them at run
// time): the sum array's and per-thread array's snapshot, and the device
// hash map's snapshot, count read and rows read.
#include "gpu_devhash_layout.h"

namespace bpftime_gpu_maps::model
{
// dst[e * W + w] = sum over s < S of src[(e * S + s) * W + w], read with
// ld.relaxed.gpu.global on the cvta.to.global address, the form of the
// programs' adds into the copy (atom/red .global, nv_thread_local_routing,
// which runs for every module of a process with a 1531 or 1532 map): the
// same address in the same state space, so the load and the adds are
// morally strong (PTX ISA 8.7).
inline const char *const snapshot_ptx = R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry bpftime_model_snapshot(
	.param .u64 p_src, .param .u64 p_dst, .param .u64 p_n,
	.param .u64 p_w, .param .u64 p_s)
{
	.reg .pred %p<3>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<20>;
	ld.param.u64 %rd1, [p_src];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u64 %rd3, [p_n];
	ld.param.u64 %rd4, [p_w];
	ld.param.u64 %rd5, [p_s];
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mul.wide.u32 %rd6, %r1, %r2;
	cvt.u64.u32 %rd7, %r3;
	add.u64 %rd6, %rd6, %rd7;
	mov.u32 %r4, %nctaid.x;
	mul.wide.u32 %rd8, %r4, %r2;
$L_word:
	setp.ge.u64 %p1, %rd6, %rd3;
	@%p1 bra $L_done;
	div.u64 %rd9, %rd6, %rd4;
	rem.u64 %rd10, %rd6, %rd4;
	mul.lo.u64 %rd11, %rd9, %rd5;
	mov.u64 %rd12, 0;
	mov.u64 %rd13, 0;
$L_shard:
	setp.ge.u64 %p2, %rd13, %rd5;
	@%p2 bra $L_store;
	add.u64 %rd14, %rd11, %rd13;
	mad.lo.u64 %rd14, %rd14, %rd4, %rd10;
	shl.b64 %rd14, %rd14, 3;
	add.u64 %rd14, %rd1, %rd14;
	cvta.to.global.u64 %rd17, %rd14;
	ld.relaxed.gpu.global.u64 %rd15, [%rd17];
	add.u64 %rd12, %rd12, %rd15;
	add.u64 %rd13, %rd13, 1;
	bra.uni $L_shard;
$L_store:
	shl.b64 %rd16, %rd6, 3;
	add.u64 %rd16, %rd2, %rd16;
	st.u64 [%rd16], %rd12;
	add.u64 %rd6, %rd6, %rd8;
	bra.uni $L_word;
$L_done:
	ret;
}
)PTX";

// ------------------------------------------- the device hash map (1533)
//
// The hash snapshot (plan S4, D14): one item per directory slot, then one
// per loss counter, then the reservation count.
//   slot i     the raw header, loaded with ld.acquire.gpu.global (it pairs
//              with the inserts' st.release.gpu of live and refused: a
//              live header's first add is seen), and for a live header its
//              row's value: the sum of its shards below r, its single word
//              at r and above (ld.relaxed.gpu.global, the form of the
//              programs' adds); 0 for every other state
//   counter c  the sum of its shards
//   count      the reservation count (relaxed)
// Staged as gpu_devhash_layout.h's staging_for: {header, value} per slot,
// then the counters, then the count.
static_assert(bpftime_devhash::STATE_MASK == 7 &&
		      bpftime_devhash::ST_LIVE == 2 &&
		      bpftime_devhash::ROW_SHIFT == 3 &&
		      bpftime_devhash::ROW_MASK == 536870911 &&
		      bpftime_devhash::NUM_COUNTERS == 7,
	      "the hash snapshot's PTX has these constants written in");
static_assert(bpftime_devhash::staging_for(1).counters ==
			      bpftime_devhash::slots_for(1) * 16 &&
		      bpftime_devhash::staging_for(1).count ==
			      bpftime_devhash::slots_for(1) * 16 + 56 &&
		      bpftime_devhash::staging_header_offset(3) == 48 &&
		      bpftime_devhash::staging_value_offset(3) == 56,
	      "the hash snapshot's PTX stages in this layout");

inline const char *const hash_snapshot_ptx = R"PTX(
.version 7.0
.target sm_70
.address_size 64
.visible .entry bpftime_model_hash_snapshot(
	.param .u64 p_block, .param .u64 p_staging, .param .u64 p_slots,
	.param .u64 p_max, .param .u64 p_r, .param .u64 p_shards,
	.param .u64 p_dir, .param .u64 p_rows, .param .u64 p_single,
	.param .u64 p_counters, .param .u64 p_count)
{
	.reg .pred %p<8>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<34>;
	ld.param.u64 %rd1, [p_block];
	ld.param.u64 %rd2, [p_staging];
	ld.param.u64 %rd3, [p_slots];
	ld.param.u64 %rd4, [p_max];
	ld.param.u64 %rd5, [p_r];
	ld.param.u64 %rd6, [p_shards];
	ld.param.u64 %rd7, [p_dir];
	ld.param.u64 %rd8, [p_rows];
	ld.param.u64 %rd9, [p_single];
	ld.param.u64 %rd10, [p_counters];
	ld.param.u64 %rd11, [p_count];
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mul.wide.u32 %rd12, %r1, %r2;
	cvt.u64.u32 %rd13, %r3;
	add.u64 %rd12, %rd12, %rd13;
	mov.u32 %r4, %nctaid.x;
	mul.wide.u32 %rd14, %r4, %r2;
	add.u64 %rd15, %rd3, 8;
	shl.b64 %rd28, %rd3, 4;
	add.u64 %rd28, %rd28, %rd2;
$L_item:
	setp.ge.u64 %p1, %rd12, %rd15;
	@%p1 bra $L_done;
	setp.lt.u64 %p2, %rd12, %rd3;
	@!%p2 bra $L_tail;
	shl.b64 %rd16, %rd12, 3;
	add.u64 %rd16, %rd16, %rd7;
	add.u64 %rd16, %rd16, %rd1;
	cvta.to.global.u64 %rd16, %rd16;
	ld.acquire.gpu.global.b64 %rd17, [%rd16];
	mov.u64 %rd18, 0;
	and.b64 %rd19, %rd17, 7;
	setp.ne.u64 %p3, %rd19, 2;
	@%p3 bra $L_stage;
	shr.u64 %rd20, %rd17, 3;
	and.b64 %rd20, %rd20, 536870911;
	setp.ge.u64 %p4, %rd20, %rd4;
	@%p4 bra $L_stage;
	setp.ge.u64 %p5, %rd20, %rd5;
	@%p5 bra $L_single;
	mul.lo.u64 %rd21, %rd20, %rd6;
	shl.b64 %rd21, %rd21, 3;
	add.u64 %rd21, %rd21, %rd8;
	add.u64 %rd21, %rd21, %rd1;
	cvta.to.global.u64 %rd21, %rd21;
	mov.u64 %rd22, 0;
$L_shard:
	setp.ge.u64 %p6, %rd22, %rd6;
	@%p6 bra $L_stage;
	shl.b64 %rd23, %rd22, 3;
	add.u64 %rd23, %rd21, %rd23;
	ld.relaxed.gpu.global.u64 %rd24, [%rd23];
	add.u64 %rd18, %rd18, %rd24;
	add.u64 %rd22, %rd22, 1;
	bra.uni $L_shard;
$L_single:
	sub.u64 %rd25, %rd20, %rd5;
	shl.b64 %rd25, %rd25, 3;
	add.u64 %rd25, %rd25, %rd9;
	add.u64 %rd25, %rd25, %rd1;
	cvta.to.global.u64 %rd25, %rd25;
	ld.relaxed.gpu.global.u64 %rd18, [%rd25];
$L_stage:
	shl.b64 %rd26, %rd12, 4;
	add.u64 %rd26, %rd26, %rd2;
	st.u64 [%rd26], %rd17;
	st.u64 [%rd26+8], %rd18;
	bra.uni $L_next;
$L_tail:
	sub.u64 %rd27, %rd12, %rd3;
	setp.lt.u64 %p7, %rd27, 7;
	@!%p7 bra $L_count;
	mul.lo.u64 %rd29, %rd27, %rd6;
	shl.b64 %rd29, %rd29, 3;
	add.u64 %rd29, %rd29, %rd10;
	add.u64 %rd29, %rd29, %rd1;
	cvta.to.global.u64 %rd29, %rd29;
	mov.u64 %rd30, 0;
	mov.u64 %rd22, 0;
$L_cshard:
	setp.ge.u64 %p6, %rd22, %rd6;
	@%p6 bra $L_cstore;
	shl.b64 %rd23, %rd22, 3;
	add.u64 %rd23, %rd29, %rd23;
	ld.relaxed.gpu.global.u64 %rd24, [%rd23];
	add.u64 %rd30, %rd30, %rd24;
	add.u64 %rd22, %rd22, 1;
	bra.uni $L_cshard;
$L_cstore:
	shl.b64 %rd31, %rd27, 3;
	add.u64 %rd31, %rd31, %rd28;
	st.u64 [%rd31], %rd30;
	bra.uni $L_next;
$L_count:
	add.u64 %rd32, %rd11, %rd1;
	cvta.to.global.u64 %rd32, %rd32;
	ld.relaxed.gpu.global.u64 %rd33, [%rd32];
	st.u64 [%rd28+56], %rd33;
$L_next:
	add.u64 %rd12, %rd12, %rd14;
	bra.uni $L_item;
$L_done:
	ret;
}
.visible .entry bpftime_model_hash_count(
	.param .u64 p_word, .param .u64 p_out)
{
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [p_word];
	ld.param.u64 %rd2, [p_out];
	cvta.to.global.u64 %rd1, %rd1;
	ld.acquire.gpu.global.b64 %rd3, [%rd1];
	st.u64 [%rd2], %rd3;
	ret;
}
.visible .entry bpftime_model_hash_rows(
	.param .u64 p_block, .param .u64 p_out, .param .u64 p_n,
	.param .u64 p_r, .param .u64 p_shards, .param .u64 p_rows,
	.param .u64 p_single, .param .u64 p_counters, .param .u64 p_count)
{
	.reg .pred %p<8>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<32>;
	ld.param.u64 %rd1, [p_block];
	ld.param.u64 %rd2, [p_out];
	ld.param.u64 %rd3, [p_n];
	ld.param.u64 %rd5, [p_r];
	ld.param.u64 %rd6, [p_shards];
	ld.param.u64 %rd8, [p_rows];
	ld.param.u64 %rd9, [p_single];
	ld.param.u64 %rd10, [p_counters];
	ld.param.u64 %rd11, [p_count];
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mul.wide.u32 %rd12, %r1, %r2;
	cvt.u64.u32 %rd13, %r3;
	add.u64 %rd12, %rd12, %rd13;
	mov.u32 %r4, %nctaid.x;
	mul.wide.u32 %rd14, %r4, %r2;
	add.u64 %rd15, %rd3, 8;
$L_ritem:
	setp.ge.u64 %p1, %rd12, %rd15;
	@%p1 bra $L_rdone;
	mov.u64 %rd18, 0;
	setp.lt.u64 %p2, %rd12, %rd3;
	@!%p2 bra $L_rtail;
	setp.ge.u64 %p5, %rd12, %rd5;
	@%p5 bra $L_rsingle;
	mul.lo.u64 %rd21, %rd12, %rd6;
	shl.b64 %rd21, %rd21, 3;
	add.u64 %rd21, %rd21, %rd8;
	add.u64 %rd21, %rd21, %rd1;
	cvta.to.global.u64 %rd21, %rd21;
	mov.u64 %rd22, 0;
$L_rshard:
	setp.ge.u64 %p6, %rd22, %rd6;
	@%p6 bra $L_rstore;
	shl.b64 %rd23, %rd22, 3;
	add.u64 %rd23, %rd21, %rd23;
	ld.relaxed.gpu.global.u64 %rd24, [%rd23];
	add.u64 %rd18, %rd18, %rd24;
	add.u64 %rd22, %rd22, 1;
	bra.uni $L_rshard;
$L_rsingle:
	sub.u64 %rd25, %rd12, %rd5;
	shl.b64 %rd25, %rd25, 3;
	add.u64 %rd25, %rd25, %rd9;
	add.u64 %rd25, %rd25, %rd1;
	cvta.to.global.u64 %rd25, %rd25;
	ld.relaxed.gpu.global.u64 %rd18, [%rd25];
	bra.uni $L_rstore;
$L_rtail:
	sub.u64 %rd27, %rd12, %rd3;
	setp.lt.u64 %p3, %rd27, 7;
	@!%p3 bra $L_rcount;
	mul.lo.u64 %rd29, %rd27, %rd6;
	shl.b64 %rd29, %rd29, 3;
	add.u64 %rd29, %rd29, %rd10;
	add.u64 %rd29, %rd29, %rd1;
	cvta.to.global.u64 %rd29, %rd29;
	mov.u64 %rd22, 0;
$L_rcshard:
	setp.ge.u64 %p6, %rd22, %rd6;
	@%p6 bra $L_rstore;
	shl.b64 %rd23, %rd22, 3;
	add.u64 %rd23, %rd29, %rd23;
	ld.relaxed.gpu.global.u64 %rd24, [%rd23];
	add.u64 %rd18, %rd18, %rd24;
	add.u64 %rd22, %rd22, 1;
	bra.uni $L_rcshard;
$L_rcount:
	add.u64 %rd30, %rd11, %rd1;
	cvta.to.global.u64 %rd30, %rd30;
	ld.relaxed.gpu.global.u64 %rd18, [%rd30];
$L_rstore:
	shl.b64 %rd26, %rd12, 3;
	add.u64 %rd26, %rd26, %rd2;
	st.u64 [%rd26], %rd18;
	add.u64 %rd12, %rd12, %rd14;
	bra.uni $L_ritem;
$L_rdone:
	ret;
}
)PTX";
} // namespace bpftime_gpu_maps::model
#endif
