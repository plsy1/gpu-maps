// The map model's PTX emitters (gpu_maps_emit.hpp). Moved from
// attach/nv_attach_impl/nv_thread_local_routing.cpp in step X1 of plan
// gpu/extract-plan-20261214; the text they produce is unchanged.
#include "gpu_maps_emit.hpp"
#include "gpu_recwait_layout.h"
#include "gpu_devhash_layout.h"
#include "gpu_recstream_layout.h"
#include <sstream>

namespace bpftime_gpu_maps
{
// a PTX immediate of a 64-bit pattern (signed decimal: PTX reads a
// decimal above INT64_MAX as an error)
std::string imm64(uint64_t v)
{
	return std::to_string((long long)v);
}

// the key into a 32-bit register: forwarded, or loaded from the slot
std::string key_into(const std::string &dst, const std::string &key_ptr,
		     const std::string &fwd, int width)
{
	if (fwd.empty())
		return "\tld.u32 \t" + dst + ", [" + key_ptr + "];\n";
	if (width == 64)
		return "\tcvt.u32.u64 \t" + dst + ", " + fwd + ";\n";
	return "\tmov.u32 \t" + dst + ", " + fwd + ";\n";
}

// the args of one devhash call, as .param stores and the call
std::string devhash_call(const char *fn, const std::string &tag,
			 const std::vector<std::string> &args,
			 const std::string &ret)
{
	std::ostringstream o;
	o << "\t{\n";
	for (size_t i = 0; i < args.size(); i++)
		o << "\t.param .b64 \t" << tag << "_a" << i << ";\n\tst.param.b64 \t["
		  << tag << "_a" << i << "], " << args[i] << ";\n";
	o << "\t.param .b64 \t" << tag << "_r;\n\tcall (" << tag << "_r), "
	  << fn << ", (";
	for (size_t i = 0; i < args.size(); i++)
		o << (i ? ", " : "") << tag << "_a" << i;
	o << ");\n\tld.param.b64 \t" << ret << ", [" << tag << "_r];\n\t}\n";
	return o.str();
}

bool sum_has_copy(const sum_map_desc &d)
{
	return d.base != 0 && d.shards >= 32 && !(d.shards & (d.shards - 1)) &&
	       d.max_entries != 0 && d.value_size != 0;
}

// a constant-fd lookup of a sum map with a device copy: the shard address
// of the key, as the trampoline's sum_array_offset ((SM mod slots) x 32 +
// lane), or NULL for a key out of range. With key_constant the lane part is
// dropped (lane 0 of the SM group): a constant key's adds from one warp then
// go to one address. Totals are unchanged (the host sums a row's shards).
std::string sum_lookup(const sum_map_desc &d, long long fd, int n,
		       const std::string &key_ptr, const std::string &ret,
		       const std::string &fwd, int fwd_width, bool key_constant)
{
	std::ostringstream o;
	const std::string N = std::to_string(n);
	o << "{ // bpftime sum-map lookup, map " << fd << "\n";
	o << "\t.reg .pred \t%bpsm_p" << N << ";\n"
	  << "\t.reg .b32 \t%bpsm_k" << N << ", %bpsm_s" << N << ", %bpsm_l"
	  << N << ";\n"
	  << "\t.reg .b64 \t%bpsm_a" << N << ", %bpsm_w" << N << ";\n"
	  << key_into("%bpsm_k" + N, key_ptr, fwd, fwd_width)
	  << "\tsetp.lt.u32 \t%bpsm_p" << N << ", %bpsm_k" << N << ", "
	  << d.max_entries << ";\n"
	  << "\tmov.u32 \t%bpsm_s" << N << ", %smid;\n"
	  << "\tand.b32 \t%bpsm_s" << N << ", %bpsm_s" << N << ", "
	  << ((d.shards >> 5) - 1) << ";\n"
	  << "\tshl.b32 \t%bpsm_s" << N << ", %bpsm_s" << N << ", 5;\n";
	if (!key_constant)
		o << "\tmov.u32 \t%bpsm_l" << N << ", %laneid;\n"
		  << "\tor.b32 \t%bpsm_s" << N << ", %bpsm_s" << N
		  << ", %bpsm_l" << N << ";\n";
	if (d.max_entries * d.shards <= (1ull << 32)) {
		// the index (key x shards + shard) fits in 32 bits
		o << "\tmad.lo.u32 \t%bpsm_k" << N << ", %bpsm_k" << N << ", "
		  << d.shards << ", %bpsm_s" << N << ";\n"
		  << "\tmul.wide.u32 \t%bpsm_a" << N << ", %bpsm_k" << N
		  << ", " << d.value_size << ";\n";
	} else {
		o << "\tmul.wide.u32 \t%bpsm_a" << N << ", %bpsm_k" << N << ", "
		  << d.shards << ";\n"
		  << "\tcvt.u64.u32 \t%bpsm_w" << N << ", %bpsm_s" << N
		  << ";\n"
		  << "\tadd.u64 \t%bpsm_a" << N << ", %bpsm_a" << N
		  << ", %bpsm_w" << N << ";\n"
		  << "\tmul.lo.u64 \t%bpsm_a" << N << ", %bpsm_a" << N << ", "
		  << d.value_size << ";\n";
	}
	o << "\tadd.u64 \t%bpsm_a" << N << ", %bpsm_a" << N << ", " << d.base
	  << ";\n"
	  << "\tselp.b64 \t" << ret << ", %bpsm_a" << N << ", 0, %bpsm_p" << N
	  << ";\n"
	  << "} // bpftime sum-map lookup\n";
	return o.str();
}

bool device_array_has_copy(const device_array_desc &d)
{
	return d.base != 0 && d.threads != 0 && d.max_entries != 0 &&
	       d.value_size != 0;
}

// a constant-fd lookup of a 1532 map with a device copy: the calling
// thread's slot of the key, by the trampoline's warp_adjacent_thread_id and
// device_array_offset (same arithmetic: in-block number and block size in
// 32 bits, ctaid.y + nctaid.y x ctaid.z in 32 bits, the rest in 64), or NULL
// for a thread or key outside the map
std::string device_array_lookup(const device_array_desc &d, long long fd,
				int n, const std::string &key_ptr,
				const std::string &ret, const std::string &fwd,
				int fwd_width)
{
	std::ostringstream o;
	const std::string P = "%bpda" + std::to_string(n) + "_";
	auto r = [&](int i) { return P + "r" + std::to_string(i); };
	auto a = [&](int i) { return P + "a" + std::to_string(i); };
	auto p = [&](int i) { return P + "p" + std::to_string(i); };
	o << "{ // bpftime device-array lookup, map " << fd << "\n";
	o << "\t.reg .pred \t" << P << "p<2>;\n"
	  << "\t.reg .b32 \t" << P << "r<6>;\n"
	  << "\t.reg .b64 \t" << P << "a<3>;\n"
	  << key_into(r(0), key_ptr, fwd, fwd_width)
	  << "\tsetp.lt.u32 \t" << p(0) << ", " << r(0) << ", "
	  << d.max_entries << ";\n"
	  // in-block number: tid.x + ntid.x * (tid.y + ntid.y * tid.z)
	  << "\tmov.u32 \t" << r(1) << ", %tid.z;\n"
	  << "\tmov.u32 \t" << r(2) << ", %ntid.y;\n"
	  << "\tmov.u32 \t" << r(3) << ", %tid.y;\n"
	  << "\tmad.lo.u32 \t" << r(1) << ", " << r(1) << ", " << r(2)
	  << ", " << r(3) << ";\n"
	  << "\tmov.u32 \t" << r(3) << ", %ntid.x;\n"
	  << "\tmov.u32 \t" << r(4) << ", %tid.x;\n"
	  << "\tmad.lo.u32 \t" << r(1) << ", " << r(1) << ", " << r(3)
	  << ", " << r(4) << ";\n"
	  // block size: ntid.x * ntid.y * ntid.z
	  << "\tmul.lo.u32 \t" << r(2) << ", " << r(3) << ", " << r(2)
	  << ";\n"
	  << "\tmov.u32 \t" << r(3) << ", %ntid.z;\n"
	  << "\tmul.lo.u32 \t" << r(2) << ", " << r(2) << ", " << r(3)
	  << ";\n"
	  // block: (ctaid.y + nctaid.y * ctaid.z) * nctaid.x + ctaid.x
	  << "\tmov.u32 \t" << r(3) << ", %ctaid.z;\n"
	  << "\tmov.u32 \t" << r(4) << ", %nctaid.y;\n"
	  << "\tmov.u32 \t" << r(5) << ", %ctaid.y;\n"
	  << "\tmad.lo.u32 \t" << r(3) << ", " << r(3) << ", " << r(4)
	  << ", " << r(5) << ";\n"
	  << "\tmov.u32 \t" << r(4) << ", %nctaid.x;\n"
	  << "\tmul.wide.u32 \t" << a(0) << ", " << r(3) << ", " << r(4)
	  << ";\n"
	  << "\tmov.u32 \t" << r(5) << ", %ctaid.x;\n"
	  << "\tcvt.u64.u32 \t" << a(1) << ", " << r(5) << ";\n"
	  << "\tadd.u64 \t" << a(0) << ", " << a(0) << ", " << a(1) << ";\n"
	  // thread = block * size + in-block number
	  << "\tcvt.u64.u32 \t" << a(1) << ", " << r(2) << ";\n"
	  << "\tcvt.u64.u32 \t" << a(2) << ", " << r(1) << ";\n"
	  << "\tmad.lo.u64 \t" << a(0) << ", " << a(0) << ", " << a(1)
	  << ", " << a(2) << ";\n"
	  << "\tsetp.lt.and.u64 \t" << p(1) << ", " << a(0) << ", "
	  << d.threads << ", " << p(0) << ";\n"
	  // copy + (key * threads + thread) * value size
	  << "\tcvt.u64.u32 \t" << a(1) << ", " << r(0) << ";\n"
	  << "\tmul.lo.u64 \t" << a(1) << ", " << a(1) << ", " << d.threads
	  << ";\n"
	  << "\tadd.u64 \t" << a(1) << ", " << a(1) << ", " << a(0) << ";\n"
	  << "\tmul.lo.u64 \t" << a(1) << ", " << a(1) << ", "
	  << d.value_size << ";\n"
	  << "\tadd.u64 \t" << a(1) << ", " << a(1) << ", " << d.base
	  << ";\n"
	  << "\tselp.b64 \t" << ret << ", " << a(1) << ", 0, " << p(1)
	  << ";\n"
	  << "} // bpftime device-array lookup\n";
	return o.str();
}

bool hash_has_copy(const hash_map_desc &d)
{
	return d.base != 0 &&
	       bpftime_devhash::geometry_valid(d.max_entries, d.shards);
}

// A constant-fd lookup of a 1533 map with a device copy (plan S6): the key's
// home slot and one strong load of its header (D4: every header load of the
// inline path is ld.relaxed.gpu.global); live K: the value's address, the
// calling thread's shard of its row below r, the row's single word above;
// empty: NULL; anything else (another key, claiming, refused, opaque): the
// walk in __bpftime_devhash_lookup. One mov at the join writes the
// program's register. Labels carry the function's sequence number n.
std::string hash_lookup(const hash_map_desc &d, long long fd, int n,
			const std::string &key_ptr, const std::string &ret,
			const std::string &fwd, int fwd_width,
			const std::string &word, uint32_t word_key)
{
	namespace dh = bpftime_devhash;
	const dh::layout l = dh::layout_for(d.max_entries, d.shards);
	const std::string N = std::to_string(n);
	auto r = [&](const char *s) { return std::string("%bph_") + s + N; };
	std::ostringstream o;
	o << "{ // bpftime hash-map lookup, map " << fd << "\n"
	  << "\t.reg .pred \t" << r("p") << ", " << r("q") << ";\n"
	  << "\t.reg .b32 \t" << r("k") << ", " << r("hk") << ", " << r("row")
	  << ", " << r("s") << ", " << r("l") << ";\n"
	  << "\t.reg .b64 \t" << r("kk") << ", " << r("x") << ", " << r("a")
	  << ", " << r("h") << ", " << r("v") << ", " << r("b") << ", "
	  << r("m") << ", " << r("n") << ";\n"
	  << key_into(r("k"), key_ptr, fwd, fwd_width)
	  << "\tcvt.u64.u32 \t" << r("kk") << ", " << r("k") << ";\n";
	if (!word.empty())
		// plan step S5: the key's word; live(K) takes the hit path,
		// anything else today's path below, whole
		o << "\tld.const.b64 \t" << r("h") << ", [" << word << "];\n"
		  << "\tand.b64 \t" << r("x") << ", " << r("h") << ", "
		  << dh::STATE_MASK << ";\n"
		  << "\tshr.u64 \t" << r("v") << ", " << r("h") << ", "
		  << dh::KEY_SHIFT << ";\n"
		  << "\tcvt.u32.u64 \t" << r("hk") << ", " << r("v") << ";\n"
		  << "\tsetp.eq.u64 \t" << r("p") << ", " << r("x") << ", "
		  << dh::ST_LIVE << ";\n"
		  << "\tsetp.eq.and.u32 \t" << r("p") << ", " << r("hk") << ", "
		  << word_key << ", " << r("p") << ";\n"
		  << "\t@" << r("p") << " bra \t$Lbph_hit_" << N << ";\n";
	o << "\txor.b64 \t" << r("x") << ", " << r("kk") << ", "
	  << imm64(dh::SEED) << ";\n"
	  << "\tmul.lo.u64 \t" << r("x") << ", " << r("x") << ", "
	  << imm64(dh::HASH_MUL) << ";\n"
	  << "\tshr.u64 \t" << r("x") << ", " << r("x") << ", "
	  << (64 - l.log_slots) << ";\n"
	  << "\tshl.b64 \t" << r("x") << ", " << r("x") << ", 3;\n"
	  << "\tadd.u64 \t" << r("a") << ", " << r("x") << ", "
	  << imm64(d.base + l.dir) << ";\n"
	  << "\tcvta.to.global.u64 \t" << r("a") << ", " << r("a") << ";\n"
	  << "\tld.relaxed.gpu.global.b64 \t" << r("h") << ", [" << r("a")
	  << "];\n"
	  << "\tand.b64 \t" << r("x") << ", " << r("h") << ", "
	  << dh::STATE_MASK << ";\n"
	  << "\tshr.u64 \t" << r("v") << ", " << r("h") << ", "
	  << dh::KEY_SHIFT << ";\n"
	  << "\tcvt.u32.u64 \t" << r("hk") << ", " << r("v") << ";\n"
	  << "\tsetp.eq.u64 \t" << r("p") << ", " << r("x") << ", "
	  << dh::ST_LIVE << ";\n"
	  << "\tsetp.eq.and.u32 \t" << r("p") << ", " << r("hk") << ", "
	  << r("k") << ", " << r("p") << ";\n"
	  << "\t@" << r("p") << " bra \t$Lbph_hit_" << N << ";\n"
	  << "\tmov.u64 \t" << r("v") << ", 0;\n"
	  << "\tsetp.eq.u64 \t" << r("q") << ", " << r("x") << ", "
	  << dh::ST_EMPTY << ";\n"
	  << "\t@" << r("q") << " bra \t$Lbph_join_" << N << ";\n"
	  << "\tmov.u64 \t" << r("b") << ", " << imm64(d.base) << ";\n"
	  << "\tmov.u64 \t" << r("m") << ", " << d.max_entries << ";\n"
	  << "\tmov.u64 \t" << r("n") << ", " << d.shards << ";\n"
	  << devhash_call("__bpftime_devhash_lookup", "__bph_c" + N,
			  { r("b"), r("kk"), r("m"), r("n") }, r("v"))
	  << "\tbra.uni \t$Lbph_join_" << N << ";\n"
	  << "$Lbph_hit_" << N << ":\n"
	  << "\tshr.u64 \t" << r("x") << ", " << r("h") << ", "
	  << dh::ROW_SHIFT << ";\n"
	  << "\tcvt.u32.u64 \t" << r("row") << ", " << r("x") << ";\n"
	  << "\tand.b32 \t" << r("row") << ", " << r("row") << ", "
	  << dh::ROW_MASK << ";\n"
	  << "\tmov.u32 \t" << r("s") << ", %smid;\n"
	  << "\tand.b32 \t" << r("s") << ", " << r("s") << ", "
	  << (d.shards / 32 - 1) << ";\n"
	  << "\tshl.b32 \t" << r("s") << ", " << r("s") << ", 5;\n"
	  << "\tmov.u32 \t" << r("l") << ", %laneid;\n"
	  << "\tor.b32 \t" << r("s") << ", " << r("s") << ", " << r("l")
	  << ";\n";
	if (l.r < d.max_entries) {
		// a live row at or above r is one word (single rows)
		o << "\tsetp.lt.u32 \t" << r("q") << ", " << r("row") << ", "
		  << l.r << ";\n"
		  << "\tsub.u32 \t" << r("l") << ", " << r("row") << ", " << l.r
		  << ";\n"
		  << "\tmul.wide.u32 \t" << r("a") << ", " << r("l") << ", 8;\n"
		  << "\tadd.u64 \t" << r("a") << ", " << r("a") << ", "
		  << imm64(d.base + l.single) << ";\n";
	}
	// geometry_valid: r x shards x 8 fits 32 bits
	o << "\tmad.lo.u32 \t" << r("s") << ", " << r("row") << ", " << d.shards
	  << ", " << r("s") << ";\n"
	  << "\tmul.wide.u32 \t" << r("x") << ", " << r("s") << ", 8;\n"
	  << "\tadd.u64 \t" << r("v") << ", " << r("x") << ", "
	  << imm64(d.base + l.rows) << ";\n";
	if (l.r < d.max_entries)
		o << "\tselp.b64 \t" << r("v") << ", " << r("v") << ", " << r("a")
		  << ", " << r("q") << ";\n";
	o << "$Lbph_join_" << N << ":\n"
	  << "\tmov.u64 \t" << ret << ", " << r("v") << ";\n"
	  << "} // bpftime hash-map lookup\n";
	return o.str();
}

// A constant-fd update of a 1533 map with a device copy: the insert
// (BPF_NOEXIST only; other flags give -22 there), its 64-bit result into
// the program's register.
std::string hash_update(const hash_map_desc &d, long long fd, int n,
			const std::string &key_ptr, const std::string &value,
			const std::string &flags, const std::string &ret,
			const std::string &fwd, int fwd_width)
{
	const std::string N = std::to_string(n);
	auto r = [&](const char *s) { return std::string("%bphu_") + s + N; };
	std::ostringstream o;
	o << "{ // bpftime hash-map update, map " << fd << "\n"
	  << "\t.reg .b32 \t" << r("k") << ";\n"
	  << "\t.reg .b64 \t" << r("kk") << ", " << r("b") << ", " << r("m")
	  << ", " << r("n") << ", " << r("v") << ", " << r("f") << ";\n"
	  << key_into(r("k"), key_ptr, fwd, fwd_width)
	  << "\tcvt.u64.u32 \t" << r("kk") << ", " << r("k") << ";\n"
	  << "\tmov.u64 \t" << r("b") << ", " << imm64(d.base) << ";\n"
	  << "\tmov.u64 \t" << r("m") << ", " << d.max_entries << ";\n"
	  << "\tmov.u64 \t" << r("n") << ", " << d.shards << ";\n"
	  << "\tmov.u64 \t" << r("v") << ", " << value << ";\n"
	  << "\tmov.u64 \t" << r("f") << ", " << flags << ";\n"
	  << devhash_call("__bpftime_devhash_insert", "__bphu_c" + N,
			  { r("b"), r("kk"), r("v"), r("f"), r("m"), r("n") },
			  ret)
	  << "} // bpftime hash-map update\n";
	return o.str();
}

std::string slot_add_u64(const std::string &addr, const std::string &value,
			 const std::string &dest, int id)
{
	const std::string a = "%bpag_a" + std::to_string(id);
	std::ostringstream o;
	o << "{ // bpftime: atomic on a sum map's value\n"
	  << ".reg .b64 " << a << ";\n"
	  << "add.u64 " << a << ", " << addr << ", 0;\n"
	  << "cvta.to.global.u64 " << a << ", " << a << ";\n";
	if (dest.empty())
		o << "red.global.add.u64 [" << a << "], " << value << ";\n";
	else
		o << "atom.global.add.u64 " << dest << ", [" << a << "], "
		  << value << ";\n";
	o << "}\n";
	return o.str();
}

// ------------------------------------------- record streams (1534, B6)

std::string record_output(const rec_stream_desc &d, long long fd, int n,
			  long long size, bool ptr_ok, const std::string &ptr,
			  const std::string &ret, record_outcome *how)
{
	using namespace bpftime_recstream;
	const uint64_t e = info_entries(d.packed), s = info_value_size(d.packed);
	const std::string base = imm64(d.base);
	const std::string tag = "bprs" + std::to_string(n);
	std::string head = "// bpftime record stream output, map " +
			   std::to_string(fd) + ": ";
	auto count = [&](uint32_t row, const char *why) {
		*how = record_outcome::counted;
		return head + why + "\n" +
		       devhash_call("__bpftime_recstream_count", tag,
				    { base, std::to_string(row) }, ret);
	};
	if (size <= 0 || (uint64_t)size > s || size % 8 != 0)
		return count(CTR_SIZE, "size refused (-E2BIG)");
	if (!ptr_ok)
		return count(CTR_ALIGN, "not an 8-aligned frame slot (-EFAULT)");
	if (!info_has_buffers(d.packed))
		return count(CTR_NORING, "no buffers here (-ENOBUFS)");
	// Plan step S6: emit's hint inline (W1; closed tested first, then
	// COUNT >= CAP), the refusal counted on the row's word of the SM group
	// (counter_shard_sm, as count_row) and answered as emit answers it; the
	// call only for an open word below CAP (emit keeps its own hint for a
	// word that fills or closes in between).
	static_assert(counter_offset(CTR_FULL, counter_shard_sm(7)) ==
			      counter_offset(CTR_FULL, 0) + 7 * CTR_LANES * 8,
		      "the SM group's word: the row's start + group x 32 slots");
	const std::string N = std::to_string(n);
	if (d.wait_ctl != 0) {
		// wait-when-full mode: the same hint; closed counted as above;
		// full at the hint, or emit's -ENOSPC, goes to the overflow
		// channel (__gpu_maps_recwait_put of recwait_ptx.h), which waits
		// for the host instead of dropping
		const std::string p = "%" + tag + "_p", q = "%" + tag + "_q",
				  w = "%" + tag + "_s";
		const std::string words = std::to_string((uint64_t)size / 8);
		const std::string ctl = imm64(d.wait_ctl);
		std::ostringstream o;
		o << head << "emit, wait when full (overflow channel)\n"
		  << "\t{\n"
		  << "\t.reg .pred \t" << p << "<3>;\n"
		  << "\t.reg .b32 \t" << w << "<1>;\n"
		  << "\t.reg .b64 \t" << q << "<5>;\n"
		  << "\tmov.u64 \t" << q << "0, " << base << ";\n"
		  << "\tcvta.to.global.u64 \t" << q << "0, " << q << "0;\n"
		  << "\tld.relaxed.gpu.global.b64 \t" << q << "1, [" << q << "0+"
		  << WORD_OFF << "];\n"
		  << "\tand.b64 \t" << q << "2, " << q << "1, " << W_CLOSED << ";\n"
		  << "\tsetp.ne.s64 \t" << p << "0, " << q << "2, 0;\n"
		  << "\t@" << p << "0 bra \t$Lbprs_closed_" << N << ";\n"
		  << "\tshr.u64 \t" << q << "2, " << q << "1, " << W_COUNT_SHIFT
		  << ";\n"
		  << "\tsetp.ge.u64 \t" << p << "1, " << q << "2, " << e << ";\n"
		  << "\t@" << p << "1 bra \t$Lbprs_hint_" << N << ";\n"
		  << devhash_call("__bpftime_recstream_emit", tag,
				  { base, imm64(make_geom(e, s / 8, (uint64_t)size / 8)),
				    ptr },
				  ret)
		  << "\tsetp.ne.s64 \t" << p << "2, " << ret << ", " << RET_ENOSPC
		  << ";\n"
		  << "\t@" << p << "2 bra \t$Lbprs_done_" << N << ";\n"
		  << devhash_call("__gpu_maps_recwait_put", tag + "e",
				  { ctl, words, ptr,
				    std::to_string(gpu_maps_recwait::FROM_EMIT) },
				  ret)
		  << "\tbra.uni \t$Lbprs_done_" << N << ";\n"
		  << "$Lbprs_hint_" << N << ":\n"
		  << devhash_call("__gpu_maps_recwait_put", tag + "h",
				  { ctl, words, ptr,
				    std::to_string(gpu_maps_recwait::FROM_HINT) },
				  ret)
		  << "\tbra.uni \t$Lbprs_done_" << N << ";\n"
		  << "$Lbprs_closed_" << N << ":\n"
		  << "\tmov.u32 \t" << w << "0, %smid;\n"
		  << "\tand.b32 \t" << w << "0, " << w << "0, " << (CTR_SM_GROUPS - 1)
		  << ";\n"
		  << "\tmul.wide.u32 \t" << q << "3, " << w << "0, " << CTR_LANES * 8
		  << ";\n"
		  << "\tadd.u64 \t" << q << "3, " << q << "3, "
		  << counter_offset(CTR_CLOSED, 0) << ";\n"
		  << "\tadd.u64 \t" << q << "3, " << q << "0, " << q << "3;\n"
		  << "\tred.relaxed.gpu.global.add.u64 \t[" << q << "3], 1;\n"
		  << "\tmov.u64 \t" << ret << ", " << RET_EAGAIN << ";\n"
		  << "$Lbprs_done_" << N << ":\n"
		  << "\t}\n";
		*how = record_outcome::emitted;
		return o.str();
	}
	const std::string p = "%" + tag + "_p", q = "%" + tag + "_q",
			  w = "%" + tag + "_s";
	std::ostringstream o;
	o << head << "emit, the refusal inline\n"
	  << "\t{\n"
	  << "\t.reg .pred \t" << p << "<2>;\n"
	  << "\t.reg .b32 \t" << w << "<1>;\n"
	  << "\t.reg .b64 \t" << q << "<5>;\n"
	  << "\tmov.u64 \t" << q << "0, " << base << ";\n"
	  << "\tcvta.to.global.u64 \t" << q << "0, " << q << "0;\n"
	  << "\tld.relaxed.gpu.global.b64 \t" << q << "1, [" << q << "0+"
	  << WORD_OFF << "];\n"
	  << "\tand.b64 \t" << q << "2, " << q << "1, " << W_CLOSED << ";\n"
	  << "\tsetp.ne.s64 \t" << p << "0, " << q << "2, 0;\n"
	  << "\tshr.u64 \t" << q << "2, " << q << "1, " << W_COUNT_SHIFT
	  << ";\n"
	  << "\tsetp.ge.or.u64 \t" << p << "1, " << q << "2, " << e << ", "
	  << p << "0;\n"
	  << "\t@!" << p << "1 bra \t$Lbprs_call_" << N << ";\n"
	  << "\tmov.u32 \t" << w << "0, %smid;\n"
	  << "\tand.b32 \t" << w << "0, " << w << "0, " << (CTR_SM_GROUPS - 1)
	  << ";\n"
	  << "\tmul.wide.u32 \t" << q << "3, " << w << "0, " << CTR_LANES * 8
	  << ";\n"
	  << "\tselp.u64 \t" << q << "4, " << counter_offset(CTR_CLOSED, 0)
	  << ", " << counter_offset(CTR_FULL, 0) << ", " << p << "0;\n"
	  << "\tadd.u64 \t" << q << "3, " << q << "3, " << q << "4;\n"
	  << "\tadd.u64 \t" << q << "3, " << q << "0, " << q << "3;\n"
	  << "\tred.relaxed.gpu.global.add.u64 \t[" << q << "3], 1;\n"
	  << "\tselp.u64 \t" << ret << ", " << RET_EAGAIN << ", "
	  << RET_ENOSPC << ", " << p << "0;\n"
	  << "\tbra.uni \t$Lbprs_done_" << N << ";\n"
	  << "$Lbprs_call_" << N << ":\n"
	  << devhash_call("__bpftime_recstream_emit", tag,
			  { base, imm64(make_geom(e, s / 8, (uint64_t)size / 8)),
			    ptr },
			  ret)
	  << "$Lbprs_done_" << N << ":\n"
	  << "\t}\n";
	*how = record_outcome::emitted;
	return o.str();
}
} // namespace bpftime_gpu_maps
