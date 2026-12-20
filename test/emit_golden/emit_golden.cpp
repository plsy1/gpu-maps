// Prints the PTX text of every emitter, over each branch the emitters
// take, through both the C++ interface and the C one. run.sh compares the
// output with golden.txt: a change to the emitters that is meant to keep
// the text must leave this output byte for byte the same.
#include "gpu_maps_emit.hpp"
#include "gpu_maps_c.h"
#include "gpu_devhash_layout.h"
#include "gpu_recstream_layout.h"
#include <cstdio>
#include <string>

using namespace bpftime_gpu_maps;

namespace
{
int cases = 0;

void show(const std::string &name, const std::string &text)
{
	std::printf("=== %s\n%s", name.c_str(), text.c_str());
	cases++;
}

void show_c(const std::string &name, char *text)
{
	show(name, text ? text : "(null)\n");
	gpu_maps_c_free(text);
}

// the three ways a key reaches the map operation: in memory, in a 32-bit
// register, in a 64-bit register
struct key_form {
	const char *name, *ptr, *fwd;
	int width;
};
const key_form KEYS[] = { { "mem", "%rd_key", "", 0 },
			  { "r32", "", "%r_key", 32 },
			  { "r64", "", "%rd_key", 64 } };
} // namespace

int main()
{
	const uint64_t BASE = 0x7f1234560000ull;

	show("imm64", imm64(0) + "\n" + imm64(1) + "\n" + imm64(~0ull) + "\n" +
			      imm64(1ull << 63) + "\n" + imm64(BASE) + "\n");
	for (const key_form &k : KEYS)
		show(std::string("key_into ") + k.name,
		     key_into("%r_dst", k.ptr, k.fwd, k.width));
	show("devhash_call no args", devhash_call("fn0", "t0", {}, "%rd_ret"));
	show("devhash_call three args",
	     devhash_call("fn3", "t3", { "%rd1", "42", "-7" }, "%rd_ret"));

	// sum arrays: the 32-bit index (max_entries x shards fits) and the
	// 64-bit one; a variable key and a constant one
	const sum_map_desc sums[] = { { 3, BASE, 8, 16, 256 },
				      { 4, BASE, 16, (1ull << 25), 256 } };
	for (const sum_map_desc &d : sums)
		for (const key_form &k : KEYS)
			for (bool constant : { false, true })
				show("sum_lookup fd " + std::to_string(d.fd) +
					     " " + k.name +
					     (constant ? " constant" : ""),
				     sum_lookup(d, d.fd, 7, k.ptr, "%rd_ret",
						k.fwd, k.width, constant));
	show("sum_has_copy",
	     std::to_string(sum_has_copy(sums[0])) +
		     std::to_string(sum_has_copy({ 0, 0, 8, 16, 256 })) +
		     std::to_string(sum_has_copy({ 0, BASE, 8, 16, 16 })) +
		     std::to_string(sum_has_copy({ 0, BASE, 8, 16, 96 })) +
		     std::to_string(sum_has_copy({ 0, BASE, 8, 0, 256 })) +
		     std::to_string(sum_has_copy({ 0, BASE, 0, 16, 256 })) +
		     "\n");

	const device_array_desc arr{ 5, BASE, 8, 4, 1u << 20 };
	for (const key_form &k : KEYS)
		show(std::string("device_array_lookup ") + k.name,
		     device_array_lookup(arr, arr.fd, 9, k.ptr, "%rd_ret",
					 k.fwd, k.width));
	show("device_array_has_copy",
	     std::to_string(device_array_has_copy(arr)) +
		     std::to_string(device_array_has_copy({ 0, BASE, 8, 4, 0 })) +
		     "\n");

	// hash maps: every row sharded (max_entries <= the sharded limit) and
	// sharded rows plus single ones; without and with the .const word
	const hash_map_desc hashes[] = { { 6, BASE, 64, 256, {} },
					 { 7, BASE, 4096, 256, {} } };
	for (const hash_map_desc &d : hashes) {
		for (const key_form &k : KEYS)
			show("hash_lookup fd " + std::to_string(d.fd) + " " +
				     k.name,
			     hash_lookup(d, d.fd, 11, k.ptr, "%rd_ret", k.fwd,
					 k.width));
		show("hash_lookup fd " + std::to_string(d.fd) + " word",
		     hash_lookup(d, d.fd, 12, "", "%rd_ret", "%r_key", 32,
				 "bph_word_3", 3));
		for (const key_form &k : KEYS)
			show("hash_update fd " + std::to_string(d.fd) + " " +
				     k.name,
			     hash_update(d, d.fd, 13, k.ptr, "%rd_val", "0",
					 "%rd_ret", k.fwd, k.width));
	}
	show("hash_has_copy", std::to_string(hash_has_copy(hashes[0])) +
				      std::to_string(hash_has_copy(
					      { 0, 0, 64, 256, {} })) +
				      std::to_string(hash_has_copy(
					      { 0, BASE, 64, 48, {} })) +
				      "\n");

	show("slot_add_u64 red", slot_add_u64("%rd_a", "%rd_v", "", 1));
	show("slot_add_u64 atom", slot_add_u64("%rd_a", "%rd_v", "%rd_d", 2));

	// record streams: each refusal counted at patch time, the emit in
	// both modes
	namespace rs = bpftime_recstream;
	const uint64_t packed = rs::pack_map_info(1024, 64, true);
	const uint64_t no_buffers = rs::pack_map_info(1024, 64, false);
	struct rec_case {
		const char *name;
		uint64_t packed, wait_ctl;
		long long size;
		bool ptr_ok;
	};
	const rec_case recs[] = {
		{ "size 0", packed, 0, 0, true },
		{ "size above S", packed, 0, 72, true },
		{ "size not 8n", packed, 0, 12, true },
		{ "not aligned", packed, 0, 16, false },
		{ "no buffers", no_buffers, 0, 16, true },
		{ "emit drop", packed, 0, 16, true },
		{ "emit drop full S", packed, 0, 64, true },
		{ "emit wait", packed, BASE + 0x100000, 16, true },
		{ "size refused in wait mode", packed, BASE + 0x100000, 0,
		  true },
	};
	for (const rec_case &c : recs) {
		rec_stream_desc d{ 8, BASE, c.packed, c.wait_ctl };
		record_outcome how = record_outcome::counted;
		const std::string t = record_output(d, d.fd, 15, c.size,
						    c.ptr_ok, "%rd_rec",
						    "%rd_ret", &how);
		show(std::string("record_output ") + c.name,
		     t + (how == record_outcome::emitted ? "-> emitted\n" :
							  "-> counted\n"));
	}

	// the C interface (the forms other hosts use)
	int emitted = -1;
	show_c("c record_output",
	       gpu_maps_c_record_output(BASE, packed, 8, 15, 16, 1, "%rd_rec",
					"%rd_ret", &emitted));
	show("c record_output emitted", std::to_string(emitted) + "\n");
	show_c("c record_output refused",
	       gpu_maps_c_record_output(BASE, packed, 8, 15, 0, 1, "%rd_rec",
					"%rd_ret", &emitted));
	show("c record_output refused emitted", std::to_string(emitted) + "\n");
	show_c("c record_output_wait",
	       gpu_maps_c_record_output_wait(BASE, packed, BASE + 0x100000, 8,
					     15, 16, 1, "%rd_rec", "%rd_ret",
					     &emitted));
	show("c record_output_wait emitted", std::to_string(emitted) + "\n");
	show_c("c record_output_wait ctl 0",
	       gpu_maps_c_record_output_wait(BASE, packed, 0, 8, 15, 16, 1,
					     "%rd_rec", "%rd_ret", &emitted));
	show("c record_geom",
	     std::to_string(gpu_maps_c_record_geom(packed, 16)) + " " +
		     std::to_string(gpu_maps_c_record_geom(packed, 12)) + " " +
		     std::to_string(gpu_maps_c_record_geom(packed, 72)) + "\n");
	show_c("c sum_lookup", gpu_maps_c_sum_lookup(BASE, 8, 16, 256, 7,
						      "%r_key", "%rd_ret"));
	show_c("c array_lookup", gpu_maps_c_array_lookup(BASE, 8, 4, 1u << 20,
							  9, "%r_key",
							  "%rd_ret"));
	show_c("c slot_add red",
	       gpu_maps_c_slot_add("%rd_a", "%rd_v", nullptr, 1));
	show_c("c slot_add atom",
	       gpu_maps_c_slot_add("%rd_a", "%rd_v", "%rd_d", 2));
	show_c("c hash_lookup", gpu_maps_c_hash_lookup(BASE, 4096, 256, 11,
							"%r_key", "%rd_ret"));
	show_c("c hash_update",
	       gpu_maps_c_hash_update(BASE, 4096, 256, 13, "%r_key", "%rd_val",
				      "0", "%rd_ret"));
	std::fprintf(stderr, "%d cases\n", cases);
	return 0;
}
