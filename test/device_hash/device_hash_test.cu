// device_hash_test: the device hash map's nvcc forms (device/gpu_maps.cuh)
// on the C API's maps, for two geometries: 64 entries (every row sharded)
// and 2,000 (r = 512: rows from 512 on are single words).
//
//   count   hash_add from 64 x 256 threads, 4 adds each, over max_entries / 2
//           keys: every add returns 0 and, after a delivery, the host's
//           mirror holds every key with exactly its number of adds.
//   compare in one thread at a time, hash_slot against the emitter's PTX
//           (gpu_maps_c_hash_lookup, in inline asm of a module built here
//           with nvcc for the block's address): the same address for every
//           key and thread, over present keys (sharded and single rows),
//           absent keys whose home slot is empty, and absent keys whose home
//           slot holds another key (the walk).
//   full    on a new map, 1.5 x max_entries keys added once each: exactly
//           max_entries inserts succeed, the rest return -7; the mirror
//           holds max_entries keys of value 1, and the status words count
//           every -7 (the E2BIG loss count) and max_entries live slots.
//
// Prints each check and PASS or FAIL. Built by run.sh (also with
// -maxrregcount=24, NVBit's cap; GPU_MAPS_ROOT: the repository, for the
// compare module's includes).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "gpu_maps.cuh"
#include "gpu_maps_host.h"
#include "gpu_maps_c.h"
#include "model_store.hpp"

#define CK(x)                                                                  \
	do {                                                                   \
		cudaError_t e_ = (x);                                          \
		if (e_) {                                                      \
			printf("%s: %s\n", #x, cudaGetErrorString(e_));        \
			exit(2);                                               \
		}                                                              \
	} while (0)
#define CU(x)                                                                  \
	do {                                                                   \
		CUresult e_ = (x);                                             \
		if (e_) {                                                      \
			printf("%s: %d\n", #x, (int)e_);                       \
			exit(2);                                               \
		}                                                              \
	} while (0)

static const int BLOCKS = 64, THREADS = 256, ADDS = 4;
static int failures = 0;
static void check(bool ok, const char *what, const std::string &detail)
{
	printf("  %s %s: %s\n", ok ? "ok  " : "FAIL", what, detail.c_str());
	if (!ok)
		failures++;
}

// distinct keys (an odd multiplier and an xor are both bijections)
static uint32_t key_of(uint32_t i, uint32_t salt)
{
	return (i * 0x9e3779b1u) ^ salt;
}

__global__ void k_add(gpu_maps_dev::hash_geom g, const uint32_t *keys, uint32_t nkeys,
		      unsigned long long *bad)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	for (uint32_t j = 0; j < ADDS; j++)
		if (gpu_maps_dev::hash_add(g, keys[(t * ADDS + j) % nkeys], 1) != 0)
			atomicAdd(bad, 1ull);
}

// one add per key; the result per key
__global__ void k_add_once(gpu_maps_dev::hash_geom g, const uint32_t *keys, uint32_t nkeys,
			   long long *ret)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t < nkeys)
		ret[t] = gpu_maps_dev::hash_add(g, keys[t], 1);
}

// ---- the host interface (the layer's delivery needs a context and a log)
static void (*exit_fn)(void) = nullptr;
static void h_log(void *, int level, const char *, int, const char *text)
{
	if (level >= 3 || getenv("DEVICE_HASH_TEST_VERBOSE"))
		fprintf(stderr, "[gpu_maps %d] %s\n", level, text);
}
static void h_at_exit(void *, void (*fn)(void)) { exit_fn = fn; }

// The mirror's entries once a delivery holds want keys and two reads 100 ms
// apart agree (at most about 3 s).
static std::map<uint32_t, uint64_t> mirror(gpu_maps_c_hash *h, uint64_t max)
{
	std::vector<uint32_t> k(max);
	std::vector<uint64_t> v(max);
	const uint64_t n = gpu_maps_c_hash_entries(h, k.data(), v.data(), max);
	std::map<uint32_t, uint64_t> m;
	for (uint64_t j = 0; j < n; j++)
		m[k[j]] = v[j];
	return m;
}
static std::map<uint32_t, uint64_t> entries_when(gpu_maps_c_hash *h, uint64_t max, uint64_t want)
{
	std::map<uint32_t, uint64_t> m;
	for (int i = 0; i < 30; i++) {
		m = mirror(h, max);
		if (m.size() == want) {
			usleep(100000);
			const auto m2 = mirror(h, max);
			if (m2 == m)
				return m;
			continue;
		}
		usleep(100000);
	}
	return m;
}

// The compare module: hash_slot and the emitter's text side by side in one
// thread, for keys[0..n), every thread of the grid.
static CUfunction compare_kernel(uint64_t base, uint64_t max_entries, uint64_t shards,
				 const std::string &dir)
{
	char *p = gpu_maps_c_hash_lookup(base, max_entries, shards, 0, "KEYREG", "RETREG");
	if (!p) {
		printf("no lookup text\n");
		exit(2);
	}
	std::string t = p;
	gpu_maps_c_free(p);
	std::string asm_text;
	for (char c : t) {
		if (c == '%')
			asm_text += "%%";
		else if (c == '"')
			asm_text += "\\\"";
		else if (c == '\n')
			asm_text += "\\n\"\n\"";
		else
			asm_text += c;
	}
	auto subst = [&](const std::string &from, const std::string &to) {
		for (size_t i; (i = asm_text.find(from)) != std::string::npos;)
			asm_text.replace(i, from.size(), to);
	};
	subst("KEYREG", "%1");
	subst("RETREG", "%0");
	const std::string src = std::string(R"(#include "gpu_maps.cuh"
extern "C" __global__ void cmp(gpu_maps_dev::hash_geom g, const uint32_t *keys, int n,
			       uint64_t *oc, uint64_t *op)
{
	const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll 1
	for (int i = 0; i < n; i++) {
		const uint32_t key = keys[i];
		oc[t * n + i] = gpu_maps_dev::hash_slot(g, key);
		uint64_t r;
		asm volatile(")") + asm_text + R"(" : "=l"(r) : "r"(key) : "memory");
		op[t * n + i] = r;
	}
}
)";
	const std::string cu = dir + "/cmp.cu", bin = dir + "/cmp.cubin";
	if (FILE *f = fopen(cu.c_str(), "w")) {
		fputs(src.c_str(), f);
		fclose(f);
	}
	const char *root = getenv("GPU_MAPS_ROOT");
	const std::string cmd = std::string("nvcc -cubin -arch=native --expt-relaxed-constexpr -I") +
				root + "/device -I" + root + "/layout -o " + bin + " " + cu +
				" 2> " + dir + "/cmp.log";
	if (system(cmd.c_str()) != 0) {
		printf("the compare module does not build (%s/cmp.log)\n", dir.c_str());
		exit(2);
	}
	CUmodule m;
	CUfunction f;
	CU(cuModuleLoad(&m, bin.c_str()));
	CU(cuModuleGetFunction(&f, m, "cmp"));
	return f;
}

static void run_map(uint64_t max_entries, const std::string &dir)
{
	printf("map of %lu entries\n", (unsigned long)max_entries);
	uint64_t base = 0, shards = 0;
	gpu_maps_c_hash *h = gpu_maps_c_hash_open(max_entries, &base, &shards);
	if (!h) {
		check(false, "open", "no map");
		return;
	}
	const gpu_maps_dev::hash_geom g = gpu_maps_dev::make_hash_geom(base, max_entries, shards);

	// count
	const uint32_t nkeys = (uint32_t)(max_entries / 2);
	std::vector<uint32_t> keys(nkeys);
	for (uint32_t i = 0; i < nkeys; i++)
		keys[i] = key_of(i, 0x5bd1e995u);
	uint32_t *dk;
	unsigned long long *dbad;
	CK(cudaMalloc(&dk, nkeys * 4));
	CK(cudaMalloc(&dbad, 8));
	CK(cudaMemcpy(dk, keys.data(), nkeys * 4, cudaMemcpyHostToDevice));
	CK(cudaMemset(dbad, 0, 8));
	k_add<<<BLOCKS, THREADS>>>(g, dk, nkeys, dbad);
	CK(cudaDeviceSynchronize());
	unsigned long long bad = 0;
	CK(cudaMemcpy(&bad, dbad, 8, cudaMemcpyDeviceToHost));
	check(bad == 0, "count: every hash_add returned 0", std::to_string(bad) + " did not");
	std::map<uint32_t, uint64_t> want;
	for (uint32_t t = 0; t < (uint32_t)(BLOCKS * THREADS); t++)
		for (uint32_t j = 0; j < ADDS; j++)
			want[keys[(t * ADDS + j) % nkeys]]++;
	const auto got = entries_when(h, max_entries, nkeys);
	check(got == want, "count: the mirror holds every key with its adds",
	      std::to_string(got.size()) + " keys of " + std::to_string(want.size()));

	// compare: the directory as the device holds it, to sort the keys
	const bpftime_devhash::layout l = bpftime_devhash::layout_for(max_entries, shards);
	std::vector<uint64_t> dirw(l.slots);
	CK(cudaMemcpy(dirw.data(), (void *)(base + l.dir), l.slots * 8, cudaMemcpyDeviceToHost));
	std::set<uint32_t> present(keys.begin(), keys.end());
	std::vector<uint32_t> probe;
	int n_sharded = 0, n_single = 0, n_empty = 0, n_other = 0;
	for (uint32_t k : keys) {
		probe.push_back(k);
		uint64_t row = 0;
		for (uint64_t s = 0; s < l.slots; s++)
			if (bpftime_devhash::state_of(dirw[s]) == bpftime_devhash::ST_LIVE &&
			    bpftime_devhash::key_of(dirw[s]) == k)
				row = bpftime_devhash::row_of(dirw[s]);
		(row < l.r ? n_sharded : n_single)++;
	}
	for (uint32_t i = 0; probe.size() < 3 * (size_t)nkeys + 8 && i < 1000000; i++) {
		const uint32_t k = key_of(i, 0x1234567u);
		if (present.count(k))
			continue;
		const uint64_t hd = dirw[bpftime_devhash::home_slot(k, l.log_slots)];
		if (bpftime_devhash::state_of(hd) == bpftime_devhash::ST_EMPTY)
			n_empty++;
		else
			n_other++;
		probe.push_back(k);
	}
	const int n = (int)probe.size();
	const int cb = 16, ct = 64; // threads on every SM, every lane
	const uint64_t outs = (uint64_t)cb * ct * n;
	uint32_t *dp;
	uint64_t *oc, *op;
	CK(cudaMalloc(&dp, n * 4));
	CK(cudaMalloc(&oc, outs * 8));
	CK(cudaMalloc(&op, outs * 8));
	CK(cudaMemcpy(dp, probe.data(), n * 4, cudaMemcpyHostToDevice));
	CUfunction f = compare_kernel(base, max_entries, shards, dir);
	gpu_maps_dev::hash_geom gg = g;
	void *args[] = { &gg, &dp, (void *)&n, &oc, &op };
	CU(cuLaunchKernel(f, cb, 1, 1, ct, 1, 1, 0, nullptr, args, nullptr));
	CK(cudaDeviceSynchronize());
	std::vector<uint64_t> c(outs), p(outs);
	CK(cudaMemcpy(c.data(), oc, outs * 8, cudaMemcpyDeviceToHost));
	CK(cudaMemcpy(p.data(), op, outs * 8, cudaMemcpyDeviceToHost));
	uint64_t differ = 0, zero_present = 0, nonzero_absent = 0;
	for (uint64_t i = 0; i < outs; i++) {
		differ += c[i] != p[i];
		const uint32_t k = probe[i % n];
		if (present.count(k))
			zero_present += c[i] == 0;
		else
			nonzero_absent += c[i] != 0;
	}
	check(differ == 0 && zero_present == 0 && nonzero_absent == 0,
	      "compare: hash_slot equals the emitter's PTX",
	      std::to_string(outs) + " lookups (" + std::to_string(n_sharded) + " keys in sharded rows, " +
		      std::to_string(n_single) + " in single rows, absent: " + std::to_string(n_empty) +
		      " empty home, " + std::to_string(n_other) + " home taken), " + std::to_string(differ) +
		      " differ, " + std::to_string(zero_present) + " present keys 0, " +
		      std::to_string(nonzero_absent) + " absent keys not 0");
	check(n_sharded > 0 && n_empty > 0 && n_other > 0 && (max_entries <= l.r || n_single > 0),
	      "compare: every kind of key met", "see above");

	// full: a new map, 1.5 x max_entries keys, one add each
	gpu_maps_c_hash *h2 = gpu_maps_c_hash_open(max_entries, &base, &shards);
	if (!h2) {
		check(false, "full: open", "no map");
		return;
	}
	const gpu_maps_dev::hash_geom g2 = gpu_maps_dev::make_hash_geom(base, max_entries, shards);
	const uint32_t nk2 = (uint32_t)(max_entries * 3 / 2);
	std::vector<uint32_t> k2(nk2);
	for (uint32_t i = 0; i < nk2; i++)
		k2[i] = key_of(i, 0x2468aceu);
	uint32_t *dk2;
	long long *dret;
	CK(cudaMalloc(&dk2, nk2 * 4));
	CK(cudaMalloc(&dret, nk2 * 8));
	CK(cudaMemcpy(dk2, k2.data(), nk2 * 4, cudaMemcpyHostToDevice));
	k_add_once<<<(nk2 + 255) / 256, 256>>>(g2, dk2, nk2, dret);
	CK(cudaDeviceSynchronize());
	std::vector<long long> ret(nk2);
	CK(cudaMemcpy(ret.data(), dret, nk2 * 8, cudaMemcpyDeviceToHost));
	uint64_t ok = 0, big = 0, other = 0;
	std::set<uint32_t> in;
	for (uint32_t i = 0; i < nk2; i++) {
		if (ret[i] == 0) {
			ok++;
			in.insert(k2[i]);
		} else if (ret[i] == -7) {
			big++;
		} else {
			other++;
		}
	}
	check(ok == max_entries && big == nk2 - max_entries && other == 0,
	      "full: max_entries inserts, the rest -7",
	      std::to_string(ok) + " inserted, " + std::to_string(big) + " -7, " +
		      std::to_string(other) + " other");
	const auto got2 = entries_when(h2, max_entries, max_entries);
	bool ones = got2.size() == max_entries;
	for (auto &e : got2)
		ones = ones && e.second == 1 && in.count(e.first);
	check(ones, "full: the mirror holds the inserted keys, value 1 each",
	      std::to_string(got2.size()) + " keys");
	// the status words of the same delivery: the E2BIG loss count is the -7
	// returns (a key that finds the map full may return without claiming a
	// slot, so refused slots can be fewer), the live slots max_entries
	using namespace bpftime_gpu_maps::model;
	const uint64_t e2big =
		gpu_maps_c_hash_status(h2, DEVHASH_STATUS_COUNTERS + bpftime_devhash::CNT_E2BIG);
	const uint64_t live = gpu_maps_c_hash_status(h2, DEVHASH_STATUS_LIVE);
	check(e2big == big && live == max_entries,
	      "full: the status counts every -7 (E2BIG) and max_entries live",
	      std::to_string(e2big) + " E2BIG, " + std::to_string(live) + " live, " +
		      std::to_string(gpu_maps_c_hash_status(h2, DEVHASH_STATUS_REFUSED)) +
		      " refused slots");
}

int main()
{
	if (!getenv("GPU_MAPS_ROOT")) {
		printf("set GPU_MAPS_ROOT\nFAIL\n");
		return 1;
	}
	CK(cudaFree(0));
	static gpu_maps_host hh = {};
	hh.log = h_log;
	hh.at_exit = h_at_exit;
	gpu_maps_c_set_host(&hh);
	const std::string dir = getenv("DEVICE_HASH_TEST_DIR") ? getenv("DEVICE_HASH_TEST_DIR") : "/tmp";
	run_map(64, dir);
	run_map(2000, dir);
	if (exit_fn)
		exit_fn();
	printf(failures ? "FAIL\n" : "PASS\n");
	return failures ? 1 : 0;
}
