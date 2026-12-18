// recwait_test: the record stream's wait-when-full mode on the C API and the
// CUDA C device forms (checks T1-T5 of the plan's rules).
//
//   recwait_test CASE    (overflow | slow | stall | gone | partial | drop | words | wwords |
//                         ptx | unpub)
//
// wwords: as overflow, the producer writing through record_output_wait_words
// (the record's 4 words by value).
//
// unpub (built with GPU_MAPS_RECWAIT_FAULT=2): one writer reserves a slot in
// the first round and never publishes; the crosser's wait for it ends at the
// bound (GONE), the rest of that round's records are counted as lost at exit,
// and every other attempt is delivered or counted.
//
// ptx: as overflow, the producer a PTX kernel whose record output is the
// emitter's text (gpu_maps_c_record_output_wait, the PTX hosts' path) with
// gpu_maps_c_recstream_ptx() and gpu_maps_c_recwait_ptx() before it.
//
// drop: the same producer on a stream opened without the mode
// (gpu_maps_dev::record_output): records are dropped, counted.
//
// partial: as overflow, then 300 ms after the last synchronize every record
// must have been delivered already, before the layer's exit (the round left
// open by the last launch reaches the consumer through the flush that a
// synchronize starts).
//
// A producer kernel of 2048 x 128 threads writes one 32-byte record per
// thread (its unique id, the launch, the id's complement) into a stream of
// E = 32,768 in wait mode (overflow rounds of 1 MiB, wait bound 1 s), four
// launches. A consumer thread polls every 10 ms (slow: pauses 0.5 s after its
// first batch, under the wait bound; stall: 2 s, over it; gone: never
// polls). Prints the counts and PASS or FAIL.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "gpu_maps.cuh"
#include "gpu_maps_host.h"
#include "gpu_maps_c.h"

#define CK(x)                                                                  \
	do {                                                                   \
		cudaError_t e_ = (x);                                          \
		if (e_) {                                                      \
			printf("%s: %s\n", #x, cudaGetErrorString(e_));        \
			exit(2);                                               \
		}                                                              \
	} while (0)

static const int BLOCKS = 2048, THREADS = 128;
// RECWAIT_TEST_WORDS (default 4, up to 36 = mem_trace's record): word 0 the
// id, word 1 the launch, every other word k a function of (id, k)
#define MAXW 36
__host__ __device__ inline uint64_t wordk(uint64_t id, uint64_t k)
{
	return k == 2 ? ~id : (id * 0x9e3779b97f4a7c15ull) ^ (k << 56) ^ k;
}
static const uint64_t PER_LAUNCH = (uint64_t)BLOCKS * THREADS;

__global__ void produce(uint64_t base, uint64_t geom, uint64_t ctl, uint64_t launch,
			uint64_t id0, unsigned long long *refused, int nw)
{
	const uint64_t id = id0 + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	uint64_t rec[MAXW];
	rec[0] = id;
	rec[1] = launch;
	for (int k = 2; k < nw; k++)
		rec[k] = wordk(id, k);
	const int64_t r = ctl ? gpu_maps_dev::record_output_wait(base, geom, ctl, rec) :
				gpu_maps_dev::record_output(base, geom, rec);
	if (r != 0)
		atomicAdd(refused, 1ull);
}

// The words case: record_output_words (the record by value in registers), 4 words,
// on the plain stream as the drop case
__global__ void produce_words(uint64_t base, uint64_t geom, uint64_t launch, uint64_t id0,
			      unsigned long long *refused)
{
	const uint64_t id = id0 + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	const uint64_t w[4] = { id, launch, wordk(id, 2), wordk(id, 3) };
	if (gpu_maps_dev::record_output_words(base, geom, w) != 0)
		atomicAdd(refused, 1ull);
}

// The wwords case: record_output_wait_words, 4 words by value, on the wait stream
__global__ void produce_wwords(uint64_t base, uint64_t geom, uint64_t ctl, uint64_t launch,
			       uint64_t id0, unsigned long long *refused)
{
	const uint64_t id = id0 + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
	const uint64_t w[4] = { id, launch, wordk(id, 2), wordk(id, 3) };
	if (gpu_maps_dev::record_output_wait_words(base, geom, ctl, w) != 0)
		atomicAdd(refused, 1ull);
}

// ---- the host interface
static std::atomic<uint64_t> syncs{ 0 };
static std::atomic<void (*)(void)> listener{ nullptr };
static void (*exit_fn)(void) = nullptr;
static void h_log(void *, int level, const char *file, int line, const char *text)
{
	if (level >= 3 || getenv("RECWAIT_TEST_VERBOSE"))
		fprintf(stderr, "[gpu_maps %d] %s\n", level, text);
}
static uint64_t h_syncs(void *) { return syncs.load(); }
static void h_listener(void *, void (*fn)(void)) { listener.store(fn); }
static void h_at_exit(void *, void (*fn)(void)) { exit_fn = fn; }
static void app_sync()
{
	CK(cudaDeviceSynchronize());
	syncs.fetch_add(1);
	if (auto fn = listener.load())
		fn();
}

// ---- the consumer
static gpu_maps_c_stream *stream;
static std::vector<uint8_t> seen;
static uint64_t delivered = 0, dups = 0, bad = 0, from_overflow = 0;
static uint64_t slot_b;
static int nw = 4;
static int take(void *, const gpu_maps_c_batch *b)
{
	for (uint32_t i = 0; i < b->count; i++) {
		const uint64_t *r = (const uint64_t *)((const char *)b->data + i * slot_b + 8);
		bool okw = r[0] < seen.size() && b->rec_bytes == (uint32_t)nw * 8;
		for (int k = 2; okw && k < nw; k++)
			okw = r[k] == wordk(r[0], k);
		if (!okw) {
			bad++;
			continue;
		}
		if (seen[r[0]])
			dups++;
		seen[r[0]] = 1;
		delivered++;
		if (b->flags & 2)
			from_overflow++;
	}
	return 0;
}

static uint64_t W(uint32_t w) { return gpu_maps_c_stream_status(stream, GPU_MAPS_C_WAIT_STATUS + w); }

// The ptx case's kernel: k(idbase, launch), one 4-word record per thread.
static CUfunction ptx_kernel(uint64_t base, uint64_t packed, uint64_t ctl)
{
	int emitted = 0;
	char *out = gpu_maps_c_record_output_wait(base, packed, ctl, 7, 1, 32, 1, "%rd2",
						  "%rd3", &emitted);
	if (!out || !emitted) {
		printf("no record output text\n");
		exit(2);
	}
	std::string ptx = std::string(".version 7.8\n.target sm_87\n.address_size 64\n") +
			  gpu_maps_c_recstream_ptx() + "\n" + gpu_maps_c_recwait_ptx() +
			  "\n.visible .entry k(.param .u64 idbase, .param .u64 launch)\n{\n"
			  "\t.local .align 8 .b8 rec[32];\n"
			  "\t.reg .b64 %rd<12>;\n\t.reg .b32 %r<6>;\n"
			  "\tld.param.u64 %rd4, [idbase];\n\tld.param.u64 %rd5, [launch];\n"
			  "\tmov.u32 %r1, %ctaid.x;\n\tmov.u32 %r2, %ntid.x;\n\tmov.u32 %r3, %tid.x;\n"
			  "\tmad.lo.u32 %r4, %r1, %r2, %r3;\n\tcvt.u64.u32 %rd6, %r4;\n"
			  "\tadd.u64 %rd6, %rd6, %rd4;\n\tnot.b64 %rd7, %rd6;\n"
			  "\tst.local.u64 [rec], %rd6;\n\tst.local.u64 [rec+8], %rd5;\n"
			  "\tst.local.u64 [rec+16], %rd7;\n"
			  "\tmul.lo.u64 %rd8, %rd6, 0x9E3779B97F4A7C15U;\n" // wordk(id, 3)
			  "\txor.b64 %rd8, %rd8, 0x0300000000000003U;\n"
			  "\tst.local.u64 [rec+24], %rd8;\n"
			  "\tmov.u64 %rd1, rec;\n\tcvta.local.u64 %rd2, %rd1;\n" +
			  std::string(out) + "\tret;\n}\n";
	gpu_maps_c_free(out);
	CUmodule m;
	CUfunction f;
	char log[8192] = {};
	CUjit_option o[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
	void *v[] = { log, (void *)(uintptr_t)sizeof(log) };
	if (cuModuleLoadDataEx(&m, ptx.c_str(), 2, o, v) != CUDA_SUCCESS ||
	    cuModuleGetFunction(&f, m, "k") != CUDA_SUCCESS) {
		printf("ptx does not load: %s\n", log);
		exit(2);
	}
	return f;
}

int main(int argc, char **argv)
{
	const std::string mode = argc > 1 ? argv[1] : "overflow";
	if (const char *v = getenv("RECWAIT_TEST_WORDS"))
		nw = atoi(v) < 3 ? 3 : (atoi(v) > MAXW ? MAXW : atoi(v));
	const int launches = 4;
	CK(cudaFree(0));
	static gpu_maps_host h = {};
	h.log = h_log;
	h.app_sync_count = h_syncs;
	h.set_app_sync_listener = h_listener;
	h.at_exit = h_at_exit;
	gpu_maps_c_set_host(&h);
	uint64_t base = 0, packed = 0, ctl = 0;
	if (mode == "words" || mode == "wwords")
		nw = 4;
	stream = mode == "drop" || mode == "words" ?
			 gpu_maps_c_stream_open(nw * 8, 0, 0, &base, &packed) :
			 gpu_maps_c_stream_open_wait(nw * 8, 0, 0, 1 << 20, 1000, &base, &packed, &ctl);
	if (!stream) {
		printf("open failed\nFAIL\n");
		return 1;
	}
	slot_b = gpu_maps_c_stream_slot_bytes(stream);
	const uint64_t geom = gpu_maps_c_record_geom(packed, nw * 8);
	CUfunction kf = mode == "ptx" ? ptx_kernel(base, packed, ctl) : nullptr;
	const uint64_t total = PER_LAUNCH * launches;
	seen.assign(total, 0);
	printf("case %s: E %lu, records %lu, ctl %lx\n", mode.c_str(),
	       gpu_maps_c_stream_entries(stream), total, ctl);

	std::atomic<bool> stop{ false };
	std::atomic<int> phase{ 0 };
	std::thread consumer([&] {
		bool paused = false;
		while (!stop.load()) {
			if (mode == "gone") {
				usleep(10000);
				continue;
			}
			const int64_t n = gpu_maps_c_stream_poll(stream, take, nullptr, 0);
			if ((mode == "slow" || mode == "stall") && n > 0 && !paused) {
				paused = true;
				usleep(mode == "slow" ? 500000 : 2000000);
			}
			usleep(10000);
		}
	});

	// device memory, read by a copy: the layer's own kernels may run at
	// any time, and this board has no concurrent managed access
	unsigned long long *refused, refused_h = 0;
	CK(cudaMalloc(&refused, 8));
	CK(cudaMemset(refused, 0, 8));
	double max_launch_s = 0;
	uint64_t id0 = 0;
	for (int l = 0; l < launches; l++) {
		auto t0 = std::chrono::steady_clock::now();
		if (kf) {
			uint64_t a0 = id0, a1 = l;
			void *args[] = { &a0, &a1 };
			if (cuLaunchKernel(kf, BLOCKS, 1, 1, THREADS, 1, 1, 0, 0, args, nullptr) !=
			    CUDA_SUCCESS) {
				printf("launch failed\n");
				return 2;
			}
		} else if (mode == "words") {
			produce_words<<<BLOCKS, THREADS>>>(base, geom, l, id0, refused);
		} else if (mode == "wwords") {
			produce_wwords<<<BLOCKS, THREADS>>>(base, geom, ctl, l, id0, refused);
		} else {
			produce<<<BLOCKS, THREADS>>>(base, geom, ctl, l, id0, refused, nw);
		}
		app_sync();
		const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		if (s > max_launch_s)
			max_launch_s = s;
		id0 += PER_LAUNCH;
	}
	uint64_t missing_before_exit = 0;
	if (mode == "partial") {
		usleep(300000); // the flush after the last synchronize
		while (gpu_maps_c_stream_poll(stream, take, nullptr, 0) > 0) {
		}
		for (uint64_t i = 0; i < total; i++)
			missing_before_exit += !seen[i];
		printf("before the exit: missing %lu\n", missing_before_exit);
	}
	// the end: the layer's exit (its flush and final counts), then the last poll
	if (exit_fn)
		exit_fn();
	stop.store(true);
	consumer.join();
	while (gpu_maps_c_stream_poll(stream, take, nullptr, 0) > 0) {
	}
	CK(cudaMemcpy(&refused_h, refused, 8, cudaMemcpyDeviceToHost));
	const uint64_t drops = gpu_maps_c_stream_status(stream, GPU_MAPS_C_DROPS);
	const uint64_t attempts = gpu_maps_c_stream_status(stream, 4) + W(0);
	uint64_t missing = 0;
	for (uint64_t i = 0; i < total; i++)
		missing += !seen[i];
	printf("delivered %lu (overflow %lu), missing %lu, dups %lu, bad %lu, refused on the GPU %llu\n",
	       delivered, from_overflow, missing, dups, bad, refused_h);
	printf("attempts %lu (stream %lu + from hint %lu), drops %lu, from emit %lu\n", attempts,
	       gpu_maps_c_stream_status(stream, 4), W(0), drops, W(1));
	printf("overflow: written %lu, rounds %lu, enqueued %lu, consumed %lu, waits %lu, rings %lu, flushes %lu (launched %lu), drop gone %lu + host %lu, gone %lu, wait max %.3f s, exit %lu\n",
	       W(2), W(8), W(9), W(10), W(4), W(5), W(6), W(14), W(3), W(11), W(12),
	       W(13) / 1e9, W(15));
	printf("lost unrung %lu, timeouts %lu\n", W(7), W(16));
	printf("longest launch %.3f s\n", max_launch_s);
	// unpub: the stalled writer's attempt is neither written nor dropped
	const uint64_t stalled = mode == "unpub" ? 1 : 0;
	bool ok = attempts == total && delivered + drops + stalled == total && dups == 0 && bad == 0;
	if (mode == "overflow" || mode == "slow" || mode == "partial" || mode == "ptx" ||
	    mode == "wwords")
		ok = ok && missing == 0 && drops == 0 && W(2) > 0 && refused_h == 0;
	if (mode == "slow")
		ok = ok && W(4) > 0 && max_launch_s >= 0.3;
	if (mode == "partial")
		ok = ok && W(6) > 0 && missing_before_exit == 0;
	if (mode == "drop" || mode == "words")
		ok = ok && drops > 0 && W(2) == 0;
	if (mode == "unpub")
		ok = ok && W(12) == 1 && W(16) >= 1 && W(7) > 0 && max_launch_s < 1.0 + 2.0;
	if (mode == "gone" || mode == "stall")
		ok = ok && W(12) == 1 && drops > 0 && max_launch_s < 1.0 + 2.0;
	printf("%s\n", ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}
