// Layout of the GPU record stream (BPF_MAP_TYPE_GPU_RECORD_STREAM_MAP, 1534),
// stage one (one shard, one producer process, fixed-size queue entries).
//
// The one definition of the reservation word, the commit word, the counter
// rows, the device block, the pinned staging, the queue entry header, the
// status words and the geometry rule. Users:
// - the device functions (recstream/recstream.cu) and the reader kernels
//   (recstream/recstream_reader.cu), shipped as ../recstream_ptx.h with
//   every constant and offset below compiled in: after changing this file,
//   regenerate it;
// - the routing pass (the `geom` immediate, the counter rows of the patch-time
//   refusals) and the trampoline's counted refusal;
// - the syscall server's map object (geometry, status words, the queue);
// - the agent's pre-pass and delivery (block, staging, room rule);
// - the tests.
// RECSTREAM_LAYOUT_FP covers the constants and the offsets at sample
// geometries; the device functions return the value they were built with
// from __bpftime_recstream_layout_fp, the reader module holds it in the global
// bpftime_rec_reader_layout_fp, and [recstream-layout] compares both.
//
// Reservation word (one, at block offset 128, alone on its 128-B line):
//   bits 63-6 COUNT  reservations since the reader last wrote the word
//                    (may pass CAP: overshoot); writers add 0x40
//   bits 5-2  LAP    low 4 bits of the open buffer's lap; reader only
//   bit  1    CLOSED 1 = no buffer is open; reader only
//   bit  0    BUF    the open buffer; reader only
//   All zero (the zeroed block) = open, buffer 0, lap 0, nothing reserved.
//   A carry out of COUNT leaves at bit 63; no number of adds changes bits 5-0.
//
// Commit word (word 0 of a slot): 0 = not committed in this lap (zero fill,
// or taken); committed = 1 << 63 | LAP << 44 | words << 32 | i, with words =
// record bytes / 8 (1..128) and i the slot's own index. Bits 62-48 are 0.
//
// Device block (extra_buffer, zeroed before publication):
//   header      [0, 128)       magic, geometry, counters-only flag, the scan
//                              kernel's fault counts, the layout fingerprint
//   word line   [128, 256)     the reservation word at 128
//   reader st.  [256, 512)     rs words (only reader kernels touch them)
//   counters    [512, 16896)   ctr[row][c], 8 rows x 256 (SM group, lane) slots
//   buffers     [16896, ...)   two buffers of E slots of SLOT = 8 + S bytes
// A counters-only block (a process without buffers) is the first 16,896 B,
// with the word closed.
//
// Staging (pinned host memory; host pointer == device pointer, check C2):
//   header      [0, 128)       16 words written by the switch kernel
//   counter sums[128, 640)     per (row, SM group): 8 x 8 words
//   fault counts[640, 704)     TAKE_FAULT, CHAIN_FAULT, TAG_MISMATCH
//   slots       [704, ...)     E slots of SLOT bytes: tag word + S payload
#ifndef BPFTIME_GPU_RECSTREAM_LAYOUT_H
#define BPFTIME_GPU_RECSTREAM_LAYOUT_H

#include <cstdint>

#if defined(__CUDA__) || defined(__CUDACC__)
#define RECSTREAM_HD __attribute__((host)) __attribute__((device))
#else
#define RECSTREAM_HD
#endif

namespace bpftime_recstream
{
constexpr uint32_t TYPE_ID = 1534;

// ------------------------------------------------------------- geometry
constexpr uint64_t KEY_SIZE = 4;
constexpr uint64_t MIN_VALUE_SIZE = 8;
constexpr uint64_t MAX_VALUE_SIZE = 1024;
constexpr uint64_t MAX_RECORD_WORDS = MAX_VALUE_SIZE / 8;
// E must stay below this: slot indices are 24 bits in the queue entries.
constexpr uint64_t ENTRIES_LIMIT = uint64_t(1) << 24;
// Server-side settings (BPFTIME_GPU_REC_MIN_ENTRIES, BPFTIME_GPU_REC_MAX_MB).
constexpr uint64_t DEFAULT_MIN_ENTRIES = 32768;
constexpr uint64_t DEFAULT_MAX_MB = 64;
// Shards per producer (stage one: one reservation word).
constexpr uint64_t NSH = 1;
constexpr uint32_t LOG2_NSH = 0;
// errno values the geometry rule returns (Linux).
constexpr int GEO_OK = 0;
constexpr int GEO_E2BIG = 7;
constexpr int GEO_EINVAL = 22;

// ----------------------------------------------------- reservation word
constexpr uint64_t W_BUF = 1;
constexpr uint64_t W_CLOSED = 2;
constexpr unsigned W_LAP_SHIFT = 2;
constexpr uint64_t W_LAP_MASK = 15;
constexpr unsigned W_COUNT_SHIFT = 6;
constexpr uint64_t W_LOW_MASK = (uint64_t(1) << W_COUNT_SHIFT) - 1;
constexpr uint64_t W_ADD = uint64_t(1) << W_COUNT_SHIFT;
// A closed word: CLOSED with every other low bit 0.
constexpr uint64_t W_CLOSED_WORD = W_CLOSED;

RECSTREAM_HD constexpr uint64_t make_word(uint64_t count, uint64_t lap,
					  bool closed, uint64_t buf)
{
	return (count << W_COUNT_SHIFT) | ((lap & W_LAP_MASK) << W_LAP_SHIFT) |
	       (closed ? W_CLOSED : 0) | (buf & W_BUF);
}
RECSTREAM_HD constexpr uint64_t count_of(uint64_t w)
{
	return w >> W_COUNT_SHIFT;
}
RECSTREAM_HD constexpr uint64_t lap_of(uint64_t w)
{
	return (w >> W_LAP_SHIFT) & W_LAP_MASK;
}
RECSTREAM_HD constexpr bool is_closed(uint64_t w)
{
	return (w & W_CLOSED) != 0;
}
RECSTREAM_HD constexpr uint64_t buf_of(uint64_t w)
{
	return w & W_BUF;
}
// The CLAMP's target: the same low bits with COUNT = count.
RECSTREAM_HD constexpr uint64_t with_count(uint64_t w, uint64_t count)
{
	return (count << W_COUNT_SHIFT) | (w & W_LOW_MASK);
}

// ----------------------------------------------------------- commit word
constexpr uint64_t C_COMMITTED = uint64_t(1) << 63;
constexpr unsigned C_LAP_SHIFT = 44;
constexpr unsigned C_WORDS_SHIFT = 32;
constexpr uint64_t C_WORDS_MASK = 0xff;
constexpr uint64_t C_INDEX_MASK = 0xffffffffull;

RECSTREAM_HD constexpr uint64_t make_commit(uint64_t lap, uint64_t words,
					    uint64_t index)
{
	return C_COMMITTED | ((lap & W_LAP_MASK) << C_LAP_SHIFT) |
	       ((words & C_WORDS_MASK) << C_WORDS_SHIFT) |
	       (index & C_INDEX_MASK);
}
RECSTREAM_HD constexpr bool is_committed(uint64_t c)
{
	return (c & C_COMMITTED) != 0;
}
RECSTREAM_HD constexpr uint64_t commit_lap(uint64_t c)
{
	return (c >> C_LAP_SHIFT) & W_LAP_MASK;
}
RECSTREAM_HD constexpr uint64_t commit_words(uint64_t c)
{
	return (c >> C_WORDS_SHIFT) & C_WORDS_MASK;
}
RECSTREAM_HD constexpr uint64_t commit_index(uint64_t c)
{
	return c & C_INDEX_MASK;
}

// ---------------------------------------------- the routed call's `geom`
// geom = CAP | log2 NSH << 24 | S / 8 << 32 | record words << 40, a 64-bit
// immediate of `call (ret), __bpftime_recstream_emit, (base, geom, ptr)`.
RECSTREAM_HD constexpr uint64_t make_geom(uint64_t cap, uint64_t s_words,
					  uint64_t rec_words)
{
	return (cap & (ENTRIES_LIMIT - 1)) | (uint64_t(LOG2_NSH) << 24) |
	       ((s_words & 0xff) << 32) | ((rec_words & 0xff) << 40);
}
RECSTREAM_HD constexpr uint64_t geom_cap(uint64_t g)
{
	return g & (ENTRIES_LIMIT - 1);
}
RECSTREAM_HD constexpr uint64_t geom_log2_nsh(uint64_t g)
{
	return (g >> 24) & 0xff;
}
RECSTREAM_HD constexpr uint64_t geom_s_words(uint64_t g)
{
	return (g >> 32) & 0xff;
}
RECSTREAM_HD constexpr uint64_t geom_rec_words(uint64_t g)
{
	return (g >> 40) & 0xff;
}

// --------------------------------------------------------- counter rows
// ctr[row][c], c = (%smid & 7) << 5 | lane: 8 SM groups of 32 slots; every
// row counts attempts, and readers sum all 256 slots (the reader kernel each
// group's 32, the host the groups). The device functions (recstream.cu) and
// the routing pass's inline refusal count on their SM group's first slot,
// counter_shard_sm (plan gpu/opt-plan-20261207 step S6: a warp's lanes add to
// one word, combined into one atomic); the trampoline's UNROUTED count keeps
// the lane.
enum : uint32_t {
	CTR_FULL = 0, // refused at the hint: COUNT >= CAP (F1, -ENOSPC)
	CTR_CLOSED = 1, // refused at the hint: word closed (F2, -EAGAIN)
	CTR_SIZE = 2, // patch time: size 0, above S, not a multiple of 8
	CTR_UNROUTED = 3, // the trampoline's counted refusal (-EOPNOTSUPP)
	CTR_NORING = 4, // patch time: this process has no buffers
	CTR_ALIGN = 5, // patch time: not an 8-aligned %SP frame slot
	NUM_CTR_ROWS = 8, // rows 6-7 spare
	CTR_SHARDS = 256,
	CTR_SM_GROUPS = 8,
	CTR_LANES = 32
};
RECSTREAM_HD constexpr uint32_t counter_shard(uint32_t smid, uint32_t laneid)
{
	return ((smid & (CTR_SM_GROUPS - 1)) << 5) | (laneid & (CTR_LANES - 1));
}
RECSTREAM_HD constexpr uint32_t counter_shard_sm(uint32_t smid)
{
	return counter_shard(smid, 0);
}

// Returns of the device functions (negative errno, 3.3).
constexpr int64_t RET_OK = 0;
constexpr int64_t RET_E2BIG = -7;
constexpr int64_t RET_EAGAIN = -11;
constexpr int64_t RET_EFAULT = -14;
constexpr int64_t RET_ENOSPC = -28;
constexpr int64_t RET_EOPNOTSUPP = -95;
constexpr int64_t RET_ENOBUFS = -105;

// ---------------------------------------------------- the device block
constexpr uint64_t HEADER_OFF = 0;
constexpr uint64_t HEADER_BYTES = 128;
constexpr uint64_t WORD_OFF = 128; // NSH = 1: one word, one 128-B line
constexpr uint64_t WORD_LINE_BYTES = 128;
constexpr uint64_t RS_OFF = 256;
constexpr uint64_t RS_BYTES = 256;
constexpr uint64_t CTR_OFF = 512;
constexpr uint64_t CTR_BYTES = uint64_t(NUM_CTR_ROWS) * CTR_SHARDS * 8;
constexpr uint64_t BUF_OFF = CTR_OFF + CTR_BYTES;
constexpr uint64_t COUNTERS_ONLY_BYTES = BUF_OFF;

// Header words (u64).
enum : uint32_t {
	HDR_MAGIC = 0,
	HDR_GEOMETRY = 1, // geometry_word(E, S)
	HDR_COUNTERS_ONLY = 2, // 1: no buffers (the word is closed)
	HDR_TAKE_FAULT = 3, // scan kernel (red), must stay 0
	HDR_CHAIN_FAULT = 4, // scan kernel (red), must stay 0
	HDR_TAG_MISMATCH = 5, // scan kernel (red), must stay 0
	HDR_LAYOUT_FP = 6, // RECSTREAM_LAYOUT_FP of the writing host
	// tests only (the STALL build of recstream.cu): stall k (0, 1) is
	// words HDR_TEST_STALL + TEST_STALL_STRIDE * k and the two after it;
	// its key is (buffer << 32 | slot) + 1, and the first writer of that
	// slot in that buffer (any lap) leaves W4 out and stores the slot's
	// address and its commit word, for a later kernel to commit
	HDR_TEST_STALL = 8,
	HDR_TEST_SLOT = 9,
	HDR_TEST_COMMIT = 10,
	HDR_WORDS = 16
};
constexpr uint32_t TEST_STALLS = 2;
constexpr uint32_t TEST_STALL_STRIDE = 3;
RECSTREAM_HD constexpr uint64_t test_stall_key(uint64_t buf, uint64_t slot)
{
	return (buf << 32 | slot) + 1;
}
constexpr uint64_t MAGIC = 0x34333531636572ull; // "rec1534"

// Reader state words (u64, at RS_OFF). Words 0-23 are written by the switch
// kernel's shard thread only; 24-26 also take the scan kernel's `red`.
enum : uint32_t {
	RS_OPEN = 0, // the open buffer (mirrors BUF of the word)
	RS_CLOSED = 1, // 1 = the word is closed (mirrors CLOSED)
	RS_STATE0 = 2, // state[b]: BS_FREE / BS_ACTIVE / BS_RETIRED
	RS_STATE1 = 3,
	RS_LAP0 = 4, // lap[b]: laps started on b; low 4 bits = LAP
	RS_LAP1 = 5,
	RS_N0 = 6, // n[b]: slots reserved in b's last sealed lap
	RS_N1 = 7,
	RS_EPOCH = 8, // the epoch opened last (the order key)
	RS_EP0 = 9, // ep[b]: epoch of b's current or last lap
	RS_EP1 = 10,
	RS_JOB_PASS = 11,
	RS_JOB_KIND = 12, // JOB_NONE / JOB_FIRST / JOB_RESCAN
	RS_JOB_BUF = 13,
	RS_RESERVED = 16, // cumulative counts
	RS_OVER = 17,
	RS_CLOSED_CUR = 18,
	RS_SEALS = 19,
	RS_DONE0 = 24, // done[b]: slots of b's last sealed lap taken so far
	RS_DONE1 = 25,
	RS_TAKEN = 26, // takes, cumulative, never reset
	RS_WORDS = 32
};
RECSTREAM_HD constexpr uint32_t rs_state(uint32_t b)
{
	return RS_STATE0 + (b & 1);
}
RECSTREAM_HD constexpr uint32_t rs_lap(uint32_t b)
{
	return RS_LAP0 + (b & 1);
}
RECSTREAM_HD constexpr uint32_t rs_n(uint32_t b)
{
	return RS_N0 + (b & 1);
}
RECSTREAM_HD constexpr uint32_t rs_ep(uint32_t b)
{
	return RS_EP0 + (b & 1);
}
RECSTREAM_HD constexpr uint32_t rs_done(uint32_t b)
{
	return RS_DONE0 + (b & 1);
}

// Buffer states. In the zeroed block buffer 0 is open with state 0; no row
// tests the state of the open buffer.
enum : uint32_t { BS_FREE = 0, BS_ACTIVE = 1, BS_RETIRED = 2 };
enum : uint32_t { JOB_NONE = 0, JOB_FIRST = 1, JOB_RESCAN = 2 };
// The switch kernel's rows (STAGE1 section 4); 0 = no row ran.
enum : uint32_t {
	ROW_NONE = 0,
	ROW_X = 1, // final: close
	ROW_S = 2, // switch to the other buffer
	ROW_E = 3, // empty: nothing to seal
	ROW_H = 4, // other buffer free, no grant: hold (CLAMP)
	ROW_B = 5, // other buffer pending: hold (CLAMP)
	ROW_C = 6 // closed: harvest
};
// The switch kernel's flags parameter.
enum : uint32_t { SW_GRANT = 1, SW_LATE_OK = 2, SW_FINAL = 4 };

RECSTREAM_HD constexpr uint64_t word_offset()
{
	return WORD_OFF;
}
RECSTREAM_HD constexpr uint64_t rs_offset(uint32_t word)
{
	return RS_OFF + uint64_t(word) * 8;
}
RECSTREAM_HD constexpr uint64_t header_offset(uint32_t word)
{
	return HEADER_OFF + uint64_t(word) * 8;
}
RECSTREAM_HD constexpr uint64_t counter_offset(uint32_t row, uint32_t c)
{
	return CTR_OFF + (uint64_t(row) * CTR_SHARDS + c) * 8;
}
RECSTREAM_HD constexpr uint64_t slot_bytes(uint64_t s)
{
	return 8 + s;
}
// Slot i of buffer b (NSH = 1: BUF + ((2 s + b) CAP + i) SLOT with s = 0).
RECSTREAM_HD constexpr uint64_t slot_offset(uint64_t e, uint64_t s,
					    uint32_t b, uint64_t i)
{
	return BUF_OFF + ((uint64_t(b & 1) * e) + i) * slot_bytes(s);
}
RECSTREAM_HD constexpr uint64_t device_bytes(uint64_t e, uint64_t s)
{
	return BUF_OFF + 2 * e * slot_bytes(s);
}

// ------------------------------------------------------------- staging
constexpr uint64_t STG_HDR_OFF = 0;
constexpr uint64_t STG_CTR_OFF = 128;
constexpr uint64_t STG_FAULT_OFF =
	STG_CTR_OFF + uint64_t(NUM_CTR_ROWS) * CTR_SM_GROUPS * 8;
constexpr uint64_t STG_SLOTS_OFF = STG_FAULT_OFF + 64;

// Staging header words, written by the switch kernel's shard thread: the
// reader state after the row's bookkeeping, before this pass's scan: a buffer
// sealed in this pass shows its new n and done 0, the other one n and done as
// read in the quiet test (STAGE1 section 4 step 3 says "as read in the quiet
// test"; the room rule's reserve needs the values after the row). The fault
// counts (STG_FAULT_OFF) are those of the scans of earlier passes.
enum : uint32_t {
	SH_PASS = 0,
	SH_INFO = 1, // info_word(...)
	SH_JOB_LAP = 2, // lap[job_buf] (64 bits; the scan checks its low 4)
	SH_JOB_EP = 3, // ep[job_buf]: the entries' epoch
	SH_N0 = 4,
	SH_N1 = 5,
	SH_DONE0 = 6,
	SH_DONE1 = 7,
	SH_LEFT = 8, // COUNT the row left in an open word (the OPEN gauge)
	SH_RESERVED = 9,
	SH_OVER = 10,
	SH_CLOSED_CUR = 11,
	SH_SEALS = 12,
	SH_TAKEN = 13, // takes of earlier passes (UNACCOUNTED_MAX's check)
	SH_EPOCH = 14,
	SH_PEEK = 15, // the peeked word (diagnostic)
	SH_WORDS = 16
};
constexpr uint64_t INFO_CLAMP_TRIED = uint64_t(1) << 26;
constexpr uint64_t INFO_CLAMP_OK = uint64_t(1) << 27;
RECSTREAM_HD constexpr uint64_t info_word(uint32_t row, uint32_t job_kind,
					  uint32_t job_buf, uint32_t open,
					  uint32_t closed, uint32_t state0,
					  uint32_t state1, bool clamp_tried,
					  bool clamp_ok)
{
	return uint64_t(row & 0xff) | (uint64_t(job_kind & 0xff) << 8) |
	       (uint64_t(job_buf & 0xff) << 16) | (uint64_t(open & 1) << 24) |
	       (uint64_t(closed & 1) << 25) |
	       (clamp_tried ? INFO_CLAMP_TRIED : 0) |
	       (clamp_ok ? INFO_CLAMP_OK : 0) |
	       (uint64_t(state0 & 0xff) << 32) | (uint64_t(state1 & 0xff) << 40);
}
RECSTREAM_HD constexpr uint32_t info_row(uint64_t v)
{
	return uint32_t(v & 0xff);
}
RECSTREAM_HD constexpr uint32_t info_job_kind(uint64_t v)
{
	return uint32_t((v >> 8) & 0xff);
}
RECSTREAM_HD constexpr uint32_t info_job_buf(uint64_t v)
{
	return uint32_t((v >> 16) & 0xff);
}
RECSTREAM_HD constexpr uint32_t info_open(uint64_t v)
{
	return uint32_t((v >> 24) & 1);
}
RECSTREAM_HD constexpr uint32_t info_closed(uint64_t v)
{
	return uint32_t((v >> 25) & 1);
}
RECSTREAM_HD constexpr uint32_t info_state(uint64_t v, uint32_t b)
{
	return uint32_t((v >> (32 + 8 * (b & 1))) & 0xff);
}

RECSTREAM_HD constexpr uint64_t staging_header_offset(uint32_t word)
{
	return STG_HDR_OFF + uint64_t(word) * 8;
}
RECSTREAM_HD constexpr uint64_t staging_counter_offset(uint32_t row,
						       uint32_t sm_group)
{
	return STG_CTR_OFF + (uint64_t(row) * CTR_SM_GROUPS + sm_group) * 8;
}
// k: 0 TAKE_FAULT, 1 CHAIN_FAULT, 2 TAG_MISMATCH.
RECSTREAM_HD constexpr uint64_t staging_fault_offset(uint32_t k)
{
	return STG_FAULT_OFF + uint64_t(k) * 8;
}
RECSTREAM_HD constexpr uint64_t staging_tag_offset(uint64_t s, uint64_t i)
{
	return STG_SLOTS_OFF + i * slot_bytes(s);
}
RECSTREAM_HD constexpr uint64_t staging_payload_offset(uint64_t s, uint64_t i)
{
	return staging_tag_offset(s, i) + 8;
}
RECSTREAM_HD constexpr uint64_t staging_bytes(uint64_t e, uint64_t s)
{
	return STG_SLOTS_OFF + e * slot_bytes(s);
}

// --------------------------------------------- shared segment and queue
constexpr uint64_t MAP_HEADER_BYTES = 4096;
constexpr uint64_t PRODUCER_HEADER_BYTES = 4096;
RECSTREAM_HD constexpr uint64_t queue_entries(uint64_t e)
{
	return 2 * e;
}
RECSTREAM_HD constexpr uint64_t queue_bytes(uint64_t e, uint64_t s)
{
	return queue_entries(e) * slot_bytes(s);
}
RECSTREAM_HD constexpr uint64_t shared_bytes(uint64_t e, uint64_t s)
{
	return MAP_HEADER_BYTES + PRODUCER_HEADER_BYTES + queue_bytes(e, s);
}

// Queue entry: one header word, then S payload bytes (the record's
// 8 * words bytes, the rest zeroed).
// header = epoch (low 31 bits) << 33 | LATE << 32 | (words - 1) << 24 | index
constexpr uint64_t QH_EPOCH_MASK = 0x7fffffffull;
constexpr unsigned QH_EPOCH_SHIFT = 33;
constexpr uint64_t QH_LATE = uint64_t(1) << 32;
constexpr unsigned QH_WORDS_SHIFT = 24;
constexpr uint64_t QH_INDEX_MASK = ENTRIES_LIMIT - 1;
RECSTREAM_HD constexpr uint64_t make_entry_header(uint64_t epoch, bool late,
						  uint64_t words,
						  uint64_t index)
{
	return ((epoch & QH_EPOCH_MASK) << QH_EPOCH_SHIFT) |
	       (late ? QH_LATE : 0) | (((words - 1) & 0xff) << QH_WORDS_SHIFT) |
	       (index & QH_INDEX_MASK);
}
RECSTREAM_HD constexpr uint64_t entry_epoch(uint64_t h)
{
	return (h >> QH_EPOCH_SHIFT) & QH_EPOCH_MASK;
}
RECSTREAM_HD constexpr bool entry_late(uint64_t h)
{
	return (h & QH_LATE) != 0;
}
RECSTREAM_HD constexpr uint64_t entry_words(uint64_t h)
{
	return ((h >> QH_WORDS_SHIFT) & 0xff) + 1;
}
RECSTREAM_HD constexpr uint64_t entry_index(uint64_t h)
{
	return h & QH_INDEX_MASK;
}

// --------------------------------------------------------- status words
// Read with bpf_map_lookup_elem on key STATUS_KEY_BASE + w (keys below are
// reserved); the value is S bytes, the word in the first 8.
constexpr uint32_t STATUS_KEY_BASE = 0x40000000u;
enum : uint32_t {
	SW_DELIVERIES = 0,
	SW_STATE = 1, // ST_NONE / ST_LIVE / ST_EXITED / ST_DIED
	SW_OWNER_PID = 2,
	SW_SYNCS_COVERED = 3,
	SW_ATTEMPTS = 4,
	SW_RESERVED = 5,
	SW_ENQUEUED = 6,
	SW_CONSUMED = 7,
	SW_OPEN = 8, // gauge
	SW_PENDING = 9, // gauge
	SW_DROP_FULL = 10,
	SW_DROP_CLOSED = 11,
	SW_DROP_SIZE = 12,
	SW_DROP_ALIGN = 13,
	SW_DROP_UNROUTED = 14,
	SW_DROP_NO_ROOM = 15, // must be 0
	SW_LOST_PENDING_AT_EXIT = 16,
	SW_FAULTS = 17, // TAKE_FAULT + CHAIN_FAULT + TAG_MISMATCH, must be 0
	SW_HELD_PASSES = 18,
	SW_GEOMETRY = 19, // geometry_word(E, S)
	SW_DROP_EXIT_QUEUE_FULL = 20,
	SW_UNACCOUNTED_MAX = 21, // must be 0
	SW_DROP_NORING = 22, // map level
	SW_NORING_SIZE = 23, // map level
	SW_EXIT_DELIVERY = 24,
	SW_READER_STATE = 25, // RD_RUNNING / RD_FAILED_LAUNCH / RD_FAILED_QUERY
	SW_NORING_ALIGN = 26, // map level
	SW_NORING_UNROUTED = 27, // map level
	SW_PRODUCERS_REFUSED = 28, // map level
	NUM_STATUS_WORDS = 29
};
RECSTREAM_HD constexpr bool is_map_level_word(uint32_t w)
{
	return w == SW_DROP_NORING || w == SW_NORING_SIZE ||
	       w == SW_NORING_ALIGN || w == SW_NORING_UNROUTED ||
	       w == SW_PRODUCERS_REFUSED;
}
enum : uint32_t { ST_NONE = 0, ST_LIVE = 1, ST_EXITED = 2, ST_DIED = 3 };
enum : uint32_t {
	RD_RUNNING = 0,
	RD_FAILED_LAUNCH = 1,
	RD_FAILED_QUERY = 2
};

// ------------------------------------- geometry word and map_info packing
// GEOMETRY = E | S / 8 << 24. MapBasicInfo::max_thread_count of a 1534 map
// = GEOMETRY | 1 << 32 when this process has buffers (0 there: a
// counters-only block); extra_buffer = the block (0: the map is refused).
constexpr uint64_t INFO_HAS_BUFFERS = uint64_t(1) << 32;
RECSTREAM_HD constexpr uint64_t geometry_word(uint64_t e, uint64_t s)
{
	return (e & (ENTRIES_LIMIT - 1)) | (((s / 8) & 0xff) << 24);
}
RECSTREAM_HD constexpr uint64_t pack_map_info(uint64_t e, uint64_t s,
					      bool has_buffers)
{
	return geometry_word(e, s) | (has_buffers ? INFO_HAS_BUFFERS : 0);
}
RECSTREAM_HD constexpr uint64_t info_entries(uint64_t v)
{
	return v & (ENTRIES_LIMIT - 1);
}
RECSTREAM_HD constexpr uint64_t info_value_size(uint64_t v)
{
	return ((v >> 24) & 0xff) * 8;
}
RECSTREAM_HD constexpr bool info_has_buffers(uint64_t v)
{
	return (v & INFO_HAS_BUFFERS) != 0;
}

// ------------------------------------------------ geometry from the map
// E = max(max_entries, min_entries), below 2^24, lowered to fit max_bytes;
// the byte cap counts device buffers 2 E SLOT, staging E SLOT, queue
// QE SLOT = 5 E SLOT. A declaration whose own max_entries does not fit
// fails with E2BIG (nothing is halved silently).
struct geometry {
	int err; // GEO_OK, GEO_EINVAL, GEO_E2BIG
	uint64_t s; // value_size
	uint64_t slot; // 8 + S
	uint64_t e; // entries per buffer (= CAP)
	uint64_t qe; // queue entries, 2 E
	bool lowered; // the floor did not fit: E < min_entries
};
RECSTREAM_HD constexpr uint64_t capped_bytes(uint64_t e, uint64_t s)
{
	return 5 * e * slot_bytes(s);
}
RECSTREAM_HD constexpr geometry geometry_for(uint64_t key_size,
					     uint64_t value_size,
					     uint64_t max_entries,
					     uint64_t min_entries,
					     uint64_t max_bytes)
{
	geometry g{};
	if (key_size != KEY_SIZE || value_size < MIN_VALUE_SIZE ||
	    value_size > MAX_VALUE_SIZE || value_size % 8 != 0 ||
	    max_entries == 0) {
		g.err = GEO_EINVAL;
		return g;
	}
	g.s = value_size;
	g.slot = slot_bytes(value_size);
	if (max_entries >= ENTRIES_LIMIT ||
	    capped_bytes(max_entries, value_size) > max_bytes) {
		g.err = GEO_E2BIG;
		return g;
	}
	if (min_entries >= ENTRIES_LIMIT)
		min_entries = ENTRIES_LIMIT - 1;
	uint64_t e = max_entries > min_entries ? max_entries : min_entries;
	if (capped_bytes(e, value_size) > max_bytes) {
		e = max_bytes / (5 * g.slot); // >= max_entries: it fits
		g.lowered = true;
	}
	g.e = e;
	g.qe = queue_entries(e);
	g.err = GEO_OK;
	return g;
}

// ------------------------------------------------------------ fingerprint
// FNV-1a over every constant and the layout at sample geometries.
RECSTREAM_HD constexpr uint64_t fp_mix(uint64_t h, uint64_t v)
{
	for (int i = 0; i < 8; i++) {
		h ^= (v >> (8 * i)) & 0xff;
		h *= 0x100000001b3ull;
	}
	return h;
}
// Host only: device code uses the constant RECSTREAM_LAYOUT_FP.
constexpr uint64_t layout_fingerprint()
{
	const uint64_t sample_entries[] = { 1, 2, 32768, ENTRIES_LIMIT - 1 };
	const uint64_t sample_sizes[] = { 8, 16, 56, 1024 };
	uint64_t h = 0xcbf29ce484222325ull;
	const uint64_t constants[] = {
		TYPE_ID,	 NSH,		  LOG2_NSH,	 W_BUF,
		W_CLOSED,	 W_LAP_SHIFT,	  W_LAP_MASK,	 W_COUNT_SHIFT,
		W_ADD,		 C_COMMITTED,	  C_LAP_SHIFT,	 C_WORDS_SHIFT,
		C_WORDS_MASK,	 C_INDEX_MASK,	  CTR_FULL,	 CTR_CLOSED,
		CTR_SIZE,	 CTR_UNROUTED,	  CTR_NORING,	 CTR_ALIGN,
		NUM_CTR_ROWS,	 CTR_SHARDS,	  HEADER_BYTES,	 WORD_OFF,
		RS_OFF,		 RS_BYTES,	  CTR_OFF,	 BUF_OFF,
		HDR_MAGIC,	 HDR_GEOMETRY,	  HDR_COUNTERS_ONLY,
		HDR_TAKE_FAULT,	 HDR_CHAIN_FAULT, HDR_TAG_MISMATCH,
		HDR_LAYOUT_FP,	 MAGIC,		  RS_OPEN,	 RS_CLOSED,
		HDR_TEST_STALL,	 HDR_TEST_SLOT,	  HDR_TEST_COMMIT,
		TEST_STALLS,	 TEST_STALL_STRIDE, STG_HDR_OFF,
		SH_N1,		 SH_DONE1,
		RS_STATE0,	 RS_LAP0,	  RS_N0,	 RS_EPOCH,
		RS_EP0,		 RS_JOB_PASS,	  RS_JOB_KIND,	 RS_JOB_BUF,
		RS_RESERVED,	 RS_OVER,	  RS_CLOSED_CUR, RS_SEALS,
		RS_DONE0,	 RS_TAKEN,	  BS_FREE,	 BS_ACTIVE,
		BS_RETIRED,	 JOB_NONE,	  JOB_FIRST,	 JOB_RESCAN,
		ROW_X,		 ROW_S,		  ROW_E,	 ROW_H,
		ROW_B,		 ROW_C,		  SW_GRANT,	 SW_LATE_OK,
		SW_FINAL,	 STG_CTR_OFF,	  STG_FAULT_OFF, STG_SLOTS_OFF,
		SH_PASS,	 SH_INFO,	  SH_JOB_LAP,	 SH_JOB_EP,
		SH_N0,		 SH_DONE0,	  SH_LEFT,	 SH_RESERVED,
		SH_OVER,	 SH_CLOSED_CUR,	  SH_SEALS,	 SH_TAKEN,
		SH_EPOCH,	 SH_PEEK,	  INFO_CLAMP_TRIED,
		INFO_CLAMP_OK,	 QH_EPOCH_SHIFT,  QH_LATE,	 QH_WORDS_SHIFT,
		STATUS_KEY_BASE, NUM_STATUS_WORDS, INFO_HAS_BUFFERS
	};
	for (uint64_t c : constants)
		h = fp_mix(h, c);
	for (uint64_t e : sample_entries) {
		for (uint64_t s : sample_sizes) {
			const uint64_t fields[] = {
				slot_offset(e, s, 0, 0),
				slot_offset(e, s, 1, 0),
				slot_offset(e, s, 1, e - 1),
				device_bytes(e, s),
				staging_tag_offset(s, e - 1),
				staging_bytes(e, s),
				shared_bytes(e, s),
				pack_map_info(e, s, true),
				make_geom(e, s / 8, s / 8),
				make_entry_header(e, true, s / 8, e - 1)
			};
			for (uint64_t f : fields)
				h = fp_mix(h, f);
		}
	}
	h = fp_mix(h, make_word(5, 9, true, 1));
	h = fp_mix(h, make_commit(9, 3, 77));
	h = fp_mix(h, counter_offset(CTR_ALIGN, counter_shard(9, 31)));
	h = fp_mix(h, staging_counter_offset(CTR_ALIGN, 7));
	h = fp_mix(h, info_word(ROW_B, JOB_RESCAN, 1, 1, 0, BS_ACTIVE,
				BS_RETIRED, true, false));
	h = fp_mix(h, test_stall_key(1, 7));
	return h;
}

constexpr uint64_t RECSTREAM_LAYOUT_FP = layout_fingerprint();

// The figures of STAGE1 section 2 (16-B records at the default E).
static_assert(device_bytes(32768, 16) == 1589760, "device block");
static_assert(staging_bytes(32768, 16) == 787136, "staging");
static_assert(shared_bytes(32768, 16) == 1581056, "shared segment");
static_assert(COUNTERS_ONLY_BYTES == 16896, "counters-only block");
static_assert(make_word(0, 0, false, 0) == 0,
	      "the zeroed word is open, buffer 0, lap 0");
static_assert(W_CLOSED_WORD == make_word(0, 0, true, 0), "a closed word");
static_assert(HDR_TEST_COMMIT + TEST_STALL_STRIDE * (TEST_STALLS - 1) <
		      HDR_WORDS,
	      "the test stalls fit the header");
static_assert(HDR_WORDS * 8 <= HEADER_BYTES && HEADER_BYTES <= WORD_OFF &&
		      WORD_OFF + WORD_LINE_BYTES <= RS_OFF &&
		      RS_OFF + RS_BYTES <= CTR_OFF,
	      "regions do not overlap");
static_assert(BUF_OFF % 256 == 0 && STG_SLOTS_OFF % 8 == 0,
	      "slots are 8-aligned (W3, the scan's copy)");
static_assert(RS_WORDS * 8 <= RS_BYTES && SH_WORDS * 8 <= STG_CTR_OFF,
	      "reader state and staging header fit");
static_assert(commit_words(make_commit(15, MAX_RECORD_WORDS,
				       ENTRIES_LIMIT - 1)) == MAX_RECORD_WORDS,
	      "128 record words fit the commit word");
static_assert(entry_words(make_entry_header(0, false, MAX_RECORD_WORDS, 0)) ==
		      MAX_RECORD_WORDS,
	      "128 record words fit the entry header");
static_assert(info_value_size(pack_map_info(ENTRIES_LIMIT - 1,
					    MAX_VALUE_SIZE, true)) ==
		      MAX_VALUE_SIZE,
	      "S = 1024 fits the packing");
} // namespace bpftime_recstream

#endif
