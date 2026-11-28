/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace whole_stage {

constexpr uint32_t kMaxStageFactCols    = 24u;
constexpr uint32_t kMaxStageDims        = 6u;
constexpr uint32_t kMaxStageDimCols     = 24u;
constexpr uint32_t kMaxStageGroupKeys   = 12u;  // up to 12 x 64-bit group keys (covers Q67 9-key ROLLUP!)
constexpr uint32_t kMaxStageAggs        = 32u;
constexpr uint32_t kMaxStageConsts      = 64u;  // parameterized literal pool (eliminates per-constant NVRTC recompiles!)

// On-demand preamble feature bitmask (prunes unused helper blocks from NVRTC parse!)
constexpr uint32_t kWsPreambleFor256    = 1u << 0;
constexpr uint32_t kWsPreambleVortexBp  = 1u << 1;
constexpr uint32_t kWsPreambleFsst      = 1u << 2;
constexpr uint32_t kWsPreambleSmem      = 1u << 3;
constexpr uint32_t kWsPreambleMurmur3   = 1u << 4;
constexpr uint32_t kWsPreambleAll       = 0x1Fu;

/**
 * Pluggable device-side column source kinds for Whole-Stage LTO/NVRTC kernels.
 * Decoders execute directly into registers without materializing intermediate HBM columns.
 */
enum class source_kind : uint8_t {
  RAW                  = 0,  // Standard uncompressed cuDF column
  DICT_U8              = 1,  // Zero-copy uint8_t dictionary codes (+ optional int32 remap)
  DICT_U16             = 2,  // Zero-copy uint16_t dictionary codes (+ optional int32 remap)
  DICT_I8              = 3,  // Zero-copy int8_t dictionary codes
  DICT_I16             = 4,  // Zero-copy int16_t dictionary codes
  DICT_I32             = 5,  // Zero-copy int32_t dictionary codes
  LSHF_FOR256          = 6,  // 256-row mini-block FOR + bitpack (+ optional ALP inv_scale)
  VORTEX_BITPACKED_FOR = 7,  // FastLanes 1024-row bitpacked + FoR reference
  VORTEX_ALP           = 8,  // Vortex ALP float/double (+ sparse patches)
  VORTEX_FSST          = 9,  // FSST 255-entry symbol table + codes + offsets (register ByteStream)
  CONSTANT             = 10, // Scalar constant column (e.g. Hive partition column value, zero HBM!)
};

/**
 * Aggregate accumulator kinds supported by native Whole-Stage GPU Hash-Agg Sink.
 */
enum class agg_kind : uint8_t {
  SUM_F64    = 0,
  SUM_I64    = 1,  // Also used for DECIMAL32/DECIMAL64 unscaled int64 sums
  COUNT_I64  = 2,
  MIN_F64    = 3,
  MAX_F64    = 4,
  MIN_I64    = 5,
  MAX_I64    = 6,
  SUM_DEC128 = 7,  // Exact lock-free 128-bit atomic SUM (stores lo in ht_i64, hi in ht_f64 bits!)
};

/**
 * Device-visible column source descriptor (POD, ABI-matched with NVRTC Whole-Stage preamble).
 */
struct alignas(8) col_source_desc {
  uint8_t kind{0};
  uint8_t has_nulls{0};
  uint8_t elem_width{0};      // 1, 2, 4, 8 bytes (or offset width for FSST/STRING)
  uint8_t bit_width{0};       // Fixed bit_width for FastLanes VORTEX_BITPACKED_FOR
  uint32_t col_offset{0};     // Element/bit offset for sliced cuDF column_views
  void const* raw_ptr{nullptr};
  uint32_t const* null_mask{nullptr};
  // Mini-block FOR256 / LSHF / Dict remap fields
  int64_t const* min_vals{nullptr};
  uint8_t const* bit_widths{nullptr};
  uint32_t const* blk_word_offs{nullptr};
  uint64_t const* packed_words{nullptr};
  int32_t const* dict_remap{nullptr};
  // FoR / ALP fields
  int64_t for_ref_val{0};
  double inv_scale{1.0};
  // FSST / VarBin string fields (zero-HBM register ByteStream)
  uint64_t const* fsst_symbols{nullptr};
  uint8_t const* fsst_sym_lens{nullptr};
  uint8_t const* fsst_codes{nullptr};
  void const* fsst_offsets{nullptr};  // u8/u16/u32/u64 offsets per row
  uint32_t num_rows{0};
  uint32_t extra_flags{0};
};

/**
 * Build a col_source_desc from a standard uncompressed cuDF column_view (handles STRING & DICTIONARY32 too).
 */
col_source_desc make_raw_source(cudf::column_view const& cv);

/**
 * Build a col_source_desc for an LSHF FOR256 (+ optional ALP inv_scale) compressed device column.
 */
col_source_desc make_lshf_for256_source(int64_t const* min_vals,
                                        uint8_t const* bit_widths,
                                        uint32_t const* blk_word_offs,
                                        uint64_t const* packed_words,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows,
                                        uint8_t elem_width,
                                        double inv_scale = 1.0);

/**
 * Build a col_source_desc for a device-resident Vortex FSST column (zero-HBM register ByteStream).
 */
col_source_desc make_vortex_fsst_source(uint64_t const* symbols,
                                        uint8_t const* sym_lens,
                                        uint8_t const* codes,
                                        void const* offsets,
                                        uint8_t offset_width,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows);

/**
 * Build a zero-HBM scalar CONSTANT column source (e.g. Hive partition column like ss_sold_date_sk).
 */
col_source_desc make_constant_i64_source(int64_t val,
                                         bool is_null,
                                         uint8_t elem_width,
                                         uint32_t num_rows);

/**
 * Device-visible broadcast probe table descriptor (L2 Direct-Address LUT or Chained Open-Addressing Hash).
 */
struct alignas(8) device_probe_table {
  int32_t const* lut{nullptr};
  int64_t lut_min{0};
  uint64_t lut_span{0};
  int64_t const* ht_keys{nullptr};
  int32_t const* ht_head{nullptr};
  int32_t const* ht_next{nullptr};
  uint32_t ht_mask{0};
  uint8_t mode{0};        // 0 = empty, 1 = L2 direct LUT (unique), 2 = chained hash (1:N duplicates)
  uint8_t key_is_i64{0};
  uint8_t pad[2]{0, 0};
};

struct broadcast_probe_table;

broadcast_probe_table* build_broadcast_probe_table(
  cudf::column_view const& key_col,
  cuda::stream_ref stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

void destroy_broadcast_probe_table(broadcast_probe_table* tbl);

device_probe_table get_device_probe_view(broadcast_probe_table const& tbl);

/**
 * Compiled NVRTC Whole-Stage GPU kernel program (cached by source hash).
 */
struct whole_stage_program;

/**
 * Returns the shared C++/CUDA device preamble (pluggable Sources, FsstByteStream,
 * BroadcastProbe helpers, and Native Open-Addressing Hash-Agg Sink primitives).
 */
std::string const& whole_stage_device_preamble();

whole_stage_program* compile_whole_stage_program(std::string const& body_cuda_src,
                                                 std::string const& kernel_name,
                                                 uint32_t preamble_flags = kWsPreambleAll);

/**
 * Pure-CPU NVRTC compilation to arch-independent PTX (default compute_75) — requires ZERO GPU
 * and ZERO CUDA driver! Safe to invoke once on a CPU-only Spark Driver and ship tiny PTX bytes
 * to all Executors so Executors only call cuModuleLoadData (< 5 ms) instead of running NVRTC!
 */
std::string compile_whole_stage_to_ptx_cpu_only(std::string const& body_cuda_src,
                                                std::string const& kernel_name,
                                                uint32_t preamble_flags = kWsPreambleAll,
                                                std::string const& compute_arch = "compute_75");

/**
 * P4: Pre-compiles the StageIR device helper library into in-memory LTOIR bitcode
 * (zero disk persistence!) so subsequent query compiles link via nvJitLink in ~10-20 ms!
 */
void warmup_whole_stage_lto_helpers(std::string const& compute_arch = "compute_75");

/**
 * Load a precompiled PTX module on an Executor GPU (cached in-process by kernel_name + ptx).
 */
whole_stage_program* load_whole_stage_program_from_ptx(std::string const& ptx,
                                                       std::string const& kernel_name);

void destroy_whole_stage_program(whole_stage_program* prog);

/**
 * Generic FSST decode-to-register filter helper (Phase 2 standalone & Whole-Stage test entry point):
 * Evaluates EQ / STARTS_WITH / CONTAINS / NOT_CONTAINS directly from compressed FSST buffers in
 * GPU registers without materializing uncompressed strings in HBM.
 * op_kind: 0 = EQUALS (early-exit), 1 = STARTS_WITH (early-exit), 2 = CONTAINS, 3 = NOT_CONTAINS.
 */
std::unique_ptr<cudf::column> run_fsst_fused_filter(
  col_source_desc const& fsst_src,
  uint8_t op_kind,
  std::string const& literal,
  cuda::stream_ref stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Per-task persistent Native GPU Open-Addressing Hash-Agg Sink state.
 * Auto-flushes to host-tracked GPU output tables whenever load factor exceeds ~65% so
 * arbitrary cardinality is handled cleanly without OOM or cudf::groupby::get_groups!
 */
struct hash_agg_task_state;

hash_agg_task_state* open_hash_agg_task(
  whole_stage_program& prog,
  std::vector<cudf::data_type> const& key_dtypes,
  std::vector<agg_kind> const& agg_kinds,
  uint32_t initial_capacity         = 65536u,
  std::vector<uint64_t> const& const_bits = {},
  cuda::stream_ref stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Execute one batch through the compiled Whole-Stage kernel (pluggable Sources -> Filter ->
 * Multi-Way Broadcast Probe -> Register Project -> Native Open-Addressing Hash-Agg Sink).
 * Automatically flushes & retries any rows that hit the 65% table load threshold.
 */
void add_batch_whole_stage_agg(
  hash_agg_task_state& state,
  std::vector<col_source_desc> const& fact_sources,
  uint32_t num_rows,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<uint64_t> const& const_bits = {},
  cuda::stream_ref stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Compact all occupied hash-table slots (plus any auto-flushed overflow tables) into ONE
 * partial-aggregate cudf::table ([key_0..key_{nk-1}, agg_0..agg_{na-1}]).
 */
std::unique_ptr<cudf::table> finish_hash_agg_task(
  hash_agg_task_state& state,
  cuda::stream_ref stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

void destroy_hash_agg_task(hash_agg_task_state* state);

/**
 * Phase 3 (Pillar 4-Read): Zero-unpack LSHF Shuffle Frame -> Whole-Stage Hash-Agg Source.
 * Parses an LSHF frame's host header + GPU-resident payload directly into col_source_desc
 * (LSHF_FOR256 / FLOAT_ALP / RAW_FIXED) and runs the Whole-Stage kernel in registers without
 * unpacking the shuffle table into HBM. Returns false if any column uses a codec requiring
 * full decode fallback (e.g. STRING_BIGRAM / NVCOMP_LZ4 / DICT_BITPACK).
 */
bool try_add_lshf_frame_whole_stage_agg(
  hash_agg_task_state& state,
  uint8_t const* host_lshf_hdr,
  size_t host_hdr_len,
  uint8_t const* dev_lshf_base,
  size_t dev_frame_len,
  std::vector<int32_t> const& selected_cols,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<uint64_t> const& const_bits = {},
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * Phase 4 (Pillar 4-Write): Fused Stage (Filter + 0..6 BroadcastProbe + Project) -> Spark Murmur3
 * HashPartition Scatter directly into partition-ordered output columns + partition splits,
 * eliminating intermediate Filter/Project/HashPartition HBM materialization before LSHF pack!
 */
struct stage_partition_result {
  std::unique_ptr<cudf::table> partitioned_table;
  std::vector<int32_t> splits;  // exclusive upper bounds [end_p0, ..., end_p{P-1}], size = num_parts
};

stage_partition_result run_whole_stage_partition_scatter(
  whole_stage_program& count_prog,
  whole_stage_program& scatter_prog,
  std::vector<col_source_desc> const& fact_sources,
  uint32_t num_rows,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<cudf::data_type> const& out_dtypes,
  int32_t num_partitions,
  std::vector<uint64_t> const& const_bits = {},
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * MaterializeSink: 2-pass (block-aggregated count + compact scatter) Whole-Stage execution
 * directly into output cudf::table (subsumes FusedStarJoin Materialize + Filter/Project/SHJ).
 */
std::unique_ptr<cudf::table> run_whole_stage_materialize(
  whole_stage_program& count_prog,
  whole_stage_program& scatter_prog,
  std::vector<col_source_desc> const& fact_sources,
  uint32_t num_rows,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<cudf::data_type> const& out_dtypes,
  std::vector<uint64_t> const& const_bits = {},
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace whole_stage
}  // namespace cudf
