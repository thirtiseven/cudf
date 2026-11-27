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

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/whole_stage_jit.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda.h>
#include <cuda/functional>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <nvrtc.h>
#include <thrust/scan.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace whole_stage {

namespace {

constexpr uint64_t kMaxLutSpan = 2097152ULL;  // 8 MiB max L2 direct-address LUT

// Dynamic CUDA driver API loader so libcudf does not introduce a hard link dependency on libcuda.
struct WholeStageDriverApi {
  using fn_mod_load   = CUresult (*)(CUmodule*, void const*);
  using fn_mod_unload = CUresult (*)(CUmodule);
  using fn_mod_func   = CUresult (*)(CUfunction*, CUmodule, char const*);
  using fn_launch     = CUresult (*)(CUfunction,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 CUstream,
                                 void**,
                                 void**);

  fn_mod_load mod_load{nullptr};
  fn_mod_unload mod_unload{nullptr};
  fn_mod_func mod_func{nullptr};
  fn_launch launch{nullptr};

  static WholeStageDriverApi const& get()
  {
    static WholeStageDriverApi api = []() {
      WholeStageDriverApi a{};
      void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (h == nullptr) { h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL); }
      CUDF_EXPECTS(h != nullptr, "whole_stage_jit: unable to dlopen libcuda.so");
      a.mod_load   = reinterpret_cast<fn_mod_load>(dlsym(h, "cuModuleLoadData"));
      a.mod_unload = reinterpret_cast<fn_mod_unload>(dlsym(h, "cuModuleUnload"));
      a.mod_func   = reinterpret_cast<fn_mod_func>(dlsym(h, "cuModuleGetFunction"));
      a.launch     = reinterpret_cast<fn_launch>(dlsym(h, "cuLaunchKernel"));
      CUDF_EXPECTS(a.mod_load && a.mod_unload && a.mod_func && a.launch,
                   "whole_stage_jit: missing CUDA driver symbols");
      return a;
    }();
    return api;
  }
};

// ---------------- Broadcast Probe Table Kernels (L2 Direct LUT + 1:N Chained Hash) ----------------

__device__ __forceinline__ uint64_t ws_mix64(uint64_t k)
{
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

__device__ __forceinline__ bool raw_bit_valid(uint32_t const* mask, uint32_t off, uint32_t row)
{
  if (mask == nullptr) { return true; }
  uint32_t const b = row + off;
  return ((mask[b >> 5] >> (b & 31u)) & 1u) != 0u;
}

__global__ void ws_minmax_keys_kernel(void const* data,
                                      uint32_t const* mask,
                                      uint32_t off,
                                      uint8_t is_i64,
                                      int32_t nrows,
                                      int64_t* out_min,
                                      int64_t* out_max,
                                      uint32_t* out_valid_cnt)
{
  int64_t lmin  = LLONG_MAX;
  int64_t lmax  = LLONG_MIN;
  uint32_t lcnt = 0;
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const v = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    if (v < lmin) lmin = v;
    if (v > lmax) lmax = v;
    ++lcnt;
  }
  using BlockReduce = cub::BlockReduce<int64_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts_min;
  __shared__ typename BlockReduce::TempStorage ts_max;
  __shared__ typename cub::BlockReduce<uint32_t, 256>::TempStorage ts_cnt;
  int64_t const bmin  = BlockReduce(ts_min).Reduce(lmin, cuda::minimum<>{});
  int64_t const bmax  = BlockReduce(ts_max).Reduce(lmax, cuda::maximum<>{});
  uint32_t const bcnt = cub::BlockReduce<uint32_t, 256>(ts_cnt).Sum(lcnt);
  if (threadIdx.x == 0 && bcnt > 0) {
    atomicMin(reinterpret_cast<unsigned long long*>(out_min), static_cast<unsigned long long>(bmin));
    // Signed atomicMax via signed-to-unsigned offset handled in two-step below for general int64
    atomicAdd(out_valid_cnt, bcnt);
    // Use CAS loop for exact signed int64 min/max
    auto* pmin = reinterpret_cast<unsigned long long*>(out_min);
    unsigned long long old_v = *pmin;
    while (bmin < static_cast<int64_t>(old_v)) {
      unsigned long long prev = atomicCAS(pmin, old_v, static_cast<unsigned long long>(bmin));
      if (prev == old_v) break;
      old_v = prev;
    }
    auto* pmax = reinterpret_cast<unsigned long long*>(out_max);
    old_v      = *pmax;
    while (bmax > static_cast<int64_t>(old_v)) {
      unsigned long long prev = atomicCAS(pmax, old_v, static_cast<unsigned long long>(bmax));
      if (prev == old_v) break;
      old_v = prev;
    }
  }
}

__global__ void ws_build_lut_kernel(void const* data,
                                    uint32_t const* mask,
                                    uint32_t off,
                                    uint8_t is_i64,
                                    int32_t nrows,
                                    int64_t lut_min,
                                    int32_t* lut,
                                    uint32_t* dup_flag)
{
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const v = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    uint64_t const idx = static_cast<uint64_t>(v - lut_min);
    int32_t const prev = atomicCAS(&lut[idx], -1, r);
    if (prev != -1) { *dup_flag = 1u; }
  }
}

__global__ void ws_build_hash_kernel(void const* data,
                                     uint32_t const* mask,
                                     uint32_t off,
                                     uint8_t is_i64,
                                     int32_t nrows,
                                     uint32_t ht_mask,
                                     int64_t* ht_keys,
                                     int32_t* ht_head,
                                     int32_t* ht_next)
{
  constexpr long long kEmpty = LLONG_MIN;
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const k = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    uint32_t slot   = static_cast<uint32_t>(ws_mix64(static_cast<uint64_t>(k))) & ht_mask;
    while (true) {
      int64_t const prev = static_cast<int64_t>(atomicCAS(
        reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
        static_cast<unsigned long long>(kEmpty),
        static_cast<unsigned long long>(k)));
      if (prev == kEmpty || prev == k) {
        int32_t const old_h = atomicExch(&ht_head[slot], r);
        ht_next[r]          = old_h;
        break;
      }
      slot = (slot + 1u) & ht_mask;
    }
  }
}

// ---------------- Native Whole-Stage GPU Open-Addressing Hash-Agg Compaction Kernels ----------------

struct alignas(8) WsStageArgs {
  col_source_desc fact_cols[kMaxStageFactCols];
  device_probe_table dims[kMaxStageDims];
  col_source_desc dim_cols[kMaxStageDimCols];
  uint32_t num_rows;
  uint32_t num_fact_cols;
  uint32_t num_dims;
  uint32_t num_dim_cols;
  uint32_t num_group_keys;
  uint32_t num_aggs;
  uint32_t ht_mask;       // capacity - 1 (power of 2)
  uint32_t ht_max_load;   // 65% of capacity
  // Native Open-Addressing Hash-Agg Sink device buffers
  uint32_t* ht_state;     // 0 = empty, 1 = claiming, 2 = occupied
  uint64_t* ht_keys;      // [capacity * kMaxStageGroupKeys]
  uint8_t* ht_null_bits;  // [capacity] (bit k = 1 if group key k is NULL)
  double* ht_f64;         // [capacity * num_aggs]
  long long* ht_i64;      // [capacity * num_aggs]
  unsigned long long* ht_cnt;  // [capacity * num_aggs]
  uint32_t* ht_used_cnt;  // scalar count of claimed groups
  uint32_t* overflow_flag;
  uint32_t* row_progress; // [num_rows] count of already-emitted 1:N matches (0xFFFFFFFFu = row done)
};

__global__ void ws_init_hash_agg_kernel(uint32_t capacity,
                                        uint32_t num_aggs,
                                        uint8_t const* agg_kinds,
                                        uint32_t* ht_state,
                                        double* ht_f64,
                                        long long* ht_i64,
                                        unsigned long long* ht_cnt)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    ht_state[s] = 0u;
    for (uint32_t a = 0; a < num_aggs; ++a) {
      uint32_t const off = s * num_aggs + a;
      uint8_t const k    = agg_kinds[a];
      ht_cnt[off]        = 0ULL;
      if (k == 3u) ht_f64[off] = INFINITY;
      else if (k == 4u) ht_f64[off] = -INFINITY;
      else ht_f64[off] = 0.0;
      if (k == 5u) ht_i64[off] = LLONG_MAX;
      else if (k == 6u) ht_i64[off] = LLONG_MIN;
      else ht_i64[off] = 0LL;
    }
  }
}

__global__ void ws_mark_occupied_kernel(uint32_t const* ht_state,
                                        uint32_t capacity,
                                        uint32_t* out_flags)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    out_flags[s] = (ht_state[s] == 2u) ? 1u : 0u;
  }
}

__global__ void ws_compact_slots_kernel(uint32_t const* ht_state,
                                        uint32_t const* scan_offs,
                                        uint32_t capacity,
                                        uint32_t* occupied_slots)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    if (ht_state[s] == 2u) { occupied_slots[scan_offs[s]] = s; }
  }
}

template <typename T>
__global__ void ws_extract_key_col_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          uint64_t const* ht_keys,
                                          uint8_t const* ht_null_bits,
                                          uint32_t num_keys,
                                          uint32_t key_idx,
                                          T* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    bool const is_null = ((ht_null_bits[s] >> key_idx) & 1u) != 0u;
    out_data[i]        = is_null ? static_cast<T>(0)
                                 : static_cast<T>(static_cast<int64_t>(ht_keys[static_cast<size_t>(s) * num_keys + key_idx]));
    if (out_null_mask != nullptr) {
      if (!is_null) {
        atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
      } else {
        atomicAdd(out_null_cnt, 1u);
      }
    }
  }
}

__global__ void ws_extract_agg_f64_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          double const* ht_f64,
                                          unsigned long long const* ht_cnt,
                                          uint32_t num_aggs,
                                          uint32_t agg_idx,
                                          double* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    uint32_t const off = s * num_aggs + agg_idx;
    bool const valid   = ht_cnt[off] > 0ULL;
    out_data[i]        = valid ? ht_f64[off] : 0.0;
    if (valid) {
      atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
    } else {
      atomicAdd(out_null_cnt, 1u);
    }
  }
}

__global__ void ws_extract_agg_i64_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          long long const* ht_i64,
                                          unsigned long long const* ht_cnt,
                                          uint32_t num_aggs,
                                          uint32_t agg_idx,
                                          uint8_t is_count,
                                          int64_t* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    uint32_t const off = s * num_aggs + agg_idx;
    if (is_count) {
      out_data[i] = static_cast<int64_t>(ht_cnt[off]);
      atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
    } else {
      bool const valid = ht_cnt[off] > 0ULL;
      out_data[i]      = valid ? static_cast<int64_t>(ht_i64[off]) : 0LL;
      if (valid) {
        atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
      } else {
        atomicAdd(out_null_cnt, 1u);
      }
    }
  }
}

// ---------------- Standalone Generic FSST Decode-to-Register Filter Kernel (Phase 2!) ----------------

__device__ __forceinline__ uint64_t fsst_read_offset(void const* offs, uint8_t width, uint32_t idx)
{
  if (width == 1u) return static_cast<uint64_t>(static_cast<uint8_t const*>(offs)[idx]);
  if (width == 2u) return static_cast<uint64_t>(static_cast<uint16_t const*>(offs)[idx]);
  if (width == 4u) return static_cast<uint64_t>(static_cast<uint32_t const*>(offs)[idx]);
  return static_cast<uint64_t const*>(offs)[idx];
}

__device__ __forceinline__ bool fsst_eval_predicate_dev(col_source_desc const& c,
                                                        uint32_t row,
                                                        uint8_t op_kind,
                                                        uint8_t const* lit,
                                                        uint32_t lit_len)
{
  uint64_t const c_beg = fsst_read_offset(c.fsst_offsets, c.elem_width, row);
  uint64_t const c_end = fsst_read_offset(c.fsst_offsets, c.elem_width, row + 1u);
  uint8_t const* codes = c.fsst_codes;
  uint64_t const* syms = c.fsst_symbols;
  uint8_t const* slens = c.fsst_sym_lens;

  // Register-only streaming match (ZERO HBM string allocation!).
  // For EQ (0) and STARTS_WITH (1): early-exit on the VERY FIRST mismatched byte!
  if (op_kind == 0u || op_kind == 1u) {
    uint32_t pos = 0u;
    uint64_t ci  = c_beg;
    while (ci < c_end) {
      uint8_t const code = codes[ci++];
      if (code == 255u) {
        if (ci >= c_end) break;
        uint8_t const b = codes[ci++];
        if (pos < lit_len) {
          if (b != lit[pos]) return false;
          ++pos;
        } else if (op_kind == 0u) {
          return false;
        } else {
          return true;
        }
      } else {
        uint64_t sym       = syms[code];
        uint32_t const sl  = slens[code];
        for (uint32_t j = 0u; j < sl; ++j) {
          uint8_t const b = static_cast<uint8_t>((sym >> (j * 8u)) & 0xFFu);
          if (pos < lit_len) {
            if (b != lit[pos]) return false;
            ++pos;
          } else if (op_kind == 0u) {
            return false;
          } else {
            return true;
          }
        }
      }
      if (op_kind == 1u && pos == lit_len) { return true; }
    }
    return (pos == lit_len);
  }

  // CONTAINS (2) / NOT_CONTAINS (3): streaming KMP-free sliding register window (up to 64B lit)
  if (lit_len == 0u) { return (op_kind == 2u); }
  uint8_t win[64];
  uint32_t wcnt = 0u;
  uint32_t wpos = 0u;
  uint64_t ci   = c_beg;
  bool matched  = false;

  auto push_byte = [&](uint8_t b) {
    if (matched) return;
    if (lit_len <= 64u) {
      win[wpos] = b;
      wpos      = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
      if (wcnt < lit_len) {
        ++wcnt;
        if (wcnt < lit_len) return;
      }
      if (b == lit[lit_len - 1u]) {
        bool ok = true;
        for (uint32_t k = 0u; k < lit_len; ++k) {
          uint32_t const idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
          if (win[idx] != lit[k]) {
            ok = false;
            break;
          }
        }
        if (ok) matched = true;
      }
    }
  };

  while (ci < c_end && !matched) {
    uint8_t const code = codes[ci++];
    if (code == 255u) {
      if (ci >= c_end) break;
      push_byte(codes[ci++]);
    } else {
      uint64_t const sym = syms[code];
      uint32_t const sl  = slens[code];
      for (uint32_t j = 0u; j < sl && !matched; ++j) {
        push_byte(static_cast<uint8_t>((sym >> (j * 8u)) & 0xFFu));
      }
    }
  }
  return (op_kind == 2u) ? matched : !matched;
}

__global__ void ws_fsst_filter_kernel(col_source_desc src,
                                      uint8_t op_kind,
                                      uint8_t const* lit,
                                      uint32_t lit_len,
                                      uint8_t* out_bool)
{
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < src.num_rows;
       r += gridDim.x * blockDim.x) {
    if (src.has_nulls && !raw_bit_valid(src.null_mask, src.col_offset, r)) {
      out_bool[r] = 0u;
    } else {
      out_bool[r] = fsst_eval_predicate_dev(src, r, op_kind, lit, lit_len) ? 1u : 0u;
    }
  }
}

}  // namespace

// ---------------- Shared NVRTC Whole-Stage Device Preamble ----------------
// Exposes pluggable Sources (RAW, DICT, LSHF_FOR256, VORTEX_BITPACKED_FOR, VORTEX_ALP, VORTEX_FSST),
// BroadcastProbe (L2 LUT / 1:N Chained Hash), and Native Open-Addressing Hash-Agg Sink primitives!

std::string const& whole_stage_device_preamble()
{
  static std::string const kPreamble = R"CUDA(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#define WS_MAX_FACT_COLS 24
#define WS_MAX_DIMS 6
#define WS_MAX_DIM_COLS 16
#define WS_MAX_GROUP_KEYS 8

struct __align__(8) WsColSource {
  uint8_t kind;
  uint8_t has_nulls;
  uint8_t elem_width;
  uint8_t bit_width;
  uint32_t col_offset;
  const void* raw_ptr;
  const uint32_t* null_mask;
  const int64_t* min_vals;
  const uint8_t* bit_widths;
  const uint32_t* blk_word_offs;
  const uint64_t* packed_words;
  const int32_t* dict_remap;
  int64_t for_ref_val;
  double inv_scale;
  const uint64_t* fsst_symbols;
  const uint8_t* fsst_sym_lens;
  const uint8_t* fsst_codes;
  const void* fsst_offsets;
  uint32_t num_rows;
  uint32_t extra_flags;
};

struct __align__(8) WsProbeTable {
  const int32_t* lut;
  int64_t lut_min;
  uint64_t lut_span;
  const int64_t* ht_keys;
  const int32_t* ht_head;
  const int32_t* ht_next;
  uint32_t ht_mask;
  uint8_t mode;
  uint8_t key_is_i64;
  uint8_t pad[2];
};

struct __align__(8) WsStageArgs {
  WsColSource fact_cols[WS_MAX_FACT_COLS];
  WsProbeTable dims[WS_MAX_DIMS];
  WsColSource dim_cols[WS_MAX_DIM_COLS];
  uint32_t num_rows;
  uint32_t num_fact_cols;
  uint32_t num_dims;
  uint32_t num_dim_cols;
  uint32_t num_group_keys;
  uint32_t num_aggs;
  uint32_t ht_mask;
  uint32_t ht_max_load;
  uint32_t* ht_state;
  uint64_t* ht_keys;
  uint8_t* ht_null_bits;
  double* ht_f64;
  long long* ht_i64;
  unsigned long long* ht_cnt;
  uint32_t* ht_used_cnt;
  uint32_t* overflow_flag;
  uint32_t* row_progress;
};

__device__ __forceinline__ bool ws_valid(const WsColSource& c, uint32_t row) {
  if (!c.has_nulls || c.null_mask == nullptr) return true;
  uint32_t bit = row + c.col_offset;
  return ((c.null_mask[bit >> 5] >> (bit & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ int64_t ws_unpack_for256(const WsColSource& c, uint32_t row) {
  uint32_t b = row >> 8;
  uint32_t bw = c.bit_widths[b];
  int64_t base = c.min_vals[b];
  if (bw == 0u) return base;
  uint32_t local = row & 255u;
  uint32_t bp = local * bw;
  uint32_t wi = c.blk_word_offs[b] + (bp >> 6);
  uint32_t bo = bp & 63u;
  uint64_t v = c.packed_words[wi] >> bo;
  if (bo + bw > 64u) v |= c.packed_words[wi + 1u] << (64u - bo);
  uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
  return base + (int64_t)(v & mask);
}

__device__ __forceinline__ int64_t ws_unpack_vortex_bp(const WsColSource& c, uint32_t row) {
  uint32_t bw = (uint32_t)c.bit_width;
  if (bw == 0u) return c.for_ref_val;
  uint64_t bp = (uint64_t)row * (uint64_t)bw;
  uint64_t wi = bp >> 6;
  uint32_t bo = (uint32_t)(bp & 63ULL);
  uint64_t v = c.packed_words[wi] >> bo;
  if (bo + bw > 64u) v |= c.packed_words[wi + 1ULL] << (64u - bo);
  uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
  return c.for_ref_val + (int64_t)(v & mask);
}

__device__ __forceinline__ int64_t ws_load_i64(const WsColSource& c, uint32_t row) {
  if (c.kind == 6u) return ws_unpack_for256(c, row);
  if (c.kind == 7u) return ws_unpack_vortex_bp(c, row);
  uint32_t idx = row + c.col_offset;
  if (c.elem_width == 8u) return ((const int64_t*)c.raw_ptr)[idx];
  if (c.elem_width == 4u) return (int64_t)((const int32_t*)c.raw_ptr)[idx];
  if (c.elem_width == 2u) return (int64_t)((const int16_t*)c.raw_ptr)[idx];
  return (int64_t)((const int8_t*)c.raw_ptr)[idx];
}

__device__ __forceinline__ int32_t ws_load_i32(const WsColSource& c, uint32_t row) {
  if (c.kind == 6u) return (int32_t)ws_unpack_for256(c, row);
  if (c.kind == 7u) return (int32_t)ws_unpack_vortex_bp(c, row);
  uint32_t idx = row + c.col_offset;
  int32_t v;
  if (c.kind == 1u) v = (int32_t)((const uint8_t*)c.raw_ptr)[idx];
  else if (c.kind == 2u) v = (int32_t)((const uint16_t*)c.raw_ptr)[idx];
  else if (c.kind == 3u) v = (int32_t)((const int8_t*)c.raw_ptr)[idx];
  else if (c.kind == 4u) v = (int32_t)((const int16_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 4u) v = ((const int32_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 2u) v = (int32_t)((const int16_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 1u) v = (int32_t)((const int8_t*)c.raw_ptr)[idx];
  else v = (int32_t)((const int64_t*)c.raw_ptr)[idx];
  return (c.dict_remap != nullptr) ? c.dict_remap[v] : v;
}

__device__ __forceinline__ double ws_load_f64(const WsColSource& c, uint32_t row) {
  if (c.kind == 6u) return (double)ws_unpack_for256(c, row) * c.inv_scale;
  if (c.kind == 7u || c.kind == 8u) return (double)ws_unpack_vortex_bp(c, row) * c.inv_scale;
  uint32_t idx = row + c.col_offset;
  if (c.elem_width == 8u) return ((const double*)c.raw_ptr)[idx];
  return (double)((const float*)c.raw_ptr)[idx];
}

__device__ __forceinline__ float ws_load_f32(const WsColSource& c, uint32_t row) {
  if (c.kind == 6u) return (float)((double)ws_unpack_for256(c, row) * c.inv_scale);
  if (c.kind == 7u || c.kind == 8u) return (float)((double)ws_unpack_vortex_bp(c, row) * c.inv_scale);
  return ((const float*)c.raw_ptr)[row + c.col_offset];
}

// Generic FSST Decode-to-Register ByteStream (early-exit prefix/eq + compressed eq + streaming contains)
__device__ __forceinline__ uint64_t ws_fsst_off(const WsColSource& c, uint32_t idx) {
  if (c.elem_width == 1u) return (uint64_t)((const uint8_t*)c.fsst_offsets)[idx];
  if (c.elem_width == 2u) return (uint64_t)((const uint16_t*)c.fsst_offsets)[idx];
  if (c.elem_width == 4u) return (uint64_t)((const uint32_t*)c.fsst_offsets)[idx];
  return ((const uint64_t*)c.fsst_offsets)[idx];
}

__device__ __forceinline__ bool ws_fsst_starts_with(const WsColSource& c, uint32_t row,
                                                     const char* lit, uint32_t lit_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  uint32_t pos = 0u;
  while (ci < ce && pos < lit_len) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce) return false;
      if (c.fsst_codes[ci++] != (uint8_t)lit[pos++]) return false;
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      for (uint32_t j = 0u; j < sl && pos < lit_len; ++j) {
        if ((uint8_t)((sym >> (j * 8u)) & 0xFFu) != (uint8_t)lit[pos++]) return false;
      }
    }
  }
  return pos == lit_len;
}

__device__ __forceinline__ bool ws_fsst_equals(const WsColSource& c, uint32_t row,
                                                const char* lit, uint32_t lit_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  uint32_t pos = 0u;
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce || pos >= lit_len) return false;
      if (c.fsst_codes[ci++] != (uint8_t)lit[pos++]) return false;
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      if (pos + sl > lit_len) return false;
      for (uint32_t j = 0u; j < sl; ++j) {
        if ((uint8_t)((sym >> (j * 8u)) & 0xFFu) != (uint8_t)lit[pos++]) return false;
      }
    }
  }
  return pos == lit_len;
}

__device__ __forceinline__ bool ws_fsst_codes_equals(const WsColSource& c, uint32_t row,
                                                      const uint8_t* enc_lit, uint32_t enc_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  if ((ce - ci) != (uint64_t)enc_len) return false;
  for (uint32_t i = 0u; i < enc_len; ++i) {
    if (c.fsst_codes[ci + i] != enc_lit[i]) return false;
  }
  return true;
}

__device__ __forceinline__ bool ws_fsst_contains(const WsColSource& c, uint32_t row,
                                                  const char* lit, uint32_t lit_len) {
  if (lit_len == 0u) return true;
  uint8_t win[64];
  uint32_t wcnt = 0u, wpos = 0u;
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce) break;
      uint8_t b = c.fsst_codes[ci++];
      win[wpos] = b; wpos = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
      if (wcnt < lit_len) ++wcnt;
      if (wcnt == lit_len && b == (uint8_t)lit[lit_len - 1u]) {
        bool ok = true;
        for (uint32_t k = 0u; k < lit_len; ++k) {
          uint32_t idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
          if (win[idx] != (uint8_t)lit[k]) { ok = false; break; }
        }
        if (ok) return true;
      }
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      for (uint32_t j = 0u; j < sl; ++j) {
        uint8_t b = (uint8_t)((sym >> (j * 8u)) & 0xFFu);
        win[wpos] = b; wpos = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
        if (wcnt < lit_len) ++wcnt;
        if (wcnt == lit_len && b == (uint8_t)lit[lit_len - 1u]) {
          bool ok = true;
          for (uint32_t k = 0u; k < lit_len; ++k) {
            uint32_t idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
            if (win[idx] != (uint8_t)lit[k]) { ok = false; break; }
          }
          if (ok) return true;
        }
      }
    }
  }
  return false;
}

// Broadcast Probe Helpers (L2 Direct LUT + 1:N Chained Hash)
__device__ __forceinline__ uint64_t ws_hash64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33; return k;
}

__device__ __forceinline__ int32_t ws_probe_first(const WsProbeTable& t, int64_t key) {
  if (t.mode == 0u) return -1;
  if (t.mode == 1u) {
    uint64_t off = (uint64_t)(key - t.lut_min);
    return (off < t.lut_span) ? t.lut[off] : -1;
  }
  uint32_t slot = (uint32_t)ws_hash64((uint64_t)key) & t.ht_mask;
  while (true) {
    int64_t k = t.ht_keys[slot];
    if (k == key) return t.ht_head[slot];
    if (k == (-9223372036854775807LL - 1LL)) return -1;
    slot = (slot + 1u) & t.ht_mask;
  }
}

__device__ __forceinline__ int32_t ws_probe_next(const WsProbeTable& t, int32_t cur_row) {
  if (t.mode != 2u || cur_row < 0) return -1;
  return t.ht_next[cur_row];
}

// Atomic helpers for native GPU Hash-Agg Sink
__device__ __forceinline__ void ws_atomic_min_f64(double* addr, double val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) <= val) break;
    old = atomicCAS(ull, assumed, __double_as_longlong(val));
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_max_f64(double* addr, double val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) >= val) break;
    old = atomicCAS(ull, assumed, __double_as_longlong(val));
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_min_i64(long long* addr, long long val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if ((long long)assumed <= val) break;
    old = atomicCAS(ull, assumed, (unsigned long long)val);
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_max_i64(long long* addr, long long val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if ((long long)assumed >= val) break;
    old = atomicCAS(ull, assumed, (unsigned long long)val);
  } while (assumed != old);
}

// Native GPU Open-Addressing Hash-Agg Upsert (up to 8 group keys; returns slot >= 0, or -1 on >65% load!)
__device__ __forceinline__ int32_t ws_hash_agg_upsert_n(
    const WsStageArgs* a, const uint64_t* keys, uint8_t nbits) {
  uint32_t nk = a->num_group_keys;
  if (nk == 0u) {
    if (a->ht_state[0] != 2u) {
      if (atomicCAS(&a->ht_state[0], 0u, 1u) == 0u) {
        a->ht_null_bits[0] = 0u;
        __threadfence();
        a->ht_state[0] = 2u;
      } else {
        while (*(volatile uint32_t*)&a->ht_state[0] != 2u) {}
      }
    }
    return 0;
  }
  uint64_t h = ws_hash64(keys[0] ^ ((uint64_t)nbits * 0x9e3779b97f4a7c15ULL));
  for (uint32_t i = 1u; i < nk; ++i) {
    h ^= ws_hash64(keys[i] + (uint64_t)i * 0x517cc1b727220a95ULL);
  }

  uint32_t slot = (uint32_t)h & a->ht_mask;
  uint32_t probes = 0u;
  uint32_t max_probes = a->ht_mask + 1u;
  if (max_probes > 2048u) max_probes = 2048u;

  while (probes < max_probes) {
    uint32_t st = *(volatile uint32_t*)&a->ht_state[slot];
    if (st == 2u) {
      uint64_t* sk = &a->ht_keys[(size_t)slot * nk];
      bool match = (a->ht_null_bits[slot] == nbits);
      for (uint32_t i = 0u; i < nk && match; ++i) {
        if (sk[i] != keys[i]) match = false;
      }
      if (match) return (int32_t)slot;
      slot = (slot + 1u) & a->ht_mask;
      ++probes;
      continue;
    }
    if (st == 0u) {
      if (*(volatile uint32_t*)a->ht_used_cnt >= a->ht_max_load) {
        *a->overflow_flag = 1u;
        return -1;
      }
      if (atomicCAS(&a->ht_state[slot], 0u, 1u) == 0u) {
        uint64_t* sk = &a->ht_keys[(size_t)slot * nk];
        for (uint32_t i = 0u; i < nk; ++i) sk[i] = keys[i];
        a->ht_null_bits[slot] = nbits;
        atomicAdd(a->ht_used_cnt, 1u);
        __threadfence();
        a->ht_state[slot] = 2u;
        return (int32_t)slot;
      }
      continue;
    }
  }
  *a->overflow_flag = 1u;
  return -1;
}
)CUDA";
  return kPreamble;
}

// ---------------- Public Source Builders ----------------

col_source_desc make_raw_source(cudf::column_view const& cv)
{
  col_source_desc cd{};
  cd.num_rows   = static_cast<uint32_t>(cv.size());
  cd.has_nulls  = (cv.nullable() && cv.null_count() > 0) ? 1u : 0u;
  cd.null_mask  = cd.has_nulls ? reinterpret_cast<uint32_t const*>(cv.null_mask()) : nullptr;
  cd.col_offset = static_cast<uint32_t>(cv.offset());

  if (cv.type().id() == cudf::type_id::DICTIONARY32) {
    cudf::dictionary_column_view const dcv(cv);
    auto const idx_col = dcv.indices();
    switch (idx_col.type().id()) {
      case cudf::type_id::UINT8:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_U8);
        cd.elem_width = 1u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::UINT16:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_U16);
        cd.elem_width = 2u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::INT8:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I8);
        cd.elem_width = 1u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::INT16:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I16);
        cd.elem_width = 2u;
        cd.raw_ptr    = idx_col.head();
        break;
      default:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I32);
        cd.elem_width = 4u;
        cd.raw_ptr    = idx_col.head();
        break;
    }
    return cd;
  }

  cd.kind = static_cast<uint8_t>(source_kind::RAW);
  if (cv.type().id() == cudf::type_id::STRING) {
    cd.elem_width = 4u;
    if (cv.size() > 0) {
      cudf::strings_column_view const scv(cv);
      cd.fsst_offsets = scv.offsets().head();
      cd.raw_ptr      = scv.chars_begin(cudf::get_default_stream());
    }
  } else {
    cd.elem_width = static_cast<uint8_t>(cudf::size_of(cv.type()));
    cd.raw_ptr    = cv.head();
  }
  return cd;
}

col_source_desc make_lshf_for256_source(int64_t const* min_vals,
                                        uint8_t const* bit_widths,
                                        uint32_t const* blk_word_offs,
                                        uint64_t const* packed_words,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows,
                                        uint8_t elem_width,
                                        double inv_scale)
{
  col_source_desc cd{};
  cd.kind          = static_cast<uint8_t>(source_kind::LSHF_FOR256);
  cd.has_nulls     = (null_mask != nullptr) ? 1u : 0u;
  cd.null_mask     = null_mask;
  cd.elem_width    = elem_width;
  cd.min_vals      = min_vals;
  cd.bit_widths    = bit_widths;
  cd.blk_word_offs = blk_word_offs;
  cd.packed_words  = packed_words;
  cd.inv_scale     = inv_scale;
  cd.num_rows      = num_rows;
  return cd;
}

col_source_desc make_vortex_fsst_source(uint64_t const* symbols,
                                        uint8_t const* sym_lens,
                                        uint8_t const* codes,
                                        void const* offsets,
                                        uint8_t offset_width,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows)
{
  col_source_desc cd{};
  cd.kind          = static_cast<uint8_t>(source_kind::VORTEX_FSST);
  cd.has_nulls     = (null_mask != nullptr) ? 1u : 0u;
  cd.null_mask     = null_mask;
  cd.elem_width    = offset_width;
  cd.fsst_symbols  = symbols;
  cd.fsst_sym_lens = sym_lens;
  cd.fsst_codes    = codes;
  cd.fsst_offsets  = offsets;
  cd.num_rows      = num_rows;
  return cd;
}

// ---------------- Broadcast Probe Table Implementation ----------------

struct broadcast_probe_table {
  device_probe_table dev{};
  rmm::device_uvector<int32_t> lut_buf;
  rmm::device_uvector<int64_t> ht_keys;
  rmm::device_uvector<int32_t> ht_head;
  rmm::device_uvector<int32_t> ht_next;

  broadcast_probe_table(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
    : lut_buf(0, stream, mr),
      ht_keys(0, stream, mr),
      ht_head(0, stream, mr),
      ht_next(0, stream, mr)
  {
  }
};

broadcast_probe_table* build_broadcast_probe_table(
  cudf::column_view const& key_col,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto tbl = std::make_unique<broadcast_probe_table>(stream, mr);
  auto const tid = key_col.type().id();
  bool const is_i64 =
    (tid == cudf::type_id::INT64 || tid == cudf::type_id::DECIMAL64 || tid == cudf::type_id::TIMESTAMP_MICROSECONDS);
  CUDF_EXPECTS(is_i64 || tid == cudf::type_id::INT32 || tid == cudf::type_id::DECIMAL32 ||
                 tid == cudf::type_id::TIMESTAMP_DAYS,
               "whole_stage::build_broadcast_probe_table requires INT32/INT64/DATE/DECIMAL32/64 key");
  tbl->dev.key_is_i64 = is_i64 ? 1u : 0u;

  int32_t const nrows = key_col.size();
  if (nrows == 0) {
    tbl->dev.mode = 0u;
    return tbl.release();
  }

  uint32_t const* mask =
    (key_col.nullable() && key_col.null_count() > 0)
      ? reinterpret_cast<uint32_t const*>(key_col.null_mask())
      : nullptr;
  uint32_t const off = static_cast<uint32_t>(key_col.offset());

  rmm::device_uvector<int64_t> d_mm(2, stream, mr);
  rmm::device_uvector<uint32_t> d_cnt(1, stream, mr);
  int64_t h_init[2] = {LLONG_MAX, LLONG_MIN};
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_mm.data(), h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(d_cnt.data(), 0, sizeof(uint32_t), stream.get()));

  uint32_t const grid = std::min<uint32_t>((static_cast<uint32_t>(nrows) + 255u) / 256u, 512u);
  ws_minmax_keys_kernel<<<grid, 256, 0, stream.get()>>>(
    key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, d_mm.data(), d_mm.data() + 1, d_cnt.data());

  int64_t h_mm[2] = {0, 0};
  uint32_t h_vcnt = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(h_mm, d_mm.data(), sizeof(h_mm), cudaMemcpyDeviceToHost, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(&h_vcnt, d_cnt.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  if (h_vcnt == 0u || h_mm[0] > h_mm[1]) {
    tbl->dev.mode = 0u;
    return tbl.release();
  }

  uint64_t const span = static_cast<uint64_t>(h_mm[1] - h_mm[0]) + 1ULL;
  if (span <= kMaxLutSpan) {
    tbl->lut_buf.resize(span, stream);
    CUDF_CUDA_TRY(cudaMemsetAsync(tbl->lut_buf.data(), 0xFF, span * sizeof(int32_t), stream.get()));
    rmm::device_uvector<uint32_t> d_dup(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(d_dup.data(), 0, sizeof(uint32_t), stream.get()));
    ws_build_lut_kernel<<<grid, 256, 0, stream.get()>>>(
      key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, h_mm[0], tbl->lut_buf.data(), d_dup.data());
    uint32_t h_dup = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(&h_dup, d_dup.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (h_dup == 0u) {
      tbl->dev.mode     = 1u;
      tbl->dev.lut      = tbl->lut_buf.data();
      tbl->dev.lut_min  = h_mm[0];
      tbl->dev.lut_span = span;
      return tbl.release();
    }
    tbl->lut_buf.resize(0, stream);
  }

  // Fallback: Open-Addressing Chained Hash Table supporting arbitrary 1:N duplicate keys!
  uint32_t cap = 64u;
  while (cap < h_vcnt * 2u) { cap <<= 1u; }
  tbl->ht_keys.resize(cap, stream);
  tbl->ht_head.resize(cap, stream);
  tbl->ht_next.resize(static_cast<size_t>(nrows), stream);

  std::vector<int64_t> empty_k(cap, LLONG_MIN);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    tbl->ht_keys.data(), empty_k.data(), cap * sizeof(int64_t), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(tbl->ht_head.data(), 0xFF, cap * sizeof(int32_t), stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(
    tbl->ht_next.data(), 0xFF, static_cast<size_t>(nrows) * sizeof(int32_t), stream.get()));

  ws_build_hash_kernel<<<grid, 256, 0, stream.get()>>>(
    key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, cap - 1u,
    tbl->ht_keys.data(), tbl->ht_head.data(), tbl->ht_next.data());

  tbl->dev.mode    = 2u;
  tbl->dev.ht_keys = tbl->ht_keys.data();
  tbl->dev.ht_head = tbl->ht_head.data();
  tbl->dev.ht_next = tbl->ht_next.data();
  tbl->dev.ht_mask = cap - 1u;
  return tbl.release();
}

void destroy_broadcast_probe_table(broadcast_probe_table* tbl) { delete tbl; }

device_probe_table get_device_probe_view(broadcast_probe_table const& tbl) { return tbl.dev; }

// ---------------- NVRTC Whole-Stage Program Compiler & Cache ----------------

struct whole_stage_program {
  CUmodule mod{nullptr};
  CUfunction func{nullptr};
  bool cached{false};
};

whole_stage_program* compile_whole_stage_program(std::string const& body_cuda_src,
                                                 std::string const& kernel_name)
{
  static std::mutex cache_mtx;
  static std::unordered_map<std::string, whole_stage_program*> prog_cache;

  std::string const cache_key = kernel_name + "\n" + body_cuda_src;
  {
    std::lock_guard<std::mutex> lk(cache_mtx);
    auto it = prog_cache.find(cache_key);
    if (it != prog_cache.end()) { return it->second; }
  }

  std::string const full_src = whole_stage_device_preamble() + "\n" + body_cuda_src;

  int dev = 0, major = 8, minor = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&dev));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  std::string const arch_opt = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);

  nvrtcProgram nprog{};
  CUDF_EXPECTS(nvrtcCreateProgram(&nprog, full_src.c_str(), "whole_stage_jit.cu", 0, nullptr, nullptr) ==
                 NVRTC_SUCCESS,
               "nvrtcCreateProgram failed in compile_whole_stage_program");
  char const* opts[] = {arch_opt.c_str(), "--std=c++17", "--use_fast_math", "--device-int128"};
  nvrtcResult cr     = nvrtcCompileProgram(nprog, 4, opts);
  if (cr != NVRTC_SUCCESS) {
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(nprog, &log_sz);
    std::string log(log_sz, '\0');
    nvrtcGetProgramLog(nprog, log.data());
    nvrtcDestroyProgram(&nprog);
    CUDF_FAIL("NVRTC compile failed for whole_stage kernel " + kernel_name + ":\n" + log);
  }
  size_t ptx_sz = 0;
  nvrtcGetPTXSize(nprog, &ptx_sz);
  std::string ptx(ptx_sz, '\0');
  nvrtcGetPTX(nprog, ptx.data());
  nvrtcDestroyProgram(&nprog);

  auto* wp   = new whole_stage_program();
  wp->cached = true;
  auto const& api = WholeStageDriverApi::get();
  CUDF_EXPECTS(api.mod_load(&wp->mod, ptx.data()) == CUDA_SUCCESS, "cuModuleLoadData failed");
  CUDF_EXPECTS(api.mod_func(&wp->func, wp->mod, kernel_name.c_str()) == CUDA_SUCCESS,
               "cuModuleGetFunction failed for " + kernel_name);

  std::lock_guard<std::mutex> lk(cache_mtx);
  auto [it, inserted] = prog_cache.emplace(cache_key, wp);
  if (!inserted) {
    api.mod_unload(wp->mod);
    delete wp;
    return it->second;
  }
  return wp;
}

void destroy_whole_stage_program(whole_stage_program* prog)
{
  if (prog != nullptr && !prog->cached) {
    if (prog->mod != nullptr) { WholeStageDriverApi::get().mod_unload(prog->mod); }
    delete prog;
  }
}

// ---------------- Standalone Generic FSST Fused Filter Entry Point ----------------

std::unique_ptr<cudf::column> run_fsst_fused_filter(col_source_desc const& fsst_src,
                                                    uint8_t op_kind,
                                                    std::string const& literal,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(fsst_src.num_rows);
  auto null_buf = (fsst_src.has_nulls && fsst_src.null_mask != nullptr)
                    ? cudf::copy_bitmask(reinterpret_cast<cudf::bitmask_type const*>(fsst_src.null_mask),
                                         static_cast<cudf::size_type>(fsst_src.col_offset),
                                         static_cast<cudf::size_type>(fsst_src.col_offset) + n,
                                         stream,
                                         mr)
                    : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
  auto const nc = (null_buf.size() > 0)
                    ? cudf::null_count(static_cast<cudf::bitmask_type const*>(null_buf.data()), 0, n, stream)
                    : 0;
  auto out_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8}, n, std::move(null_buf), nc, stream, mr);
  if (n > 0) {
    rmm::device_uvector<uint8_t> d_lit(std::max<size_t>(literal.size(), 1u), stream, mr);
    if (!literal.empty()) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        d_lit.data(), literal.data(), literal.size(), cudaMemcpyHostToDevice, stream.get()));
    }
    uint32_t const grid = std::min<uint32_t>((fsst_src.num_rows + 255u) / 256u, 2048u);
    ws_fsst_filter_kernel<<<grid, 256, 0, stream.get()>>>(
      fsst_src, op_kind, d_lit.data(), static_cast<uint32_t>(literal.size()),
      reinterpret_cast<uint8_t*>(out_col->mutable_view().head()));
  }
  return out_col;
}

// ---------------- Native GPU Open-Addressing Hash-Agg Task State ----------------

struct hash_agg_task_state {
  whole_stage_program* prog{nullptr};
  std::vector<cudf::data_type> key_dtypes;
  std::vector<agg_kind> agg_kinds;
  uint32_t capacity{65536u};
  uint32_t max_load{42598u};
  bool any_rows{false};

  rmm::device_uvector<uint8_t> d_agg_kinds;
  rmm::device_uvector<uint32_t> ht_state;
  rmm::device_uvector<uint64_t> ht_keys;
  rmm::device_uvector<uint8_t> ht_null_bits;
  rmm::device_uvector<double> ht_f64;
  rmm::device_uvector<long long> ht_i64;
  rmm::device_uvector<unsigned long long> ht_cnt;
  rmm::device_uvector<uint32_t> ht_used_cnt;
  rmm::device_uvector<uint32_t> overflow_flag;
  rmm::device_buffer d_args;
  std::vector<std::unique_ptr<cudf::table>> flushed_tables;

  hash_agg_task_state(whole_stage_program& p,
                      std::vector<cudf::data_type> const& kd,
                      std::vector<agg_kind> const& ak,
                      uint32_t init_cap,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
    : prog(&p),
      key_dtypes(kd),
      agg_kinds(ak),
      d_agg_kinds(ak.size(), stream, mr),
      ht_state(0, stream, mr),
      ht_keys(0, stream, mr),
      ht_null_bits(0, stream, mr),
      ht_f64(0, stream, mr),
      ht_i64(0, stream, mr),
      ht_cnt(0, stream, mr),
      ht_used_cnt(1, stream, mr),
      overflow_flag(1, stream, mr),
      d_args(sizeof(WsStageArgs), stream, mr)
  {
    CUDF_EXPECTS(kd.size() <= kMaxStageGroupKeys, "whole_stage hash_agg supports up to 4 composite key words");
    CUDF_EXPECTS(!ak.empty() && ak.size() <= kMaxStageAggs, "whole_stage hash_agg supports 1..32 aggs");

    uint32_t cap = 64u;
    if (kd.empty()) {
      cap = 1u;
    } else {
      while (cap < init_cap && cap < (1u << 21)) { cap <<= 1u; }
    }
    capacity = cap;
    max_load = (cap == 1u) ? 1u : static_cast<uint32_t>(cap * 0.55);

    std::vector<uint8_t> h_ak(ak.size());
    for (size_t i = 0; i < ak.size(); ++i) { h_ak[i] = static_cast<uint8_t>(ak[i]); }
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_agg_kinds.data(), h_ak.data(), h_ak.size(), cudaMemcpyHostToDevice, stream.get()));

    allocate_and_reset(stream);
  }

  void allocate_and_reset(cuda::stream_ref stream)
  {
    size_t const na = agg_kinds.size();
    size_t const nk = std::max<size_t>(key_dtypes.size(), 1u);
    ht_state.resize(capacity, stream);
    ht_keys.resize(static_cast<size_t>(capacity) * nk, stream);
    ht_null_bits.resize(capacity, stream);
    ht_f64.resize(static_cast<size_t>(capacity) * na, stream);
    ht_i64.resize(static_cast<size_t>(capacity) * na, stream);
    ht_cnt.resize(static_cast<size_t>(capacity) * na, stream);
    reset_buffers(stream);
  }

  void reset_buffers(cuda::stream_ref stream)
  {
    CUDF_CUDA_TRY(cudaMemsetAsync(ht_used_cnt.data(), 0, sizeof(uint32_t), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(overflow_flag.data(), 0, sizeof(uint32_t), stream.get()));
    uint32_t const grid = std::min<uint32_t>((capacity + 255u) / 256u, 2048u);
    ws_init_hash_agg_kernel<<<grid, 256, 0, stream.get()>>>(
      capacity,
      static_cast<uint32_t>(agg_kinds.size()),
      d_agg_kinds.data(),
      ht_state.data(),
      ht_f64.data(),
      ht_i64.data(),
      ht_cnt.data());
  }

  std::unique_ptr<cudf::table> extract_occupied_table(cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr)
  {
    rmm::device_uvector<uint32_t> d_flags(capacity, stream, mr);
    rmm::device_uvector<uint32_t> d_scan(capacity + 1u, stream, mr);
    uint32_t const grid = std::min<uint32_t>((capacity + 255u) / 256u, 2048u);
    ws_mark_occupied_kernel<<<grid, 256, 0, stream.get()>>>(ht_state.data(), capacity, d_flags.data());
    CUDF_CUDA_TRY(cudaMemsetAsync(d_scan.data() + capacity, 0, sizeof(uint32_t), stream.get()));
    thrust::exclusive_scan(
      rmm::exec_policy_nosync(stream), d_flags.begin(), d_flags.end(), d_scan.begin());

    uint32_t last_flag = 0u, last_scan = 0u;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &last_flag, d_flags.data() + capacity - 1u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &last_scan, d_scan.data() + capacity - 1u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();

    uint32_t const n_occ = last_scan + last_flag;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.reserve(key_dtypes.size() + agg_kinds.size());

    if (n_occ == 0u) {
      for (auto const& dt : key_dtypes) { cols.push_back(cudf::make_empty_column(dt)); }
      for (auto k : agg_kinds) {
        auto dt = (k == agg_kind::SUM_F64 || k == agg_kind::MIN_F64 || k == agg_kind::MAX_F64)
                    ? cudf::data_type{cudf::type_id::FLOAT64}
                    : cudf::data_type{cudf::type_id::INT64};
        cols.push_back(cudf::make_empty_column(dt));
      }
      return std::make_unique<cudf::table>(std::move(cols));
    }

    rmm::device_uvector<uint32_t> occ_slots(n_occ, stream, mr);
    ws_compact_slots_kernel<<<grid, 256, 0, stream.get()>>>(
      ht_state.data(), d_scan.data(), capacity, occ_slots.data());

    uint32_t const eg = std::min<uint32_t>((n_occ + 255u) / 256u, 1024u);
    rmm::device_uvector<uint32_t> d_nc(1, stream, mr);

    for (size_t ki = 0; ki < key_dtypes.size(); ++ki) {
      auto const dt  = key_dtypes[ki];
      auto nmask     = cudf::create_null_mask(static_cast<cudf::size_type>(n_occ), cudf::mask_state::ALL_NULL, stream, mr);
      auto col       = cudf::make_fixed_width_column(dt, static_cast<cudf::size_type>(n_occ), std::move(nmask), 0, stream, mr);
      auto* mptr     = reinterpret_cast<uint32_t*>(col->mutable_view().null_mask());
      CUDF_CUDA_TRY(cudaMemsetAsync(d_nc.data(), 0, sizeof(uint32_t), stream.get()));
      auto const tid = dt.id();
      uint32_t const nk_u = static_cast<uint32_t>(key_dtypes.size());
      if (tid == cudf::type_id::INT64 || tid == cudf::type_id::DECIMAL64 ||
          tid == cudf::type_id::TIMESTAMP_MICROSECONDS) {
        ws_extract_key_col_kernel<int64_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int64_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else if (tid == cudf::type_id::INT32 || tid == cudf::type_id::DECIMAL32 ||
                 tid == cudf::type_id::TIMESTAMP_DAYS) {
        ws_extract_key_col_kernel<int32_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int32_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else if (tid == cudf::type_id::INT16) {
        ws_extract_key_col_kernel<int16_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int16_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else {
        ws_extract_key_col_kernel<int8_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int8_t*>(col->mutable_view().head()), mptr, d_nc.data());
      }
      uint32_t h_nc = 0u;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_nc, d_nc.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      col->set_null_count(static_cast<cudf::size_type>(h_nc));
      cols.push_back(std::move(col));
    }

    for (size_t ai = 0; ai < agg_kinds.size(); ++ai) {
      auto const k = agg_kinds[ai];
      bool const is_f64 = (k == agg_kind::SUM_F64 || k == agg_kind::MIN_F64 || k == agg_kind::MAX_F64);
      auto nmask   = cudf::create_null_mask(static_cast<cudf::size_type>(n_occ), cudf::mask_state::ALL_NULL, stream, mr);
      auto col     = cudf::make_numeric_column(
        cudf::data_type{is_f64 ? cudf::type_id::FLOAT64 : cudf::type_id::INT64},
        static_cast<cudf::size_type>(n_occ), std::move(nmask), 0, stream, mr);
      auto* mptr = reinterpret_cast<uint32_t*>(col->mutable_view().null_mask());
      CUDF_CUDA_TRY(cudaMemsetAsync(d_nc.data(), 0, sizeof(uint32_t), stream.get()));
      if (is_f64) {
        ws_extract_agg_f64_kernel<<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_f64.data(), ht_cnt.data(),
          static_cast<uint32_t>(agg_kinds.size()), static_cast<uint32_t>(ai),
          col->mutable_view().data<double>(), mptr, d_nc.data());
      } else {
        ws_extract_agg_i64_kernel<<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_i64.data(), ht_cnt.data(),
          static_cast<uint32_t>(agg_kinds.size()), static_cast<uint32_t>(ai),
          (k == agg_kind::COUNT_I64) ? 1u : 0u,
          col->mutable_view().data<int64_t>(), mptr, d_nc.data());
      }
      uint32_t h_nc = 0u;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_nc, d_nc.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      col->set_null_count(static_cast<cudf::size_type>(h_nc));
      cols.push_back(std::move(col));
    }
    return std::make_unique<cudf::table>(std::move(cols));
  }
};

hash_agg_task_state* open_hash_agg_task(whole_stage_program& prog,
                                        std::vector<cudf::data_type> const& key_dtypes,
                                        std::vector<agg_kind> const& agg_kinds,
                                        uint32_t initial_capacity,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  return new hash_agg_task_state(prog, key_dtypes, agg_kinds, initial_capacity, stream, mr);
}

void add_batch_whole_stage_agg(hash_agg_task_state& state,
                               std::vector<col_source_desc> const& fact_sources,
                               uint32_t num_rows,
                               std::vector<broadcast_probe_table const*> const& probe_tables,
                               std::vector<col_source_desc> const& dim_payload_sources,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr)
{
  if (num_rows == 0u) { return; }
  CUDF_EXPECTS(fact_sources.size() <= kMaxStageFactCols, "too many fact cols in whole_stage");
  CUDF_EXPECTS(probe_tables.size() <= kMaxStageDims, "too many broadcast dims in whole_stage");
  CUDF_EXPECTS(dim_payload_sources.size() <= kMaxStageDimCols, "too many dim payload cols in whole_stage");

  rmm::device_uvector<uint32_t> d_row_progress(num_rows, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_row_progress.data(), 0, static_cast<size_t>(num_rows) * sizeof(uint32_t), stream.get()));

  uint32_t const grid = std::min<uint32_t>((num_rows + 255u) / 256u, 2048u);

  for (int attempt = 0; attempt < 64; ++attempt) {
    WsStageArgs args{};
    for (size_t i = 0; i < fact_sources.size(); ++i) { args.fact_cols[i] = fact_sources[i]; }
    for (size_t i = 0; i < probe_tables.size(); ++i) { args.dims[i] = probe_tables[i]->dev; }
    for (size_t i = 0; i < dim_payload_sources.size(); ++i) { args.dim_cols[i] = dim_payload_sources[i]; }
    args.num_rows       = num_rows;
    args.num_fact_cols  = static_cast<uint32_t>(fact_sources.size());
    args.num_dims       = static_cast<uint32_t>(probe_tables.size());
    args.num_dim_cols   = static_cast<uint32_t>(dim_payload_sources.size());
    args.num_group_keys = static_cast<uint32_t>(state.key_dtypes.size());
    args.num_aggs       = static_cast<uint32_t>(state.agg_kinds.size());
    args.ht_mask        = state.capacity - 1u;
    args.ht_max_load    = state.max_load;
    args.ht_state       = state.ht_state.data();
    args.ht_keys        = state.ht_keys.data();
    args.ht_null_bits   = state.ht_null_bits.data();
    args.ht_f64         = state.ht_f64.data();
    args.ht_i64         = state.ht_i64.data();
    args.ht_cnt         = state.ht_cnt.data();
    args.ht_used_cnt    = state.ht_used_cnt.data();
    args.overflow_flag  = state.overflow_flag.data();
    args.row_progress   = d_row_progress.data();

    CUDF_CUDA_TRY(cudaMemsetAsync(state.overflow_flag.data(), 0, sizeof(uint32_t), stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      state.d_args.data(), &args, sizeof(WsStageArgs), cudaMemcpyHostToDevice, stream.get()));

    void* arg_ptr   = state.d_args.data();
    void* kparams[] = {&arg_ptr};
    CUresult cr     = WholeStageDriverApi::get().launch(
      state.prog->func, grid, 1, 1, 256, 1, 1, 0, static_cast<CUstream>(stream.get()), kparams, nullptr);
    CUDF_EXPECTS(cr == CUDA_SUCCESS, "cuLaunchKernel failed in add_batch_whole_stage_agg");
    state.any_rows = true;

    if (state.key_dtypes.empty()) {
      // Global reduce (1 slot): never overflows, ZERO stream.sync() per batch!
      return;
    }

    uint32_t h_ovf = 0u;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &h_ovf, state.overflow_flag.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (h_ovf == 0u) { return; }

    // Load factor > 65%: flush occupied groups cleanly, jump to 2M slots to avoid repeated flushes!
    auto flushed = state.extract_occupied_table(stream, mr);
    if (flushed->num_rows() > 0) { state.flushed_tables.push_back(std::move(flushed)); }
    if (state.capacity < (1u << 21)) {
      state.capacity = std::min<uint32_t>(std::max<uint32_t>(state.capacity << 2u, 1u << 20), 1u << 21);
      state.max_load = static_cast<uint32_t>(state.capacity * 0.65);
      state.allocate_and_reset(stream);
    } else {
      state.reset_buffers(stream);
    }
  }
  CUDF_FAIL("whole_stage hash_agg exceeded max overflow flush retries");
}

std::unique_ptr<cudf::table> finish_hash_agg_task(hash_agg_task_state& state,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  for (auto& ft : state.flushed_tables) {
    if (ft && ft->num_rows() > 0) { parts.push_back(std::move(ft)); }
  }
  state.flushed_tables.clear();

  if (state.any_rows) {
    auto cur = state.extract_occupied_table(stream, mr);
    if (cur->num_rows() > 0 || parts.empty()) { parts.push_back(std::move(cur)); }
  } else {
    return state.extract_occupied_table(stream, mr);
  }
  if (parts.size() == 1) { return std::move(parts[0]); }
  std::vector<cudf::table_view> views;
  views.reserve(parts.size());
  for (auto const& t : parts) { views.push_back(t->view()); }
  return cudf::concatenate(views, stream, mr);
}

void destroy_hash_agg_task(hash_agg_task_state* state) { delete state; }

}  // namespace whole_stage
}  // namespace cudf
