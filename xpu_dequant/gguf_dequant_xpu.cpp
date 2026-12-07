// Native SYCL XPU GGUF dequantization kernels for Intel Arc (DG2 / Xe-HPG).
// Computes in FP32 registers and writes directly to target dtype (bf16/fp16/fp32),
// eliminating chunked PyTorch fallback, H2D constant-tensor syncs, int64 gather,
// and intermediate FP32 weight allocations.

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>

#include <sycl/sycl.hpp>

#include <cstdint>

namespace comfyui_gguf_xpu {
namespace {

using fp16_t = sycl::half;
using bf16_t = sycl::ext::oneapi::bfloat16;

// GGML quantization type IDs (matches gguf.GGMLQuantizationType).
constexpr int64_t GGML_TYPE_Q4_0   = 2;
constexpr int64_t GGML_TYPE_Q4_1   = 3;
constexpr int64_t GGML_TYPE_Q5_0   = 6;
constexpr int64_t GGML_TYPE_Q5_1   = 7;
constexpr int64_t GGML_TYPE_Q8_0   = 8;
constexpr int64_t GGML_TYPE_Q2_K   = 10;
constexpr int64_t GGML_TYPE_Q3_K   = 11;
constexpr int64_t GGML_TYPE_BF16   = 30;
constexpr int64_t GGML_TYPE_Q4_K   = 12;
constexpr int64_t GGML_TYPE_Q5_K   = 13;
constexpr int64_t GGML_TYPE_Q6_K   = 14;
constexpr int64_t GGML_TYPE_IQ4_NL = 20;
constexpr int64_t GGML_TYPE_IQ4_XS = 23;

static inline float iq4_lut(int idx) {
  constexpr int8_t kVals[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10,
         1,   13,  25,  38,  53,  69,  89, 113
  };
  return static_cast<float>(kVals[idx & 15]);
}

constexpr int64_t kMaxGroups = 1LL << 18;  // 262,144 work-groups cap (grid-stride safe)

static inline float load_fp16_le(const uint8_t* p) {
  const uint16_t bits = static_cast<uint16_t>(p[0]) |
                        (static_cast<uint16_t>(p[1]) << 8);
  return static_cast<float>(sycl::bit_cast<fp16_t>(bits));
}

static inline uint16_t load_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static inline uint32_t load_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

template <typename OutT>
static inline OutT cast_out(float v) {
  return static_cast<OutT>(v);
}

// Kernel name tags for clean VTune / SYCL symbol visibility.
template <typename OutT> struct DequantIQ4XSKernel;
template <typename OutT> struct DequantQ5KKernel;
template <typename OutT> struct DequantQ4KKernel;
template <typename OutT> struct DequantQ6KKernel;
template <typename OutT> struct DequantQ80Kernel;
template <typename OutT> struct DequantQ40Kernel;
template <typename OutT> struct DequantQ41Kernel;
template <typename OutT> struct DequantIQ4NLKernel;
template <typename OutT> struct DequantQ50Kernel;
template <typename OutT> struct DequantQ51Kernel;
template <typename OutT> struct DequantQ2KKernel;
template <typename OutT> struct DequantQ3KKernel;
template <typename OutT> struct DequantBF16Kernel;
template <typename OutT> struct DequantBF16Kernel;

// ---------------------------------------------------------------------------
// IQ4_XS: 256 elements / 136 bytes per block.
// Layout: [0..1] fp16 d, [2..3] u16 scales_h, [4..7] u8 scales_l[4],
//         [8..135] u8 qs[128] (8 sub-blocks x 16 bytes -> 32 elements each).
// Geometry: SG=16, 8 sub-groups/WG (WG=128) -> 1 work-group per block.
//   sb = sub-group id (0..7), lane (0..15) reads 1 byte -> 2 coalesced outputs.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_iq4_xs(const uint8_t* src, OutT* dst, int64_t nBlocks,
                   sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;  // 8 sub-blocks per block
  constexpr int64_t kTypeSize = 136;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantIQ4XSKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sb = lid >> 4;     // 0..7
          const int lane = lid & 15;   // 0..15
          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const uint16_t sh16 = load_u16_le(b + 2);
            const uint8_t slByte = b[4 + (sb >> 1)];
            const int sl = (slByte >> ((sb & 1) << 2)) & 0x0F;
            const int sh = (sh16 >> (sb << 1)) & 0x03;
            const float dl = d * static_cast<float>((sl | (sh << 4)) - 32);

            const uint8_t qb = b[8 + sb * 16 + lane];
            const float v0 = dl * iq4_lut(qb & 0x0F);
            const float v1 = dl * iq4_lut(qb >> 4);

            OutT* out = dst + (blk << 8) + (sb << 5);
            out[lane] = cast_out<OutT>(v0);
            out[lane + 16] = cast_out<OutT>(v1);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q5_K: 256 elements / 176 bytes per block.
// Layout: [0..1] fp16 d, [2..3] fp16 dmin, [4..15] u8 scales[12],
//         [16..47] u8 qh[32], [48..175] u8 qs[128].
// Geometry: SG=16, 8 sub-groups/WG (WG=128) -> 1 work-group per block.
//   sb = sub-group id (0..7), lane (0..15) handles j=lane and j=lane+16.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q5_k(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int64_t kTypeSize = 176;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ5KKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sb = lid >> 4;     // 0..7
          const int lane = lid & 15;   // 0..15
          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const float dmin = load_fp16_le(b + 2);
            const uint8_t* sc = b + 4;
            int sVal, mVal;
            if (sb < 4) {
              sVal = sc[sb] & 0x3F;
              mVal = sc[sb + 4] & 0x3F;
            } else {
              sVal = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 2) & 0x30);
              mVal = (sc[sb + 4] >> 4) | ((sc[sb] >> 2) & 0x30);
            }
            const float dl = d * static_cast<float>(sVal);
            const float dm = dmin * static_cast<float>(mVal);

            const uint8_t* qh = b + 16;
            const uint8_t* qs = b + 48 + (sb >> 1) * 32;
            const int shift = (sb & 1) << 2;

            const int q0 = ((qs[lane] >> shift) & 0x0F) |
                           (((qh[lane] >> sb) & 1) << 4);
            const int q1 = ((qs[lane + 16] >> shift) & 0x0F) |
                           (((qh[lane + 16] >> sb) & 1) << 4);

            OutT* out = dst + (blk << 8) + (sb << 5);
            out[lane] = cast_out<OutT>(dl * static_cast<float>(q0) - dm);
            out[lane + 16] = cast_out<OutT>(dl * static_cast<float>(q1) - dm);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q4_K: 256 elements / 144 bytes per block.
// Layout: [0..1] fp16 d, [2..3] fp16 dmin, [4..15] u8 scales[12],
//         [16..143] u8 qs[128].
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q4_k(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int64_t kTypeSize = 144;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ4KKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sb = lid >> 4;
          const int lane = lid & 15;
          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const float dmin = load_fp16_le(b + 2);
            const uint8_t* sc = b + 4;
            int sVal, mVal;
            if (sb < 4) {
              sVal = sc[sb] & 0x3F;
              mVal = sc[sb + 4] & 0x3F;
            } else {
              sVal = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 2) & 0x30);
              mVal = (sc[sb + 4] >> 4) | ((sc[sb] >> 2) & 0x30);
            }
            const float dl = d * static_cast<float>(sVal);
            const float dm = dmin * static_cast<float>(mVal);

            const uint8_t* qs = b + 16 + (sb >> 1) * 32;
            const int shift = (sb & 1) << 2;
            const int q0 = (qs[lane] >> shift) & 0x0F;
            const int q1 = (qs[lane + 16] >> shift) & 0x0F;

            OutT* out = dst + (blk << 8) + (sb << 5);
            out[lane] = cast_out<OutT>(dl * static_cast<float>(q0) - dm);
            out[lane + 16] = cast_out<OutT>(dl * static_cast<float>(q1) - dm);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q6_K: 256 elements / 210 bytes per block.
// Layout: [0..127] u8 ql[128], [128..191] u8 qh[64], [192..207] i8 scales[16],
//         [208..209] fp16 d.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q6_k(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int64_t kTypeSize = 210;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ6KKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sb = lid >> 4;     // 0..7 (32-elem chunks)
          const int lane = lid & 15;   // 0..15
          const int half = sb >> 2;    // 0..1
          const int qtr = sb & 3;      // 0..3
          const int qlOff = half * 64 + (qtr & 1) * 32;
          const int qlShift = (qtr >> 1) << 2;
          const int qhOff = half * 32;
          const int qhShift = qtr << 1;

          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const uint8_t* ql = b;
            const uint8_t* qh = b + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
            const float d = load_fp16_le(b + 208);

            const float dl0 = d * static_cast<float>(sc[sb * 2]);
            const float dl1 = d * static_cast<float>(sc[sb * 2 + 1]);

            const int q0 = (((ql[qlOff + lane] >> qlShift) & 0x0F) |
                            (((qh[qhOff + lane] >> qhShift) & 0x03) << 4)) - 32;
            const int q1 = (((ql[qlOff + lane + 16] >> qlShift) & 0x0F) |
                            (((qh[qhOff + lane + 16] >> qhShift) & 0x03) << 4)) - 32;

            OutT* out = dst + (blk << 8) + (sb << 5);
            out[lane] = cast_out<OutT>(dl0 * static_cast<float>(q0));
            out[lane + 16] = cast_out<OutT>(dl1 * static_cast<float>(q1));
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q8_0: 32 elements / 34 bytes per block.
// Geometry: SG=16, 8 blocks per WG (WG=128). Each lane handles lane & lane+16.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q8_0(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;  // 8
  constexpr int64_t kTypeSize = 34;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ80Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * static_cast<float>(qs[lane]));
            out[lane + 16] = cast_out<OutT>(d * static_cast<float>(qs[lane + 16]));
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q4_0: 32 elements / 18 bytes per block.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q4_0(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;
  constexpr int64_t kTypeSize = 18;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ40Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const uint8_t qb = b[2 + lane];
            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * static_cast<float>(int(qb & 0x0F) - 8));
            out[lane + 16] = cast_out<OutT>(d * static_cast<float>(int(qb >> 4) - 8));
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q4_1: 32 elements / 20 bytes per block.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q4_1(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;
  constexpr int64_t kTypeSize = 20;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ41Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const float m = load_fp16_le(b + 2);
            const uint8_t qb = b[4 + lane];
            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * static_cast<float>(qb & 0x0F) + m);
            out[lane + 16] = cast_out<OutT>(d * static_cast<float>(qb >> 4) + m);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// IQ4_NL: 32 elements / 18 bytes per block.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_iq4_nl(const uint8_t* src, OutT* dst, int64_t nBlocks,
                   sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;
  constexpr int64_t kTypeSize = 18;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantIQ4NLKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const uint8_t qb = b[2 + lane];
            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * iq4_lut(qb & 0x0F));
            out[lane + 16] = cast_out<OutT>(d * iq4_lut(qb >> 4));
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q5_0: 32 elements / 22 bytes per block.
// Layout: [0..1] fp16 d, [2..5] u32 qh, [6..21] u8 qs[16].
// Geometry: same 8-blocks-per-WG layout as Q4_0. Lane handles lane and lane+16;
// the low/high nibble picks the element and bit `lane` of qh supplies the fifth bit.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q5_0(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;
  constexpr int64_t kTypeSize = 22;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ50Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const uint32_t qh = load_u32_le(b + 2);
            const uint8_t qb = b[6 + lane];

            const int xh0 = (qh >> lane) & 1;
            const int xh1 = (qh >> (lane + 16)) & 1;
            const int x0 = ((qb & 0x0F) | (xh0 << 4)) - 16;
            const int x1 = ((qb >> 4) | (xh1 << 4)) - 16;

            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * static_cast<float>(x0));
            out[lane + 16] = cast_out<OutT>(d * static_cast<float>(x1));
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q5_1: 32 elements / 24 bytes per block.
// Layout: [0..1] fp16 d, [2..3] fp16 m, [4..7] u32 qh, [8..23] u8 qs[16].
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q5_1(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kBlocksPerWG = WG / SG;
  constexpr int64_t kTypeSize = 24;
  const int64_t nGroups = (nBlocks + kBlocksPerWG - 1) / kBlocksPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ51Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t blk = g * kBlocksPerWG + sub;
            if (blk >= nBlocks) continue;
            const uint8_t* b = src + blk * kTypeSize;
            const float d = load_fp16_le(b);
            const float m = load_fp16_le(b + 2);
            const uint32_t qh = load_u32_le(b + 4);
            const uint8_t qb = b[8 + lane];

            const int x0 = (qb & 0x0F) | (((qh >> lane) & 1) << 4);
            const int x1 = (qb >> 4) | (((qh >> (lane + 16)) & 1) << 4);

            OutT* out = dst + (blk << 5);
            out[lane] = cast_out<OutT>(d * static_cast<float>(x0) + m);
            out[lane + 16] = cast_out<OutT>(d * static_cast<float>(x1) + m);
          }
        });
  });
}
// ---------------------------------------------------------------------------
// Q2_K: 256 elements / 84 bytes per block.
// Layout: [0..15] u8 scales[16], [16..79] u8 qs[64], [80..81] fp16 d,
//         [82..83] fp16 dmin.
// Geometry: 16 sub-blocks of 16 elements -> WG=256 (16 sub-groups), one
// work-group per block, one lane per element of its 16-element chunk.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q2_k(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 256;
  constexpr int64_t kTypeSize = 84;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ2KKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int j = lid >> 4;    // 0..15 -> 16-element chunk
          const int lane = lid & 15; // 0..15
          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const uint8_t sc = b[j];
            const float d = load_fp16_le(b + 80);
            const float dmin = load_fp16_le(b + 82);
            const float dl = d * static_cast<float>(sc & 0x0F);
            const float ml = dmin * static_cast<float>(sc >> 4);

            // qs holds 4 bytes per 16-element chunk, one byte per 4 elements,
            // so element `lane` lives in byte (lane >> 2) at shift 2*(lane & 3).
            const uint8_t qb = b[16 + ((j >> 3) << 5) + ((j & 1) << 4) + lane];
            const int q = (qb >> (((j >> 1) & 3) << 1)) & 0x03;

            OutT* out = dst + (blk << 8) + (j << 4);
            out[lane] = cast_out<OutT>(dl * static_cast<float>(q) - ml);
          }
        });
  });
}

// ---------------------------------------------------------------------------
// Q3_K: 256 elements / 110 bytes per block.
// Layout: [0..31] u8 hmask[32], [32..95] u8 qs[64], [96..107] u8 scales[12],
//         [108..109] fp16 d.
// Geometry: as Q2_K. The top scale bit comes from a 2-bit packed table and the
// sign is carried by hmask: an unset bit means the value is negative.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_q3_k(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 256;
  constexpr int64_t kTypeSize = 110;
  const int64_t launchGroups = nBlocks < kMaxGroups ? nBlocks : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantQ3KKernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int j = lid >> 4;
          const int lane = lid & 15;
          for (int64_t blk = static_cast<int64_t>(item.get_group_linear_id());
               blk < nBlocks; blk += launchGroups) {
            const uint8_t* b = src + blk * kTypeSize;
            const uint8_t* sc = b + 96;
            const float d = load_fp16_le(b + 108);

            // 16 six-bit scales packed into 12 bytes; each scale is signed.
            const int lo = (sc[j & 7] >> ((j >> 3) << 2)) & 0x0F;
            const int hi = (sc[8 + (j & 3)] >> ((j >> 2) << 1)) & 0x03;
            const float dl = d * static_cast<float>((lo | (hi << 4)) - 32);

            const uint8_t qb = b[32 + ((j >> 3) << 5) + ((j & 1) << 4) + lane];
            const int ql = (qb >> (((j >> 1) & 3) << 1)) & 0x03;
            // hmask runs over two 16-byte halves; bit j/2 of the byte at
            // lane + 16*(j&1) carries the sign of chunk j.
            const int hb = (b[((j & 1) << 4) + lane] >> (j >> 1)) & 1;
            const int q = ql - (1 - hb) * 4;

            OutT* out = dst + (blk << 8) + (j << 4);
            out[lane] = cast_out<OutT>(dl * static_cast<float>(q));
          }
        });
  });
}
// ---------------------------------------------------------------------------
// BF16: one 16-bit value per "block"; gguf reports block_size 1, type_size 2.
// Geometry: pairs of bf16 are loaded as one u32 and widened to fp32.
// SG=16, WG=128 -> 8 sub-groups, each handling 32 values per iteration.
// ---------------------------------------------------------------------------
template <typename OutT>
void launch_bf16(const uint8_t* src, OutT* dst, int64_t nBlocks,
                 sycl::queue& q) {
  constexpr int SG = 16;
  constexpr int WG = 128;
  constexpr int kValuesPerGroup = 32;
  constexpr int kValuesPerWG = (WG / SG) * kValuesPerGroup;
  const int64_t nValues = nBlocks;
  const int64_t nGroups = (nValues + kValuesPerWG - 1) / kValuesPerWG;
  const int64_t launchGroups = nGroups < kMaxGroups ? nGroups : kMaxGroups;
  const size_t globalSize = static_cast<size_t>(launchGroups) * WG;
  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<DequantBF16Kernel<OutT>>(
        sycl::nd_range<1>(sycl::range<1>(globalSize), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int sub = lid >> 4;
          const int lane = lid & 15;
          for (int64_t g = static_cast<int64_t>(item.get_group_linear_id());
               g < nGroups; g += launchGroups) {
            const int64_t base = g * kValuesPerWG + sub * kValuesPerGroup;
            if (base >= nValues) continue;
            const int64_t remaining = nValues - base;
            const int count = remaining < kValuesPerGroup ? static_cast<int>(remaining) : kValuesPerGroup;
            OutT* out = dst + base;
            // Two bf16 share a u32; widening is a 16-bit left shift.
            for (int p = lane; p < count; p += SG) {
              const int64_t idx = base + p;
              const uint32_t word = load_u32_le(src + (idx >> 1) * 4);
              const uint32_t bits = (idx & 1) ? (word >> 16) : (word & 0xFFFFu);
              out[p] = cast_out<OutT>(sycl::bit_cast<float>(bits << 16));
            }
          }
        });
  });
}

template <typename OutT>
void dispatch_qtype(int64_t qtype, const uint8_t* src, OutT* dst,
                    int64_t nBlocks, sycl::queue& q) {
  switch (qtype) {
    case GGML_TYPE_IQ4_XS: launch_iq4_xs<OutT>(src, dst, nBlocks, q); break;
    case GGML_TYPE_Q5_K:   launch_q5_k<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q4_K:   launch_q4_k<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q6_K:   launch_q6_k<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q8_0:   launch_q8_0<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q4_0:   launch_q4_0<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q4_1:   launch_q4_1<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_IQ4_NL: launch_iq4_nl<OutT>(src, dst, nBlocks, q); break;
    case GGML_TYPE_Q5_0:   launch_q5_0<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q5_1:   launch_q5_1<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q2_K:   launch_q2_k<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_Q3_K:   launch_q3_k<OutT>(src, dst, nBlocks, q);   break;
    case GGML_TYPE_BF16:   launch_bf16<OutT>(src, dst, nBlocks, q);   break;
    default:
      TORCH_CHECK(false, "comfyui_gguf_xpu: unsupported qtype ", qtype);
  }
}

at::Tensor dequantize_xpu(const at::Tensor& blocks, int64_t qtype,
                          at::ScalarType outDtype) {
  TORCH_CHECK(blocks.device().is_xpu(), "blocks must be on XPU");
  TORCH_CHECK(blocks.scalar_type() == at::kByte, "blocks must be uint8");
  TORCH_CHECK(blocks.dim() == 2, "blocks must be 2D [n_blocks, type_size]");

  int64_t blockSize = 0;
  int64_t expectedTypeSize = 0;
  switch (qtype) {
    case GGML_TYPE_IQ4_XS: blockSize = 256; expectedTypeSize = 136; break;
    case GGML_TYPE_Q5_K:   blockSize = 256; expectedTypeSize = 176; break;
    case GGML_TYPE_Q4_K:   blockSize = 256; expectedTypeSize = 144; break;
    case GGML_TYPE_Q6_K:   blockSize = 256; expectedTypeSize = 210; break;
    case GGML_TYPE_Q8_0:   blockSize = 32;  expectedTypeSize = 34;  break;
    case GGML_TYPE_Q4_0:   blockSize = 32;  expectedTypeSize = 18;  break;
    case GGML_TYPE_Q4_1:   blockSize = 32;  expectedTypeSize = 20;  break;
    case GGML_TYPE_IQ4_NL: blockSize = 32;  expectedTypeSize = 18;  break;
    case GGML_TYPE_Q5_0:   blockSize = 32;  expectedTypeSize = 22;  break;
    case GGML_TYPE_Q5_1:   blockSize = 32;  expectedTypeSize = 24;  break;
    case GGML_TYPE_Q2_K:   blockSize = 256; expectedTypeSize = 84;  break;
    case GGML_TYPE_Q3_K:   blockSize = 256; expectedTypeSize = 110; break;
    case GGML_TYPE_BF16:   blockSize = 1;   expectedTypeSize = 2;   break;
    default:
      TORCH_CHECK(false, "comfyui_gguf_xpu: unsupported qtype ", qtype);
  }
  TORCH_CHECK(blocks.size(1) == expectedTypeSize,
              "blocks.size(1) mismatch: got ", blocks.size(1),
              ", expected ", expectedTypeSize);

  const at::Tensor srcTensor = blocks.contiguous();
  const int64_t nBlocks = srcTensor.size(0);
  auto out = at::empty({nBlocks, blockSize}, blocks.options().dtype(outDtype));
  if (nBlocks == 0) return out;

  const uint8_t* src = srcTensor.data_ptr<uint8_t>();
  auto& q = c10::xpu::getCurrentXPUStream(blocks.device().index()).queue();

  if (outDtype == at::kBFloat16) {
    dispatch_qtype<bf16_t>(qtype, src, reinterpret_cast<bf16_t*>(out.data_ptr()), nBlocks, q);
  } else if (outDtype == at::kHalf) {
    dispatch_qtype<fp16_t>(qtype, src, reinterpret_cast<fp16_t*>(out.data_ptr()), nBlocks, q);
  } else if (outDtype == at::kFloat) {
    dispatch_qtype<float>(qtype, src, out.data_ptr<float>(), nBlocks, q);
  } else {
    TORCH_CHECK(false, "comfyui_gguf_xpu: unsupported output dtype ", outDtype);
  }
  return out;
}

}  // namespace
}  // namespace comfyui_gguf_xpu

TORCH_LIBRARY(comfyui_gguf_xpu, m) {
  m.def("dequantize(Tensor blocks, int qtype, ScalarType out_dtype) -> Tensor");
}

TORCH_LIBRARY_IMPL(comfyui_gguf_xpu, XPU, m) {
  m.impl("dequantize", &comfyui_gguf_xpu::dequantize_xpu);
}
