// [9216,2048] BF16-store projection (qsa.qkv); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
namespace {
using G = Fp8Geometry<9216, 2048>;
constexpr auto kKind = k2048_store::kKind;
} // namespace
const Fp8ShapeEntry kFp8N9216K2048{9216, 2048, k2048_store::kKind, k2048_store::launch_a16<9216>,
                                   k2048_store::launch_a8<9216, 32>, 256, k2048_store::launch_a16<9216, false, true>, k2048_store::launch_a8<9216, 32, Fp8MmaMode::Int8Block64>, 256, k2048_store::launch_a16_int8_h64<9216>, k2048_store::launch_a8<9216, 32, Fp8MmaMode::Int8Token>,
                                   // Batched steps (PDL GEMMs): 9..16 rows 32 x 16 tiles, 17..64 rows
                                   // 64 x 32 tiles with a 128-wide K step (in a verify graph at 32 rows
                                   // 24.8 us vs 27.4 us for 32 x 32).
                                   launch_fp8_a16_batched<k2048_store::launch_a16<9216>,
                                                          launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile32x16K128>,
                                                          launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32K128>,
                                                          launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32K128>,
                                                          launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32K128>>};
} // namespace qwengine::kernels::detail
