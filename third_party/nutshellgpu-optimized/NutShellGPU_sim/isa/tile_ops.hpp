#pragma once
#include <cstdint>
namespace ntisa {
enum class TileOp : uint8_t {
    Begin, Config, ReadGlobal, WriteGlobal, BiasRow, BiasColumn, Mma, Store, Max2Index, PackWindows, Gemm, QConvPool, QDense, PoolPack4, StridedDot, PoolPatch16, ReadPoolPatch, HostReadPoolPatch, ReadBinaryPoolLut, ReadDilatedPool, ReadQuantPool, HostQuantPool, ReadPackedPool, StreamPool8, StreamPool4, ReturnScores10, ProjectScores10, ReadPooledQuant4, ReadPooledCode4, ReadAvgCode4, TwoLayerScores10, QueuePool, QueuePoolRecord, ProjectPoolRecord, ServePoolBank, ProjectQueuedRanges, DrainPoolBanks
};
enum class TileConfig : uint8_t {
    DmaWords, DmaStride, Columns, ARowStride, BKStride, DstRowStride,
    ArgAddress, IndexBase, IndexStride, Groups, BGroupStride, GemmDepth, GemmBias, GemmDest, WindowSide, InputSide, OutputRow, Count
};
constexpr unsigned TileMaxWords = 32768;
constexpr unsigned TileMaxRows = 16;
constexpr unsigned TileMaxColumns = 32;
}
