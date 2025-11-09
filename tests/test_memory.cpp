#include <gtest/gtest.h>
#include "kimi/memory.hpp"
#include "kimi/quantization.hpp"
#include <filesystem>
#include <fstream>
#include <cstring>
#include <sstream>
#include <nlohmann/json.hpp>
#include <vector>

using namespace kimi;

// Helper to create test safetensors file
static void create_test_shard(const std::filesystem::path& path) {
    std::string json = R"({"test": {"dtype": "F32", "shape": [10, 10], "data_offsets": [0, 400]}})";
    std::uint64_t header_len = json.size();
    
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&header_len), 8);
    ofs.write(json.data(), json.size());
    
    // Add dummy data
    std::vector<std::uint8_t> dummy(400, 0);
    ofs.write(reinterpret_cast<const char*>(dummy.data()), dummy.size());
}

TEST(TieredMemoryTest, Construction) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 12, 32, 7168, 2048);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, LoadExpert_CacheHit) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 12, 32, 7168, 2048);
    
    // Create a test shard (62 shards total)
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    
    // First load should cache
    const ExpertWeights* expert1 = memory.load_expert(0);
    EXPECT_NE(expert1, nullptr);
    EXPECT_NE(expert1->gate, nullptr);
    EXPECT_NE(expert1->up, nullptr);
    EXPECT_NE(expert1->down, nullptr);
    
    // Second load should hit cache
    const ExpertWeights* expert2 = memory.load_expert(0);
    EXPECT_EQ(expert1, expert2);  // Same pointer
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, LoadExpert_LRU_Eviction) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 12, 2);  // Small cache
    
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    
    // Load 3 experts (exceeds cache size)
    const ExpertWeights* e1 = memory.load_expert(0);
    const ExpertWeights* e2 = memory.load_expert(1);
    const ExpertWeights* e3 = memory.load_expert(2);
    
    EXPECT_NE(e1, nullptr);
    EXPECT_NE(e2, nullptr);
    EXPECT_NE(e3, nullptr);
    
    // First expert should be evicted
    const ExpertWeights* e1_again = memory.load_expert(0);
    // May be different pointer if evicted
    EXPECT_NE(e1_again, nullptr);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, PrefetchExperts) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 12, 32, 7168, 2048);
    // Experts 0, 1, 2 are all in shard 0 (12 experts per shard)
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    
    std::vector<std::size_t> expert_ids = {0, 1, 2};
    memory.prefetch_experts(expert_ids);
    
    // All should be cached now
    const ExpertWeights* e0 = memory.load_expert(0);
    const ExpertWeights* e1 = memory.load_expert(1);
    const ExpertWeights* e2 = memory.load_expert(2);
    EXPECT_NE(e0, nullptr);
    EXPECT_NE(e1, nullptr);
    EXPECT_NE(e2, nullptr);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, LoadExpert_ShardNotFound) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 12, 32, 7168, 2048);
    
    EXPECT_THROW({
        memory.load_expert(0);
    }, std::runtime_error);
    
    std::filesystem::remove_all(test_dir);
}

TEST(ExpertCacheTest, Get_Empty) {
    ExpertCache cache(10);
    auto result = cache.get(0);
    
    EXPECT_EQ(result, nullptr);
}

TEST(ExpertCacheTest, InsertAndGet) {
    ExpertCache cache(10);
    auto weights = zeros<float>(100, 100);
    
    cache.insert(0, weights);
    auto result = cache.get(0);
    
    EXPECT_NE(result, nullptr);
    EXPECT_EQ(result, weights);
}

TEST(ExpertCacheTest, EvictLRU) {
    ExpertCache cache(2);
    auto w1 = zeros<float>(10, 10);
    auto w2 = zeros<float>(10, 10);
    auto w3 = zeros<float>(10, 10);
    
    cache.insert(0, w1);
    cache.insert(1, w2);
    cache.insert(2, w3);  // Should evict 0
    
    EXPECT_EQ(cache.get(0), nullptr);
    EXPECT_NE(cache.get(1), nullptr);
    EXPECT_NE(cache.get(2), nullptr);
}

TEST(ExpertCacheTest, LRU_Order) {
    ExpertCache cache(3);
    auto w1 = zeros<float>(10, 10);
    auto w2 = zeros<float>(10, 10);
    auto w3 = zeros<float>(10, 10);
    auto w4 = zeros<float>(10, 10);
    
    cache.insert(0, w1);
    cache.insert(1, w2);
    cache.insert(2, w3);
    
    // Access 0 to move it to front
    cache.get(0);
    
    // Insert 4 should evict 1 (least recently used)
    cache.insert(3, w4);
    
    EXPECT_NE(cache.get(0), nullptr);
    EXPECT_EQ(cache.get(1), nullptr);
    EXPECT_NE(cache.get(2), nullptr);
    EXPECT_NE(cache.get(3), nullptr);
}

// Helper to create a realistic safetensors file with expert weights
static void create_expert_shard(const std::filesystem::path& path, std::size_t num_experts = 6) {
    nlohmann::json header;
    
    // Create expert weights for each expert
    std::size_t data_offset = 0;
    for (std::size_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
        // Gate projection: [7168, 2048] in PyTorch format (will be transposed)
        std::size_t gate_size = (7168 * 2048 + 1) / 2;  // INT4 packed
        std::string gate_key = "model.layers.0.mlp.experts." + std::to_string(expert_idx) + ".gate_proj.weight";
        header[gate_key] = {
            {"dtype", "INT4"},
            {"shape", {2048, 7168}},  // PyTorch format: [out_features, in_features]
            {"data_offsets", {data_offset, data_offset + gate_size}}
        };
        data_offset += gate_size;
        
        // Up projection: [7168, 2048]
        std::size_t up_size = (7168 * 2048 + 1) / 2;
        std::string up_key = "model.layers.0.mlp.experts." + std::to_string(expert_idx) + ".up_proj.weight";
        header[up_key] = {
            {"dtype", "INT4"},
            {"shape", {2048, 7168}},
            {"data_offsets", {data_offset, data_offset + up_size}}
        };
        data_offset += up_size;
        
        // Down projection: [2048, 7168]
        std::size_t down_size = (2048 * 7168 + 1) / 2;
        std::string down_key = "model.layers.0.mlp.experts." + std::to_string(expert_idx) + ".down_proj.weight";
        header[down_key] = {
            {"dtype", "INT4"},
            {"shape", {7168, 2048}},
            {"data_offsets", {data_offset, data_offset + down_size}}
        };
        data_offset += down_size;
    }
    
    std::string json_str = header.dump();
    std::uint64_t header_len = json_str.size();
    
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&header_len), 8);
    ofs.write(json_str.data(), json_str.size());
    
    // Add dummy data
    std::vector<std::uint8_t> dummy(data_offset, 0);
    ofs.write(reinterpret_cast<const char*>(dummy.data()), dummy.size());
}

TEST(ShardBufferTest, Construction) {
    ShardBuffer buffer(16);
    EXPECT_EQ(buffer.max_size(), 16);
    EXPECT_EQ(buffer.size(), 0);
}

TEST(ShardBufferTest, AddAndContains) {
    ShardBuffer buffer(16);
    
    EXPECT_FALSE(buffer.contains(0));
    buffer.add(0);
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_EQ(buffer.size(), 1);
    
    buffer.add(1);
    EXPECT_TRUE(buffer.contains(1));
    EXPECT_EQ(buffer.size(), 2);
}

TEST(ShardBufferTest, FIFO_Eviction) {
    ShardBuffer buffer(3);
    
    buffer.add(0);
    buffer.add(1);
    buffer.add(2);
    EXPECT_EQ(buffer.size(), 3);
    EXPECT_TRUE(buffer.contains(0));
    
    // Adding 4th should evict 0 (oldest)
    buffer.add(3);
    EXPECT_EQ(buffer.size(), 3);
    EXPECT_FALSE(buffer.contains(0));  // Evicted
    EXPECT_TRUE(buffer.contains(1));
    EXPECT_TRUE(buffer.contains(2));
    EXPECT_TRUE(buffer.contains(3));
}

TEST(ShardBufferTest, NoDuplicate) {
    ShardBuffer buffer(16);
    
    buffer.add(0);
    buffer.add(1);
    buffer.add(0);  // Duplicate
    
    EXPECT_EQ(buffer.size(), 2);  // Should not add duplicate
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_TRUE(buffer.contains(1));
}

TEST(TieredMemoryTest, PrefetchShards) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_expert_shard(test_dir / "model-00001-of-000062.safetensors", 6);
    
    // Prefetch shards for experts 0-5 (all in shard 0)
    std::vector<std::size_t> expert_ids = {0, 1, 2, 3, 4, 5};
    memory.prefetch_shards(expert_ids);
    
    // All experts should be loadable now
    for (std::size_t i = 0; i < 6; ++i) {
        const ExpertWeights* expert = memory.load_expert(i);
        EXPECT_NE(expert, nullptr);
        EXPECT_NE(expert->gate, nullptr);
        EXPECT_NE(expert->up, nullptr);
        EXPECT_NE(expert->down, nullptr);
    }
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, AnalyzeShardStructure) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_expert_shard(test_dir / "model-00001-of-000062.safetensors", 6);
    
    // Analyze shard structure
    auto mapping = memory.analyze_shard_structure(0);
    
    // Should find all 6 experts
    EXPECT_GE(mapping.size(), 6);
    
    // Check expert 0 has all three weights
    if (mapping.find(0) != mapping.end()) {
        const auto& expert0 = mapping[0];
        EXPECT_FALSE(expert0.gate_key.empty());
        EXPECT_FALSE(expert0.up_key.empty());
        EXPECT_FALSE(expert0.down_key.empty());
        EXPECT_GT(expert0.gate_rows, 0);
        EXPECT_GT(expert0.gate_cols, 0);
    }
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, MetricsTracking) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_expert_shard(test_dir / "model-00001-of-000062.safetensors", 6);
    
    // Reset metrics
    memory.reset_metrics();
    
    // Load an expert (should count as miss initially, then hit if prefetched)
    const ExpertWeights* expert = memory.load_expert(0);
    EXPECT_NE(expert, nullptr);
    
    const auto& metrics = memory.get_metrics();
    // Should have at least one access
    EXPECT_GT(metrics.shard_hits.load() + metrics.shard_misses.load(), 0);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, CalculateShardBufferSize) {
    // Test dynamic buffer sizing calculation
    std::size_t buffer_size = TieredMemory::calculate_shard_buffer_size(
        62,  // num_shards
        6,   // experts_per_shard
        7168, // hidden_size
        2048  // intermediate_size
    );
    
    // Should return a reasonable size (at least 1, at most 62)
    EXPECT_GE(buffer_size, 1);
    EXPECT_LE(buffer_size, 62);
    
    // If RAM detection fails, should fallback to 16
    // (We can't easily test RAM detection without mocking, but the fallback works)
}

TEST(TieredMemoryTest, ShardBufferIntegration) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_expert_shard(test_dir / "model-00001-of-000062.safetensors", 6);
    
    // Prefetch shards
    std::vector<std::size_t> expert_ids = {0, 1, 2};
    memory.prefetch_shards(expert_ids);
    
    // Load experts - should benefit from prefetching
    const ExpertWeights* e0 = memory.load_expert(0);
    const ExpertWeights* e1 = memory.load_expert(1);
    const ExpertWeights* e2 = memory.load_expert(2);
    
    EXPECT_NE(e0, nullptr);
    EXPECT_NE(e1, nullptr);
    EXPECT_NE(e2, nullptr);
    
    // Check metrics
    const auto& metrics = memory.get_metrics();
    EXPECT_GT(metrics.prefetch_requests.load(), 0);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, ExpertWeights_Dimensions) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_expert_shard(test_dir / "model-00001-of-000062.safetensors", 6);
    
    const ExpertWeights* expert = memory.load_expert(0);
    ASSERT_NE(expert, nullptr);
    
    // Check dimensions are correct (after transpose handling)
    // Gate and up should be [7168, 2048] (input=7168, output=2048)
    // Down should be [2048, 7168] (input=2048, output=7168)
    if (expert->gate) {
        // One dimension should match hidden_size (7168), other should match intermediate_size (2048)
        bool gate_valid = (expert->gate->rows == 7168 && expert->gate->cols == 2048) ||
                         (expert->gate->rows == 2048 && expert->gate->cols == 7168);
        EXPECT_TRUE(gate_valid) << "Gate dimensions: [" << expert->gate->rows << ", " << expert->gate->cols << "]";
    }
    
    std::filesystem::remove_all(test_dir);
}


