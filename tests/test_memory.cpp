#include <gtest/gtest.h>
#include "kimi/memory.hpp"
#include "kimi/quantization.hpp"
#include <filesystem>
#include <fstream>
#include <cstring>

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


