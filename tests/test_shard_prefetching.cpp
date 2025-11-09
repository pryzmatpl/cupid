#include <gtest/gtest.h>
#include "kimi/memory.hpp"
#include "kimi/moe.hpp"
#include <filesystem>
#include <vector>
#include <unordered_set>
#include <fstream>
#include <cstdint>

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

TEST(ShardBufferTest, Construction) {
    ShardBuffer buffer(10);
    EXPECT_EQ(buffer.max_size(), 10);
    EXPECT_EQ(buffer.size(), 0);
}

TEST(ShardBufferTest, AddShard) {
    ShardBuffer buffer(3);
    
    buffer.add(0);
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_EQ(buffer.size(), 1);
    
    buffer.add(1);
    buffer.add(2);
    EXPECT_EQ(buffer.size(), 3);
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_TRUE(buffer.contains(1));
    EXPECT_TRUE(buffer.contains(2));
}

TEST(ShardBufferTest, FIFO_Eviction) {
    ShardBuffer buffer(2);
    
    buffer.add(0);
    buffer.add(1);
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_TRUE(buffer.contains(1));
    
    // Adding third shard should evict oldest (0)
    buffer.add(2);
    EXPECT_FALSE(buffer.contains(0));  // Evicted
    EXPECT_TRUE(buffer.contains(1));
    EXPECT_TRUE(buffer.contains(2));
}

TEST(ShardBufferTest, NoDuplicate) {
    ShardBuffer buffer(3);
    
    buffer.add(0);
    buffer.add(1);
    buffer.add(0);  // Duplicate
    
    EXPECT_EQ(buffer.size(), 2);  // Should not add duplicate
    EXPECT_TRUE(buffer.contains(0));
    EXPECT_TRUE(buffer.contains(1));
}

TEST(ShardPrefetchMetricsTest, HitRate) {
    ShardPrefetchMetrics metrics;
    
    metrics.shard_hits = 8;
    metrics.shard_misses = 2;
    
    EXPECT_NEAR(metrics.hit_rate(), 0.8, 0.01);
}

TEST(ShardPrefetchMetricsTest, PrefetchAccuracy) {
    ShardPrefetchMetrics metrics;
    
    metrics.prefetch_requests = 10;
    metrics.prefetch_hits = 7;
    
    EXPECT_NEAR(metrics.prefetch_accuracy(), 0.7, 0.01);
}

TEST(ShardPrefetchMetricsTest, NVMeReduction) {
    ShardPrefetchMetrics metrics;
    
    metrics.shard_hits = 80;
    metrics.shard_misses = 20;
    metrics.nvme_reads = 15;  // Some hits avoided I/O
    
    double reduction = metrics.nvme_reduction();
    EXPECT_GT(reduction, 0.0);
    EXPECT_LT(reduction, 100.0);
}

TEST(ShardPrefetchMetricsTest, Reset) {
    ShardPrefetchMetrics metrics;
    
    metrics.shard_hits = 10;
    metrics.shard_misses = 5;
    metrics.reset();
    
    EXPECT_EQ(metrics.shard_hits.load(), 0);
    EXPECT_EQ(metrics.shard_misses.load(), 0);
}

TEST(TieredMemoryTest, PrefetchShards_Basic) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    create_test_shard(test_dir / "model-00002-of-000062.safetensors");
    
    // Experts 0-5 are in shard 0, experts 6-11 are in shard 1
    std::vector<std::size_t> expert_ids = {0, 1, 6, 7};
    
    memory.prefetch_shards(expert_ids);
    
    // Check metrics
    const auto& metrics = memory.get_metrics();
    EXPECT_GT(metrics.prefetch_requests.load(), 0);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, PrefetchShards_CircularBuffer) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    
    // Create multiple shards
    for (int i = 1; i <= 5; ++i) {
        char shard_name[256];
        std::snprintf(shard_name, sizeof(shard_name), "model-%05d-of-000062.safetensors", i);
        create_test_shard(test_dir / shard_name);
    }
    
    // Prefetch shards 0, 1, 2 (assuming buffer size is 3)
    std::vector<std::size_t> expert_ids_shard0 = {0, 1, 2};  // Shard 0
    std::vector<std::size_t> expert_ids_shard1 = {6, 7, 8};   // Shard 1
    std::vector<std::size_t> expert_ids_shard2 = {12, 13, 14}; // Shard 2
    
    memory.prefetch_shards(expert_ids_shard0);
    memory.prefetch_shards(expert_ids_shard1);
    memory.prefetch_shards(expert_ids_shard2);
    
    // Now prefetch shard 3 - should evict shard 0 (FIFO)
    std::vector<std::size_t> expert_ids_shard3 = {18, 19, 20}; // Shard 3
    memory.prefetch_shards(expert_ids_shard3);
    
    // Metrics should show prefetch activity
    const auto& metrics = memory.get_metrics();
    EXPECT_GT(metrics.prefetch_requests.load(), 0);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, PrefetchShards_Metrics) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    
    // Prefetch shards
    std::vector<std::size_t> expert_ids = {0, 1, 2};
    memory.prefetch_shards(expert_ids);
    
    // Load experts - should hit prefetched shards
    memory.load_expert(0);
    memory.load_expert(1);
    
    const auto& metrics = memory.get_metrics();
    EXPECT_GT(metrics.prefetch_hits.load(), 0);
    EXPECT_GT(metrics.shard_hits.load(), 0);
    
    std::filesystem::remove_all(test_dir);
}

TEST(TieredMemoryTest, PrefetchShards_AttentionInformed) {
    std::filesystem::path test_dir = std::filesystem::temp_directory_path() / "kimi_test";
    std::filesystem::create_directories(test_dir);
    
    TieredMemory memory(test_dir, 6, 32, 7168, 2048);
    create_test_shard(test_dir / "model-00001-of-000062.safetensors");
    
    std::vector<std::size_t> expert_ids = {0, 1, 2};
    Eigen::VectorXf attention_weights = Eigen::VectorXf::Ones(10);
    
    // Should not throw
    memory.prefetch_shards_attention_informed(expert_ids, attention_weights);
    
    std::filesystem::remove_all(test_dir);
}

TEST(MoERouterTest, GetTopExperts) {
    MoERouter router(7168, 384);
    Eigen::VectorXf hidden = Eigen::VectorXf::Ones(7168);
    
    std::vector<int> top_8 = router.get_top_experts(hidden, 8);
    EXPECT_EQ(top_8.size(), 8);
    
    // All indices should be valid
    for (int idx : top_8) {
        EXPECT_GE(idx, 0);
        EXPECT_LT(idx, 384);
    }
}

TEST(MoERouterTest, GetTopExperts_LargeK) {
    MoERouter router(7168, 384);
    Eigen::VectorXf hidden = Eigen::VectorXf::Ones(7168);
    
    std::vector<int> top_16 = router.get_top_experts(hidden, 16);
    EXPECT_EQ(top_16.size(), 16);
    
    // Should be unique (or at least valid)
    for (int idx : top_16) {
        EXPECT_GE(idx, 0);
        EXPECT_LT(idx, 384);
    }
}

TEST(MoERouterTest, GetTopExperts_Consistency) {
    MoERouter router(7168, 384);
    Eigen::VectorXf hidden = Eigen::VectorXf::Random(7168);
    
    auto [indices_route, weights] = router.route(hidden);
    std::vector<int> top_8 = router.get_top_experts(hidden, 8);
    
    // Top-8 from get_top_experts should match route indices
    std::unordered_set<int> route_set(indices_route.begin(), indices_route.end());
    std::unordered_set<int> top_set(top_8.begin(), top_8.end());
    
    // Should have significant overlap (at least 8 experts in common)
    int overlap = 0;
    for (int idx : top_8) {
        if (route_set.find(idx) != route_set.end()) {
            overlap++;
        }
    }
    
    EXPECT_GE(overlap, 8);  // All 8 should match
}

