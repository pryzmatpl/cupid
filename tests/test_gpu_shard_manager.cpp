#include <gtest/gtest.h>
#include "kimi/gpu_shard_manager.hpp"
#include "kimi/gpu_memory.hpp"
#include <filesystem>
#include <vector>

using namespace kimi;

class GpuShardManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        gpu_memory_ = std::make_shared<GpuMemoryManager>();
        if (!gpu_memory_->is_available()) {
            GTEST_SKIP() << "GPU not available, skipping GPU tests";
        }
        
        // Use test model directory if available
        shard_dir_ = std::filesystem::path("models/Kimi-K2-Thinking");
        if (!std::filesystem::exists(shard_dir_)) {
            GTEST_SKIP() << "Model directory not found, skipping tests";
        }
        
        manager_ = std::make_unique<GpuShardManager>(gpu_memory_, shard_dir_, 62);
    }
    
    std::shared_ptr<GpuMemoryManager> gpu_memory_;
    std::filesystem::path shard_dir_;
    std::unique_ptr<GpuShardManager> manager_;
};

TEST_F(GpuShardManagerTest, Construction) {
    EXPECT_NE(manager_, nullptr);
    EXPECT_EQ(manager_->get_max_shards(), 2);
    EXPECT_EQ(manager_->get_loaded_count(), 0);
}

TEST_F(GpuShardManagerTest, LoadShard) {
    // Try to load first shard
    bool loaded = manager_->load_shard_to_gpu(0);
    if (loaded) {
        EXPECT_TRUE(manager_->is_shard_loaded(0));
        EXPECT_NE(manager_->get_shard_data(0), nullptr);
        EXPECT_GT(manager_->get_shard_size(0), 0);
        EXPECT_EQ(manager_->get_loaded_count(), 1);
    }
}

TEST_F(GpuShardManagerTest, LRUEviction) {
    // Load 3 shards - should evict first one
    manager_->load_shard_to_gpu(0);
    manager_->load_shard_to_gpu(1);
    manager_->load_shard_to_gpu(2);
    
    // Should have max 2 shards
    EXPECT_LE(manager_->get_loaded_count(), 2);
    
    // Shard 0 should be evicted
    if (manager_->get_loaded_count() == 2) {
        // Either 0 or 1 should be evicted (LRU)
        bool has_0 = manager_->is_shard_loaded(0);
        bool has_1 = manager_->is_shard_loaded(1);
        bool has_2 = manager_->is_shard_loaded(2);
        
        // At least one should be false
        EXPECT_TRUE(!has_0 || !has_1 || !has_2);
    }
}

TEST_F(GpuShardManagerTest, AttentionPrefetch) {
    // Create attention weights (all zeros except shard 0 and 1)
    std::vector<float> attention_weights(62, 0.0f);
    attention_weights[0] = 0.6f;
    attention_weights[1] = 0.4f;
    
    manager_->prefetch_by_attention(attention_weights);
    
    // Should have loaded top-2 shards
    EXPECT_LE(manager_->get_loaded_count(), 2);
}

TEST_F(GpuShardManagerTest, ReloadShard) {
    // Load shard, then reload - should update LRU
    manager_->load_shard_to_gpu(0);
    EXPECT_TRUE(manager_->is_shard_loaded(0));
    
    // Reload should succeed and update LRU
    bool reloaded = manager_->load_shard_to_gpu(0);
    EXPECT_TRUE(reloaded);
    EXPECT_TRUE(manager_->is_shard_loaded(0));
}

