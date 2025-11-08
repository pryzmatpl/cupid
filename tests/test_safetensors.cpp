#include <gtest/gtest.h>
#include "kimi/safetensors.hpp"
#include <cstring>
#include <vector>

using namespace kimi;

// Helper to create minimal safetensors header
std::vector<std::uint8_t> create_test_safetensors(const std::string& json_data) {
    std::vector<std::uint8_t> result;
    std::uint64_t header_len = json_data.size();
    
    // Write header length (8 bytes, little-endian)
    result.resize(8);
    std::memcpy(result.data(), &header_len, 8);
    
    // Append JSON
    result.insert(result.end(), json_data.begin(), json_data.end());
    
    return result;
}

TEST(SafetensorsTest, ParseHeader_Empty) {
    auto data = create_test_safetensors("{}");
    auto entries = parse_safetensors_header(data.data(), data.size());
    
    EXPECT_EQ(entries.size(), 0);
}

TEST(SafetensorsTest, ParseHeader_SingleTensor) {
    std::string json = R"({"tensor1": {"dtype": "F32", "shape": [10, 20], "data_offsets": [0, 800]}})";
    auto data = create_test_safetensors(json);
    auto entries = parse_safetensors_header(data.data(), data.size());
    
    EXPECT_EQ(entries.size(), 1);
    EXPECT_NE(entries.find("tensor1"), entries.end());
    
    auto& entry = entries["tensor1"];
    EXPECT_EQ(entry.shape.size(), 2);
    EXPECT_EQ(entry.shape[0], 10);
    EXPECT_EQ(entry.shape[1], 20);
    EXPECT_EQ(entry.dtype, "F32");
    EXPECT_EQ(entry.data_offsets[0], 0);
    EXPECT_EQ(entry.data_offsets[1], 800);
}

TEST(SafetensorsTest, ParseHeader_MultipleTensors) {
    std::string json = R"({
        "tensor1": {"dtype": "F32", "shape": [10, 20], "data_offsets": [0, 800]},
        "tensor2": {"dtype": "F16", "shape": [5, 5], "data_offsets": [800, 850]}
    })";
    auto data = create_test_safetensors(json);
    auto entries = parse_safetensors_header(data.data(), data.size());
    
    EXPECT_EQ(entries.size(), 2);
    EXPECT_NE(entries.find("tensor1"), entries.end());
    EXPECT_NE(entries.find("tensor2"), entries.end());
}

TEST(SafetensorsTest, ParseHeader_WithMetadata) {
    std::string json = R"({
        "__metadata__": {"key": "value"},
        "tensor1": {"dtype": "F32", "shape": [10, 20], "data_offsets": [0, 800]}
    })";
    auto data = create_test_safetensors(json);
    auto entries = parse_safetensors_header(data.data(), data.size());
    
    // Metadata should be filtered out
    EXPECT_EQ(entries.size(), 1);
    EXPECT_NE(entries.find("tensor1"), entries.end());
}

TEST(SafetensorsTest, ExtractTensorData) {
    std::string json = R"({"tensor1": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}})";
    auto data = create_test_safetensors(json);
    
    // Add some dummy data after header
    std::vector<std::uint8_t> full_data = data;
    full_data.resize(full_data.size() + 100);
    for (std::size_t i = data.size(); i < full_data.size(); ++i) {
        full_data[i] = static_cast<std::uint8_t>(i % 256);
    }
    
    auto entries = parse_safetensors_header(full_data.data(), full_data.size());
    auto& entry = entries["tensor1"];
    
    auto tensor_data = extract_tensor_data(full_data.data(), full_data.size(), entry);
    
    EXPECT_EQ(tensor_data.size(), 16);
}

TEST(SafetensorsTest, ExtractTensorData_OutOfBounds) {
    std::string json = R"({"tensor1": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 1000]}})";
    auto data = create_test_safetensors(json);
    data.resize(100);  // Smaller than required
    
    auto entries = parse_safetensors_header(data.data(), data.size());
    auto& entry = entries["tensor1"];
    
    EXPECT_THROW(extract_tensor_data(data.data(), data.size(), entry), std::runtime_error);
}

TEST(SafetensorsTest, ParseHeader_TooSmall) {
    std::vector<std::uint8_t> data(4);  // Too small
    EXPECT_THROW(parse_safetensors_header(data.data(), data.size()), std::runtime_error);
}


