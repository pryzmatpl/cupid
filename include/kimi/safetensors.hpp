#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>
#include <span>

namespace kimi {

/// Safetensors header entry
struct SafeTensorEntry {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t data_offsets[2];  // [start, end]
    std::string dtype;
};

/// Parse safetensors header (first 8 bytes = header length, then JSON)
std::unordered_map<std::string, SafeTensorEntry> parse_safetensors_header(const std::uint8_t* data, std::size_t size);

/// Extract tensor data from safetensors file
std::span<const std::uint8_t> extract_tensor_data(
    const std::uint8_t* mmap_ptr,
    std::size_t file_size,
    const SafeTensorEntry& entry
);

}  // namespace kimi


