#include "kimi/safetensors.hpp"
#include <nlohmann/json.hpp>
#include <cstring>
#include <stdexcept>

namespace kimi {

std::unordered_map<std::string, SafeTensorEntry> parse_safetensors_header(
    const std::uint8_t* data, std::size_t size) {
    if (size < 8) {
        throw std::runtime_error("Safetensors: file too small");
    }
    
    // First 8 bytes = header length (little-endian)
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, data, 8);
    
    if (size < 8 + header_len) {
        throw std::runtime_error("Safetensors: header length exceeds file size");
    }
    
    // Parse JSON header
    std::string header_json(reinterpret_cast<const char*>(data + 8), header_len);
    nlohmann::json header = nlohmann::json::parse(header_len > 0 ? header_json : "{}");
    
    std::unordered_map<std::string, SafeTensorEntry> entries;
    
    if (header.contains("__metadata__")) {
        header.erase("__metadata__");
    }
    
    for (auto& [name, value] : header.items()) {
        SafeTensorEntry entry;
        entry.name = name;
        
        if (!value.is_object()) continue;
        
        if (value.contains("shape") && value["shape"].is_array()) {
            for (auto& dim : value["shape"]) {
                entry.shape.push_back(dim.get<std::size_t>());
            }
        }
        
        if (value.contains("data_offsets") && value["data_offsets"].is_array() && value["data_offsets"].size() >= 2) {
            entry.data_offsets[0] = value["data_offsets"][0].get<std::size_t>();
            entry.data_offsets[1] = value["data_offsets"][1].get<std::size_t>();
        }
        
        if (value.contains("dtype")) {
            entry.dtype = value["dtype"].get<std::string>();
        }
        
        entries[name] = entry;
    }
    
    return entries;
}

std::span<const std::uint8_t> extract_tensor_data(
    const std::uint8_t* mmap_ptr,
    std::size_t file_size,
    const SafeTensorEntry& entry) {
    
    std::size_t header_len = 0;
    std::memcpy(&header_len, mmap_ptr, 8);
    std::size_t data_start = 8 + header_len;
    
    std::size_t offset = data_start + entry.data_offsets[0];
    std::size_t length = entry.data_offsets[1] - entry.data_offsets[0];
    
    if (offset + length > file_size) {
        throw std::runtime_error("Safetensors: tensor data exceeds file size");
    }
    
    return std::span<const std::uint8_t>(mmap_ptr + offset, length);
}

}  // namespace kimi


