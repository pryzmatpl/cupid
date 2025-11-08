#include "kimi/tokenizer.hpp"
#include <algorithm>

namespace kimi {

std::vector<int> Tokenizer::encode(const std::string& text) const {
    // Simple character-based encoding (replace with sentencepiece in production)
    std::vector<int> tokens;
    tokens.reserve(text.size());
    for (char c : text) {
        tokens.push_back(static_cast<int>(static_cast<unsigned char>(c)) % 160000);
    }
    if (tokens.empty()) {
        tokens.push_back(1);  // Default token
    }
    return tokens;
}

std::string Tokenizer::decode(const std::vector<int>& token_ids) const {
    // Simple character-based decoding
    std::string text;
    text.reserve(token_ids.size());
    for (int id : token_ids) {
        if (id > 0 && id < 128) {
            text += static_cast<char>(id);
        }
    }
    return text;
}

}  // namespace kimi


