#pragma once

#include <string>
#include <vector>

namespace kimi {

/// Simple tokenizer interface
class Tokenizer {
public:
    Tokenizer() = default;
    virtual ~Tokenizer() = default;
    
    /// Encode text to token IDs
    virtual std::vector<int> encode(const std::string& text) const;
    
    /// Decode token IDs to text
    virtual std::string decode(const std::vector<int>& token_ids) const;
    
    /// Get EOS token ID
    virtual int eos_id() const { return 2; }
};

}  // namespace kimi


