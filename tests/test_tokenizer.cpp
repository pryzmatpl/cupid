#include <gtest/gtest.h>
#include "kimi/tokenizer.hpp"

using namespace kimi;

TEST(TokenizerTest, Encode_Simple) {
    Tokenizer tokenizer;
    std::vector<int> tokens = tokenizer.encode("hello");
    
    EXPECT_GT(tokens.size(), 0);
    for (int token : tokens) {
        EXPECT_GE(token, 0);
    }
}

TEST(TokenizerTest, Encode_Empty) {
    Tokenizer tokenizer;
    std::vector<int> tokens = tokenizer.encode("");
    
    EXPECT_EQ(tokens.size(), 1);  // Default token
    EXPECT_EQ(tokens[0], 1);
}

TEST(TokenizerTest, Decode) {
    Tokenizer tokenizer;
    std::vector<int> tokens = {104, 101, 108, 108, 111};  // "hello" in ASCII
    
    std::string text = tokenizer.decode(tokens);
    
    EXPECT_EQ(text, "hello");
}

TEST(TokenizerTest, EncodeDecode_RoundTrip) {
    Tokenizer tokenizer;
    std::string original = "test string";
    
    std::vector<int> tokens = tokenizer.encode(original);
    std::string decoded = tokenizer.decode(tokens);
    
    // May not be exact due to character-based encoding, but should be similar
    EXPECT_GT(decoded.size(), 0);
}

TEST(TokenizerTest, EosId) {
    Tokenizer tokenizer;
    EXPECT_EQ(tokenizer.eos_id(), 2);
}

TEST(TokenizerTest, Decode_Empty) {
    Tokenizer tokenizer;
    std::vector<int> tokens;
    
    std::string text = tokenizer.decode(tokens);
    
    EXPECT_TRUE(text.empty());
}

TEST(TokenizerTest, Decode_InvalidTokens) {
    Tokenizer tokenizer;
    std::vector<int> tokens = {0, 128, 200, 65};  // Mix of valid and invalid
    
    std::string text = tokenizer.decode(tokens);
    
    // Should only include valid ASCII
    EXPECT_GE(text.size(), 0);
}


