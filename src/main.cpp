#include "kimi/model.hpp"
#include "kimi/config.hpp"
#include "kimi/memory.hpp"
#include "kimi/kv_cache.hpp"
#include <CLI/CLI.hpp>
#include <tbb/global_control.h>
#include <iostream>
#include <filesystem>
#include <memory>
#include <vector>
#include <string>
#include <sstream>

void print_help() {
    std::cout << "\nCommands:\n";
    std::cout << "  /help    - Show this help message\n";
    std::cout << "  /clear   - Clear conversation history\n";
    std::cout << "  /quit    - Exit the chat\n";
    std::cout << "  /exit    - Exit the chat\n";
    std::cout << "\n";
}

void run_chat_mode(kimi::KimiModel& model, int max_tokens) {
    std::cout << "\n=== Kimi Chat Interface ===" << std::endl;
    std::cout << "Type your message and press Enter. Use /help for commands.\n" << std::endl;
    
    // Initialize KV cache for conversation (with hidden_size from config)
    kimi::KVCache kv_cache(256 * 1024, 7168);  // 256K context, 7168 hidden size
    
    std::string line;
    bool first_message = true;
    
    while (true) {
        std::cout << "You: ";
        std::getline(std::cin, line);
        
        if (line.empty()) {
            continue;
        }
        
        // Handle commands
        if (line[0] == '/') {
            if (line == "/help" || line == "/h") {
                print_help();
                continue;
            } else if (line == "/clear" || line == "/c") {
                // Clear KV cache
                kv_cache.clear();
                std::cout << "Conversation history cleared.\n" << std::endl;
                first_message = true;
                continue;
            } else if (line == "/quit" || line == "/exit" || line == "/q") {
                std::cout << "Goodbye!\n" << std::endl;
                break;
            } else {
                std::cout << "Unknown command. Use /help for available commands.\n" << std::endl;
                continue;
            }
        }
        
        // Generate response
        try {
            std::cout << "Assistant: ";
            std::cout.flush();
            
            auto output = model.chat(line, kv_cache, max_tokens);
            
            std::cout << output.text << std::endl << std::endl;
            first_message = false;
        } catch (const std::exception& e) {
            std::cerr << "\nError: " << e.what() << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    CLI::App app{"Kimi-CPU-Infer – 1T MoE on Threadripper"};
    
    std::string model_dir = "models/Kimi-K2-Thinking";
    std::string prompt;
    int max_tokens = 512;
    int threads = 24;
    bool chat_mode = false;
    
    app.add_option("--model-dir", model_dir, "Path to safetensors shards directory")
        ->default_val("models/Kimi-K2-Thinking");
    app.add_option("--prompt,-p", prompt, "Input prompt (optional, enables chat mode if omitted)");
    app.add_option("--max-tokens", max_tokens, "Maximum tokens to generate")
        ->default_val(512);
    app.add_option("--num-threads", threads, "Number of threads")
        ->default_val(24);
    app.add_flag("--chat,-c", chat_mode, "Enable interactive chat mode");
    
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        return app.exit(e);
    }
    
    // Enable chat mode if no prompt provided or --chat flag is set
    if (prompt.empty() || chat_mode) {
        chat_mode = true;
    }
    
    try {
        // 1. Pin TBB to physical cores
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threads);
        
        // 2. Load model (cold-start <300 ms target)
        std::cout << "Loading model from " << model_dir << "..." << std::flush;
        kimi::KimiModel model;
        model.load(std::filesystem::path(model_dir));
        std::cout << " done!\n" << std::endl;
        
        if (chat_mode) {
            // 3. Run interactive chat
            run_chat_mode(model, max_tokens);
        } else {
            // 3. Generate single response
            auto out = model.generate(prompt, max_tokens, threads);
            std::cout << out.text << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
