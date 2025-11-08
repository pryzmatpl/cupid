#include "kimi/model.hpp"
#include "kimi/config.hpp"
#include "kimi/memory.hpp"
#include <CLI/CLI.hpp>
#include <tbb/global_control.h>
#include <iostream>
#include <filesystem>
#include <memory>
#include <vector>

int main(int argc, char** argv) {
    CLI::App app{"Kimi-CPU-Infer – 1T MoE on Threadripper"};
    
    std::string model_dir = "models/Kimi-K2-Thinking";
    std::string prompt;
    int max_tokens = 512;
    int threads = 24;
    
    app.add_option("--model-dir", model_dir, "Path to safetensors shards directory")
        ->default_val("models/Kimi-K2-Thinking");
    app.add_option("--prompt", prompt, "Input prompt")
        ->required();
    app.add_option("--max-tokens", max_tokens, "Maximum tokens to generate")
        ->default_val(512);
    app.add_option("--num-threads", threads, "Number of threads")
        ->default_val(24);
    
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        return app.exit(e);
    }
    
    try {
        // 1. Pin TBB to physical cores
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threads);
        
        // 2. Load model (cold-start <300 ms target)
        kimi::KimiModel model;
        model.load(std::filesystem::path(model_dir));
        
        // 3. Generate
        auto out = model.generate(prompt, max_tokens, threads);
        
        std::cout << out.text << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
