from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, CMake, cmake_layout, CMakeDeps
from conan.tools.files import copy
import os


class KimiCpuInferRecipe(ConanFile):
    name = "kimi-cpu-infer"
    version = "0.1.0"
    package_type = "application"
    settings = "os", "compiler", "build_type", "arch"
    
    # C++23 support
    compiler = "gcc"  # or "clang", "msvc"
    compiler.cppstd = "23"
    
    def requirements(self):
        # Tensor computation (similar to candle-core)
        self.requires("eigen/3.4.0")
        
        # Memory mapping
        self.requires("mmap/cci.20230113")
        
        # CLI parsing
        self.requires("cli11/2.4.2")
        
        # JSON parsing (for configs)
        self.requires("nlohmann_json/3.11.3")
        
        # Threading and parallel execution
        self.requires("tbb/2021.10.0")  # Intel TBB for parallel algorithms
        
        # Tokenizer (we'll use a C++ tokenizer library or implement basic one)
        # For now, we'll use a simple tokenizer or integrate with sentencepiece
        
        # Benchmarking
        self.requires("benchmark/1.8.3", visible=False)  # Google Benchmark
        
        # Memory safety: use smart pointers (std::shared_ptr, std::unique_ptr)
        # No additional deps needed - C++23 standard library
        
    def build_requirements(self):
        self.tool_requires("cmake/[>=3.25]")
        self.tool_requires("ninja/[>=1.11]")
        
    def layout(self):
        cmake_layout(self)
        
    def generate(self):
        deps = CMakeDeps(self)
        deps.generate()
        tc = CMakeToolchain(self)
        tc.generate()
        
    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        
    def package(self):
        cmake = CMake(self)
        cmake.install()

