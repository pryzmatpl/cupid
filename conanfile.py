from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, CMake, cmake_layout, CMakeDeps
from conan.tools.files import copy
import os


class KimiCpuInferRecipe(ConanFile):
    name = "kimi-cpu-infer"
    version = "0.1.0"
    package_type = "application"
    settings = "os", "compiler", "build_type", "arch"
    
    def configure(self):
        # Require C++23 support (warn but don't fail for compatibility)
        compiler_name = str(self.settings.compiler)
        compiler_version = str(self.settings.compiler.version)
        
        try:
            if compiler_name == "gcc":
                version_num = int(compiler_version.split('.')[0])
                if version_num < 13:
                    self.output.warn(f"GCC 13+ recommended for C++23, found {compiler_version}")
            elif compiler_name == "clang":
                version_num = int(compiler_version.split('.')[0])
                if version_num < 17:
                    self.output.warn(f"Clang 17+ recommended for C++23, found {compiler_version}")
            elif compiler_name == "msvc":
                version_num = int(compiler_version)
                if version_num < 193:
                    self.output.warn(f"MSVC 19.30+ recommended for C++23, found {compiler_version}")
        except (ValueError, AttributeError):
            # If we can't parse version, just continue
            pass
    
    def requirements(self):
        # Tensor computation (similar to candle-core)
        self.requires("eigen/3.4.0")
        
        # CLI parsing
        self.requires("cli11/2.4.2")
        
        # JSON parsing (for configs)
        self.requires("nlohmann_json/3.11.3")
        
        # Threading and parallel execution
        self.requires("onetbb/2021.12.0")  # Intel TBB for parallel algorithms (newer package name)
        
        # Testing framework (optional)
        # Note: test_requires only works in test() method, so we add conditionally
        if self._should_build_tests():
            self.requires("gtest/1.14.0", visible=False)
        
        # Benchmarking (optional, for dev)
        # Only include benchmark in dev dependencies, not required for build
        # Users can add it manually if needed: conan install benchmark/1.8.3@
        
        # Memory mapping: Use std::filesystem and platform-specific APIs
        # No external dependency needed - C++23 standard library + platform APIs
    
    def _should_build_tests(self):
        # Check if tests should be built (default: yes)
        return True
        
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

