# Contributing to Kimi-CPU-Infer

Thank you for your interest in contributing to Kimi-CPU-Infer! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Maintain high code quality standards

## Getting Started

### Prerequisites

- C++23 compatible compiler (GCC 13+, Clang 17+)
- CMake 3.20+
- Conan 2.x
- 64-bit Linux or Windows

### Building from Source

```bash
# Clone the repository
git clone <repository-url>
cd cupid

# Install dependencies
conan install . --build=missing

# Build
./build.sh

# Run tests
cd build && ./kimi-cpu-infer-test
```

## Development Workflow

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Changes

- Follow the existing code style
- Write clear, concise code
- Add unit tests for new functionality
- Update documentation as needed

### 3. Code Style Guidelines

- **Naming**: Use descriptive names, follow existing conventions
  - Classes: `PascalCase` (e.g., `TieredMemory`)
  - Functions: `snake_case` (e.g., `load_expert`)
  - Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_CACHE_SIZE`)

- **Formatting**:
  - Use 4 spaces for indentation
  - Maximum line length: 100 characters
  - Use `const` and `constexpr` where appropriate
  - Prefer `std::size_t` for sizes and indices

- **C++ Standards**:
  - Use C++23 features appropriately
  - Prefer standard library over custom implementations
  - Use smart pointers (`std::unique_ptr`, `std::shared_ptr`)
  - Avoid raw pointers for ownership

### 4. Testing

- **Unit Tests**: Add tests in `tests/` directory
  - Use Google Test framework
  - Test all code paths
  - Aim for high coverage

- **Running Tests**:
  ```bash
  cd build
  ./kimi-cpu-infer-test                    # Run all tests
  ./kimi-cpu-infer-test --gtest_filter=*   # Run specific tests
  ```

- **Test Requirements**:
  - All tests must pass before submitting
  - New features must include tests
  - Fix bugs with regression tests

### 5. Documentation

- **Code Comments**: Document complex algorithms and non-obvious logic
- **Header Files**: Include brief descriptions for public APIs
- **README**: Update if adding major features
- **Mathematical Documentation**: Update `docs/shard_prefetching_math.md` for algorithm changes

### 6. Commit Messages

Use clear, descriptive commit messages:

```
feat: Add shard prefetching with circular buffer

- Implement ShardBuffer class with FIFO eviction
- Add router-based prefetching in DecoderLayer
- Track metrics for prefetch accuracy
- Add comprehensive unit tests

Fixes #123
```

**Commit Types**:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions/changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `build`: Build system changes

### 7. Submit a Pull Request

1. **Before Submitting**:
   - Ensure all tests pass
   - Run `./build.sh` successfully
   - Check for linter warnings
   - Update documentation

2. **PR Description**:
   - Describe what changes were made
   - Explain why (problem solved)
   - Reference related issues
   - Include performance impact if applicable

3. **PR Checklist**:
   - [ ] Code follows style guidelines
   - [ ] Tests added/updated
   - [ ] Documentation updated
   - [ ] All tests pass
   - [ ] Build succeeds
   - [ ] No linter errors

## Areas for Contribution

### High Priority

- **Performance Optimization**:
  - SIMD optimizations for matrix operations
  - Better memory alignment
  - Cache-friendly data structures

- **Model Loading**:
  - Complete safetensors parsing
  - Weight quantization/dequantization
  - Embedding and LM head loading

- **Tokenizer**:
  - SentencePiece integration
  - BPE tokenizer support
  - Chat template support

### Medium Priority

- **Attention Mechanisms**:
  - Attention-informed prefetching
  - KV cache optimization
  - Sparse attention support

- **Memory Management**:
  - Dynamic buffer sizing
  - LRU eviction option
  - Memory usage profiling

- **Testing**:
  - Integration tests
  - Performance benchmarks
  - Fuzzing for robustness

### Documentation

- API documentation
- Architecture diagrams
- Performance tuning guide
- Deployment guide

## Reporting Issues

### Bug Reports

Include:
- Description of the bug
- Steps to reproduce
- Expected behavior
- Actual behavior
- Environment (OS, compiler, versions)
- Relevant logs/error messages

### Feature Requests

Include:
- Use case description
- Proposed solution (if any)
- Alternatives considered
- Impact assessment

## Code Review Process

1. **Automated Checks**: CI runs tests and linting
2. **Review**: At least one maintainer reviews
3. **Feedback**: Address review comments
4. **Merge**: After approval, PR is merged

## Questions?

- Open an issue for questions
- Check existing issues/PRs first
- Be patient and respectful

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

Thank you for contributing to Kimi-CPU-Infer! 🚀





