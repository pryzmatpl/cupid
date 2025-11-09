// Memory diagnostic tool - compile separately to diagnose memory issues
#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>

void print_memory_status() {
    std::ifstream status("/proc/self/status");
    std::string line;
    std::cout << "=== Memory Status ===" << std::endl;
    while (std::getline(status, line)) {
        if (line.find("Vm") == 0 || line.find("RssAnon") == 0) {
            std::cout << line << std::endl;
        }
    }
    std::cout << std::endl;
}

int main() {
    print_memory_status();
    return 0;
}

