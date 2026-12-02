CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -march=native -pthread -Wall -Wextra

all: tcount_search_v3

tcount_search_v3: src/tcount_search_v3.cpp
	$(CXX) $(CXXFLAGS) src/tcount_search_v3.cpp -o tcount_search_v3

clean:
	rm -f tcount_search_v3
