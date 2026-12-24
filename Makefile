# Builds and tests the command-line tool without Bazel.
#
#   make          Build ./main.
#   make test     Run the CommonMark spec tests.
#   make clean    Delete ./main.
#
# To use another compiler or other flags: make CXX=clang++ CXXFLAGS=-O2. Run
# "make clean" before, because Make does not notice that they changed.

SPEC = commonmark-spec/test

# CXXFLAGS come last, so that they win.
main: main.cc markus.h
	$(CXX) -std=c++20 -O3 $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) main.cc -o $@ $(LDLIBS)

test: main $(SPEC)/spec.txt
	python3 $(SPEC)/spec_tests.py --program ./main --spec $(SPEC)/spec.txt

# The tests come from the cmark repository, which is a submodule.
$(SPEC)/spec.txt:
	git submodule update --init commonmark-spec

clean:
	rm -f main

.PHONY: test clean
