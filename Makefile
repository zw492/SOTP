# Makefile SOTP2026 tokamak MHD solver
# Object-file mode: only recompiles changed translation units.

CXX      = g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wshadow

GS_SRCS  = gs_solver.cpp gs_solovev.cpp gs_init.cpp \
            gs_diagnostics.cpp gs_io.cpp gs_to_mhd.cpp gs_perturb.cpp
MHD_SRCS = mhd3d_physics.cpp mhd3d_solver.cpp mhd3d_hlld.cpp \
            mhd3d_init.cpp mhd3d_io.cpp
MAIN_SRC = tokamak_main.cpp

SRCS  = $(MAIN_SRC) $(GS_SRCS) $(MHD_SRCS)
OBJS  = $(SRCS:.cpp=.o)
TARGET = tokamak_main

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# Header dependencies (simplified; add more as needed)
tokamak_main.o:  tokamak_main.cpp mhd3d.hpp gs_to_mhd.hpp gs_perturb.hpp
gs_to_mhd.o:     gs_to_mhd.cpp   gs_to_mhd.hpp mhd3d.hpp
gs_perturb.o:    gs_perturb.cpp  gs_perturb.hpp mhd3d.hpp
mhd3d_solver.o:  mhd3d_solver.cpp mhd3d.hpp
mhd3d_io.o:      mhd3d_io.cpp     mhd3d.hpp
mhd3d_physics.o: mhd3d_physics.cpp mhd3d.hpp
mhd3d_hlld.o:    mhd3d_hlld.cpp   mhd3d.hpp
mhd3d_init.o:    mhd3d_init.cpp   mhd3d.hpp

clean:
	rm -f $(OBJS) $(TARGET)
