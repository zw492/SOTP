/*mhd2d.hpp; Shared types and declarations for the 2-D ideal MHD solver
  Scheme: finite-volume MUSCL-Hancock / FORCE (SLIC) with Strang dimensional
  splitting and GLM (Dedner et al. 2002) divergence cleaning.
  State vector layout (same indices for both primitive W and conserved U):
    Primitive  W = { rho,  vx,     vy,     vz,     p,   Bx, By, Bz, psi }
    Conserved  U = { rho,  rho*vx, rho*vy, rho*vz, E,   Bx, By, Bz, psi }
  Energy:  E = p/(gamma-1) + 0.5*rho*v^2 + 0.5*B^2
  Units:   mu_0 = 1  =>  magnetic pressure = B^2/2   (same as 1D practical)
  psi:     GLM divergence cleaning scalar  (not part of E; same in W and U)
  Indexing convention:
    Grid[i][j] with ghost layers of width 2 on every side.
    Physical cells: i = 2..Nx+1, j = 2..Ny+1.
    Ghost cells:    i = 0,1  (left x)   i = Nx+2,Nx+3 (right x)
                    j = 0,1  (bottom y) j = Ny+2,Ny+3 (top y)
*/

#pragma once
#include <array>
#include <vector>
#include <string>
#include <cmath>

// Global physical parameters (defined in mhd2d_physics.cpp)
extern double GAMMA;    // adiabatic index, set in main()
extern double CH_GLM;   // GLM cleaning speed, updated every time step

// State vector
static const int NV2D = 9;

enum Var2D {
    iRHO = 0,   // density           (rho    in W,  rho      in U)
    iMX  = 1,   // x-component       (vx     in W,  rho*vx   in U)
    iMY  = 2,   // y-component       (vy     in W,  rho*vy   in U)
    iMZ  = 3,   // z-component       (vz     in W,  rho*vz   in U)
    iEN  = 4,   // energy/pressure   (p      in W,  E        in U)
    iBX  = 5,   // x-magnetic field  (Bx in both W and U)
    iBY  = 6,   // y-magnetic field  (By in both W and U)
    iBZ  = 7,   // z-magnetic field  (Bz in both W and U)
    iPSI = 8    // GLM scalar psi    (psi in both W and U)
};

using State = std::array<double, NV2D>;
using Grid  = std::vector<std::vector<State>>;   // Grid[i][j]

// mhd2d_physics.cpp
State  prim2cons  (const State& W);
State  cons2prim  (const State& U);
State  physFlux_x (const State& U);    // F(U) : flux in x-direction (with GLM)
State  physFlux_y (const State& U);    // G(U) : flux in y-direction (with GLM)
double maxSpeed_x (const State& U);    // |vx| + c_{f,x}
double maxSpeed_y (const State& U);    // |vy| + c_{f,y}

// mhd2d_solver.cpp
double minmod        (double a, double b);
State  forceFlux_x   (const State& UL, const State& UR, double dx, double dt);
State  forceFlux_y   (const State& UL, const State& UR, double dy, double dt);
void   sweep_x       (Grid& U, int Nx, int Ny, double dx, double dt);
void   sweep_y       (Grid& U, int Nx, int Ny, double dy, double dt);
void   apply_bc_periodic  (Grid& U, int Nx, int Ny);
void   apply_glm_damping  (Grid& U, int Nx, int Ny, double dt, double dx_min);
void   advance_strang     (Grid& U, int Nx, int Ny,
                           double dx, double dy, double dt, int step);

// mhd2d_init.cpp
void init_orszag_tang (Grid& U, int Nx, int Ny, double dx, double dy);
void init_mhd_rotor   (Grid& U, int Nx, int Ny, double dx, double dy);

// mhd2d_io.cpp
void write_output (const Grid& U, int Nx, int Ny,
                   double dx, double dy, double t,
                   const std::string& filename);
