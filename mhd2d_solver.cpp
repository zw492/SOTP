/*mhd2d_solver.cpp
  MUSCL-Hancock / FORCE scheme (SLIC) extended to 2-D via Strang splitting.
  The structure of each 1-D sweep is identical to mhd_practical5_ex4.cpp: (from Michaelmas term)
    1. Piecewise-linear reconstruction in primitive variables (minmod limiter).
    2. Half-step predictor: evolve each cell's left/right states by dt/2
       using the divergence of the physical flux (Hancock step).
    3. FORCE numerical flux at every cell interface.
    4. Conservative update.
  The only differences from the 1D code are:
     The state vector has 9 components (adds Bx in x-sweep, adds GLM psi).
     The x-sweep uses physFlux_x; the y-sweep uses physFlux_y.
     Two ghost layers are needed in BOTH directions.
     Strang splitting alternates the sweep order each full time step.
     GLM psi damping is applied after every sub-sweep.
  Strang splitting (second order in the splitting error):
    even steps:  X(dt/2) -> Y(dt)   -> X(dt/2)
    odd  steps:  Y(dt/2) -> X(dt)   -> Y(dt/2)
  References:
    Toro (2009) "Riemann Solvers and Numerical Methods" (SLIC/FORCE)
    Dedner et al. (2002) J. Comput. Phys. 175, 645 (GLM cleaning)
    Strang (1968) SIAM J. Numer. Anal. 5, 506 (dimensional splitting)
*/

#include "mhd2d.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

// Minmod slope limiter
double minmod(double a, double b)
{
    if (a * b <= 0.0) return 0.0;
    return (std::fabs(a) < std::fabs(b)) ? a : b;
}

// FORCE flux in x-direction
//  FORCE = 0.5 * (F_LF + F_Richtmyer)
//  F_LF[k]        = 0.5*(FL[k]+FR[k]) - 0.5*(dx/dt)*(UR[k]-UL[k])
//  U_RI[k]        = 0.5*(UL[k]+UR[k]) - 0.5*(dt/dx)*(FR[k]-FL[k])
//  F_Richtmyer[k] = physFlux_x(U_RI)[k]
State forceFlux_x(const State& UL, const State& UR, double dx, double dt)
{
    const State FL = physFlux_x(UL);
    const State FR = physFlux_x(UR);

    State F_LF;
    for (int k = 0; k < NV2D; ++k)
        F_LF[k] = 0.5*(FL[k] + FR[k]) - 0.5*(dx/dt)*(UR[k] - UL[k]);

    State U_RI;
    for (int k = 0; k < NV2D; ++k)
        U_RI[k] = 0.5*(UL[k] + UR[k]) - 0.5*(dt/dx)*(FR[k] - FL[k]);
    const State F_RI = physFlux_x(U_RI);

    State F_FORCE;
    for (int k = 0; k < NV2D; ++k)
        F_FORCE[k] = 0.5*(F_LF[k] + F_RI[k]);
    return F_FORCE;
}

// FORCE flux in y-direction
State forceFlux_y(const State& UL, const State& UR, double dy, double dt)
{
    const State GL = physFlux_y(UL);
    const State GR = physFlux_y(UR);

    State G_LF;
    for (int k = 0; k < NV2D; ++k)
        G_LF[k] = 0.5*(GL[k] + GR[k]) - 0.5*(dy/dt)*(UR[k] - UL[k]);

    State U_RI;
    for (int k = 0; k < NV2D; ++k)
        U_RI[k] = 0.5*(UL[k] + UR[k]) - 0.5*(dt/dy)*(GR[k] - GL[k]);
    const State G_RI = physFlux_y(U_RI);

    State G_FORCE;
    for (int k = 0; k < NV2D; ++k)
        G_FORCE[k] = 0.5*(G_LF[k] + G_RI[k]);
    return G_FORCE;
}

// 1D MUSCL-Hancock sweep in x
// Loops over every physical row j = 2..Ny+1 and applies the 1D SLIC update along the x-direction using physFlux_x.
// Ghost cells in x (i=0,1 and i=Nx+2,Nx+3) must already contain valid data (set by apply_bc_periodic before calling this function).
void sweep_x(Grid& U, int Nx, int Ny, double dx, double dt)
{
    for (int j = 2; j <= Ny+1; ++j) {

        // Step 1: primitive variables for the full row (including ghosts)
        std::vector<State> W(Nx+4);
        for (int i = 0; i < Nx+4; ++i)
            W[i] = cons2prim(U[i][j]);

        // Step 2: minmod slopes (cells i=1..Nx+2 needed for reconstruction)
        std::vector<State> slope(Nx+4);
        slope[0].fill(0.0);
        slope[Nx+3].fill(0.0);
        for (int i = 1; i <= Nx+2; ++i)
            for (int k = 0; k < NV2D; ++k)
                slope[i][k] = minmod(W[i][k] - W[i-1][k],
                                     W[i+1][k] - W[i][k]);

        // Step 3: Hancock half-step predictor
        // For each cell i, the left (L) and right (R) interface states are first reconstructed from the limited slopes,
        // then evolved by dt/2 using the physical flux divergence within the cell.
        std::vector<State> UL_face(Nx+4), UR_face(Nx+4);
        for (int i = 1; i <= Nx+2; ++i) {
            State W_L, W_R;
            for (int k = 0; k < NV2D; ++k) {
                W_L[k] = W[i][k] - 0.5 * slope[i][k];
                W_R[k] = W[i][k] + 0.5 * slope[i][k];
            }
            const State UL_ = prim2cons(W_L);
            const State UR_ = prim2cons(W_R);
            const State FL_ = physFlux_x(UL_);
            const State FR_ = physFlux_x(UR_);
            for (int k = 0; k < NV2D; ++k) {
                UL_face[i][k] = UL_[k] - 0.5*(dt/dx)*(FR_[k] - FL_[k]);
                UR_face[i][k] = UR_[k] - 0.5*(dt/dx)*(FR_[k] - FL_[k]);
            }
        }

        // Step 4: FORCE fluxes at interfaces i+1/2 for i = 1..Nx+1 
        // The flux at interface i+1/2 uses UR_face[i] (right state of cell i) and UL_face[i+1] (left state of cell i+1).
        std::vector<State> Fface(Nx+3);   // valid indices 1..Nx+1
        for (int i = 1; i <= Nx+1; ++i)
            Fface[i] = forceFlux_x(UR_face[i], UL_face[i+1], dx, dt);

        // Step 5: conservative update for physical cells i = 2..Nx+1
        for (int i = 2; i <= Nx+1; ++i)
            for (int k = 0; k < NV2D; ++k)
                U[i][j][k] -= (dt/dx) * (Fface[i][k] - Fface[i-1][k]);
    }
}

// 1D MUSCL-Hancock sweep in y
// Loops over every physical column i = 2..Nx+1 and applies the 1-D SLIC update along the y-direction using physFlux_y.
// Note: physFlux_y has G[By]=psi and G[psi]=ch^2*By, while the transverse induction terms (Bx, Bz) are treated identically to By and Bz in sweep_x.
void sweep_y(Grid& U, int Nx, int Ny, double dy, double dt)
{
    for (int i = 2; i <= Nx+1; ++i) {

        // Step 1: primitive variables for the full column (including ghosts)
        std::vector<State> W(Ny+4);
        for (int j = 0; j < Ny+4; ++j)
            W[j] = cons2prim(U[i][j]);

        // Step 2: minmod slopes
        std::vector<State> slope(Ny+4);
        slope[0].fill(0.0);
        slope[Ny+3].fill(0.0);
        for (int j = 1; j <= Ny+2; ++j)
            for (int k = 0; k < NV2D; ++k)
                slope[j][k] = minmod(W[j][k] - W[j-1][k],
                                     W[j+1][k] - W[j][k]);

        // Step 3: Hancock half-step predictor
        std::vector<State> UL_face(Ny+4), UR_face(Ny+4);
        for (int j = 1; j <= Ny+2; ++j) {
            State W_L, W_R;
            for (int k = 0; k < NV2D; ++k) {
                W_L[k] = W[j][k] - 0.5 * slope[j][k];
                W_R[k] = W[j][k] + 0.5 * slope[j][k];
            }
            const State UL_ = prim2cons(W_L);
            const State UR_ = prim2cons(W_R);
            const State GL_ = physFlux_y(UL_);   
            const State GR_ = physFlux_y(UR_);
            for (int k = 0; k < NV2D; ++k) {
                UL_face[j][k] = UL_[k] - 0.5*(dt/dy)*(GR_[k] - GL_[k]);
                UR_face[j][k] = UR_[k] - 0.5*(dt/dy)*(GR_[k] - GL_[k]);
            }
        }

        // Step 4: FORCE fluxes at interfaces j+1/2 for j = 1..Ny+1
        std::vector<State> Gface(Ny+3);   // valid indices 1..Ny+1
        for (int j = 1; j <= Ny+1; ++j)
            Gface[j] = forceFlux_y(UR_face[j], UL_face[j+1], dy, dt);

        // Step 5: conservative update for physical cells j = 2..Ny+1
        for (int j = 2; j <= Ny+1; ++j)
            for (int k = 0; k < NV2D; ++k)
                U[i][j][k] -= (dt/dy) * (Gface[j][k] - Gface[j-1][k]);
    }
}

// Periodic BCs
// Fills the two ghost layers on every side of the domain.
// Left ghosts  (i=0,1)       copies of rightmost physical cells (i=Nx,Nx+1)
// Right ghosts (i=Nx+2,3)    copies of leftmost physical cells (i=2,3)
// Bottom ghosts (j=0,1)      copies of topmost physical cells (j=Ny,Ny+1)
// Top ghosts   (j=Ny+2,3)    copies of bottommost physical cells (j=2,3)
void apply_bc_periodic(Grid& U, int Nx, int Ny)
{
    // x-dir ghosts
    for (int j = 0; j < Ny+4; ++j) {
        U[0   ][j] = U[Nx  ][j];
        U[1   ][j] = U[Nx+1][j];
        U[Nx+2][j] = U[2   ][j];
        U[Nx+3][j] = U[3   ][j];
    }
    // y-dir ghosts
    for (int i = 0; i < Nx+4; ++i) {
        U[i][0   ] = U[i][Ny  ];
        U[i][1   ] = U[i][Ny+1];
        U[i][Ny+2] = U[i][2   ];
        U[i][Ny+3] = U[i][3   ];
    }
}

// GLM divergence-cleaning damping
// After every sub-sweep, damp the GLM scalar psi exponentially:
//   psi(t+dt_sub) = psi(t) * exp( -c_r * CH_GLM * dt_sub / dx_min )
// This implements the parabolic damping term in the Dedner et al. (2002) mixed hyperbolic-parabolic system.  
// The coefficient c_r ~ 0.18 is the dimensionless optimal value identified in Table 1 of that paper.
// Physical meaning: divergence errors are advected out of the domain at speed CH_GLM and simultaneously decayed on a timescale dx_min/(c_r*CH_GLM).
void apply_glm_damping(Grid& U, int Nx, int Ny, double dt_sub, double dx_min)
{
    static const double c_r = 0.18;
    const double factor = std::exp(-c_r * CH_GLM * dt_sub / dx_min);
    for (int i = 2; i <= Nx+1; ++i)
        for (int j = 2; j <= Ny+1; ++j)
            U[i][j][iPSI] *= factor;
}

// Full time step via Strang dimensional splitting
// The alternating Strang pattern achieves second order accuracy in the
// splitting error by symmetrising the operator ordering each step:
//   even step n:   L_x(dt/2) -> L_y(dt) -> L_x(dt/2)
//   odd  step n+1: L_y(dt/2) -> L_x(dt) -> L_y(dt/2)
// BCs are refreshed before every sub-sweep.
// GLM damping is applied immediately after every sub-sweep.
void advance_strang(Grid& U, int Nx, int Ny,
                    double dx, double dy, double dt, int step)
{
    const double dx_min = std::min(dx, dy);

    if (step % 2 == 0) {
        // X(dt/2)
        apply_bc_periodic(U, Nx, Ny);
        sweep_x(U, Nx, Ny, dx, 0.5*dt);
        apply_glm_damping(U, Nx, Ny, 0.5*dt, dx_min);

        // Y(dt)
        apply_bc_periodic(U, Nx, Ny);
        sweep_y(U, Nx, Ny, dy, dt);
        apply_glm_damping(U, Nx, Ny, dt, dx_min);

        // X(dt/2)
        apply_bc_periodic(U, Nx, Ny);
        sweep_x(U, Nx, Ny, dx, 0.5*dt);
        apply_glm_damping(U, Nx, Ny, 0.5*dt, dx_min);

    } else {
        // Y(dt/2)
        apply_bc_periodic(U, Nx, Ny);
        sweep_y(U, Nx, Ny, dy, 0.5*dt);
        apply_glm_damping(U, Nx, Ny, 0.5*dt, dx_min);

        // X(dt)
        apply_bc_periodic(U, Nx, Ny);
        sweep_x(U, Nx, Ny, dx, dt);
        apply_glm_damping(U, Nx, Ny, dt, dx_min);

        // Y(dt/2)
        apply_bc_periodic(U, Nx, Ny);
        sweep_y(U, Nx, Ny, dy, 0.5*dt);
        apply_glm_damping(U, Nx, Ny, 0.5*dt, dx_min);
    }
}
