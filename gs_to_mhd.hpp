/*
 gs_to_mhd.hpp; map 2-D GS equilibrium onto 3-D Cartesian MHD grid
 The GS solver produces a 2-D axisymmetric equilibrium in cylindrical
 coordinates (R, Z).  The 3-D MHD solver uses a Cartesian box (x, y, z).
 Embedding geometry (single phi-plane at t=0):
   Cartesian x = R * cos(phi)   with phi=0 on the mid-plane
   Cartesian y = R * sin(phi)   (=> y=0 on the xz mid-plane)
   Cartesian z = Z
 Given a Cartesian grid point (x_i, y_j, z_k):
   R   = sqrt(x_i^2 + y_j^2)
   phi = atan2(y_j, x_i)
   Z   = z_k
 psi_n(R,Z) is obtained by bilinear interpolation from the GS grid.
 Magnetic field in cylindrical components:
   B_R(R,Z)   = -(1/R) * dpsi/dZ     (computed by finite diff on GS grid)
   B_Z(R,Z)   = +(1/R) * dpsi/dR
   B_phi(R,Z) = F(psi_n) / R        where F = sqrt(F0^2 + 2*dF*(1-psi_n)^af)

 Converting to Cartesian:
   Bx = B_R * cos(phi) - B_phi * sin(phi)
   By = B_R * sin(phi) + B_phi * cos(phi)
   Bz = B_Z
 Profiles (psi_n in [0,1]; 0=boundary, 1=axis):
   rho(psi_n) = rho0 * psi_n^alpha_rho + rho_floor
   p  (psi_n) = p0   * psi_n^alpha_p
 The MHD code uses mu_0 = 1 (normalised units), so B is in Alfven units.
 Scaling: choose rho0=1, then p0 = beta * B0^2 / 2 and B0 from the GS F0/R0.
 Compile alongside all GS and MHD translation units.
*/

#pragma once
#include "mhd3d.hpp"
#include "gs_solver.hpp"

// Normalised-unit tokamak MHD configuration
struct TokamakMhdConfig {
    // Cartesian box: cells and physical half-widths [m] (= GS domain extents)
    int    Nx, Ny, Nz;   
    double Lx, Ly, Lz;   

    // Pointers to converged GS solution
    const GsConfig* gs_cfg;
    const GsGrid*   gs_grid;

    // Density profile rho(psi_n) = rho0 * psi_n^alpha_rho + rho_floor
    double rho0;           
    double alpha_rho;      
    double rho_floor;      
    double p_floor;        
    double gamma;          
};


TokamakMhdConfig default_tokamak_config(const GsConfig& gs_cfg,
                                        const GsGrid&   gs_grid,
                                        int N = 64);

// fill Grid3D from GS equilibrium
// Allocates U, fills every cell with the conserved MHD state derived from the GS equilibrium.
// Returns the maximum Alfven speed (useful for setting dt).
double init_tokamak_from_gs(Grid3D& U, const TokamakMhdConfig& cfg);

// staggered face-B init from GS field
// Call this AFTER ct_alloc + ct_init_faces to replace the O(dx) cell-average face B with the GS field evaluated at face-centre positions.
// Reduces face div-B from O(dx) to O(dx^2).
void ct_init_faces_tokamak(const TokamakMhdConfig& cfg,
                           int Nx, int Ny, int Nz);

// Proper vacuum solver support
// Fills cell_blend[(Nx+4)*(Ny+4)*(Nz+4)] with the tanh blend weight for every physical cell, using the GS plasma mask to give blend=0 outside the plasma.
// blend=1 deep inside, blend=0 outside/at boundary.
// Used by tokamak_main to identify vacuum cells for the vacuum projection.
void compute_blend_mask(const TokamakMhdConfig& cfg,
                        int Nx, int Ny, int Nz,
                        std::vector<double>& mask);

// reflective conducting wall BC
// The normal velocity component is negated in the ghosts (perfect conductor).
// B normal is copied, B tangential is negated (zero tangential E at wall).
// Applied to all six faces; use instead of periodic/outflow for tokamak.
void apply_bc_tokamak_wall(Grid3D& U, int Nx, int Ny, int Nz);