/*gs_perturb.hpp; perturbation of MHD equilibrium
 Adds a small velocity perturbation of the form
   v_perturb(R, phi, Z) = eps * v0 * f(R,Z) * sin(m*theta_pol + n*phi)
 to an otherwise stationary tokamak equilibrium.
 Here:
   m    = poloidal mode number
   n    = toroidal mode number
   eps  = amplitude (typically 0.01; 1% of Alfven speed)
   v0   = reference speed (Alfven speed at axis, returned by init_tokamak_from_gs)
   f(R,Z) = Gaussian envelope localised inside the plasma
   theta_pol = poloidal angle: atan2(Z - Z_axis, R - R_axis)
 The perturbation acts on the poloidal velocity components (v_R and v_Z),
 which are the most relevant for pressure-driven (ballooning / interchange)
 and current-driven (kink) instabilities.
 Mode combinations of interest:
   (m=1, n=1): external kink / tearing mode
   (m=2, n=1): external kink harmonic
   (m=1, n=0): vertical displacement event (VDE)
   (m=2, n=2): ballooning
 After applying the perturbation, call apply_bc_tokamak_wall() to enforce the conducting-wall BC on the ghost cells.
*/

#pragma once
#include "mhd3d.hpp"
#include "gs_to_mhd.hpp"
#include "gs_solver.hpp"

struct PerturbConfig {
    int    m;       // poloidal mode number
    int    n;       // toroidal mode number
    double eps;     // relative amplitude (fraction of v_alfven_max)
    double v_ref;   // reference speed (v_alfven_max from init_tokamak_from_gs)

    // Plasma axis location (cylindrical)
    double R_axis;  // from GsGrid.R[iR_ax]
    double Z_axis;  // from GsGrid.Z[iZ_ax]

    // Gaussian envelope width (fraction of minor radius a)
    double sigma_frac;  // default 0.5 (half the minor radius)
    double a;           // minor radius [m]

    // Cartesian box geometry (same as TokamakMhdConfig)
    double Lx, Ly, Lz;
};

// Build PerturbConfig from the tokamak MHD config and a GS solution
PerturbConfig make_perturb_config(const TokamakMhdConfig& mhd_cfg,
                                  const GsGrid&           gs_grid,
                                  int m, int n, double eps);

// Apply the (m,n) perturbation to the velocity field in Grid3D U.
// Updates iMX, iMY, iMZ and iEN (total energy) in every physical cell.
void apply_perturbation(Grid3D& U, int Nx, int Ny, int Nz,
                        const PerturbConfig& pcfg,
                        const double* blend_mask = nullptr);