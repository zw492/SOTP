/*gs_perturb.cpp
 Applies a single (m,n) velocity perturbation to an MHD equilibrium.
 The perturbation velocity in cylindrical components is:
   v_R(R,phi,Z)   =  eps * v_ref * G(r_minor) * cos(m*theta + n*phi)
   v_Z(R,phi,Z)   = +eps * v_ref * G(r_minor) * sin(m*theta + n*phi)
   v_phi          =  0   (no toroidal perturbation)
 where:
   r_minor = sqrt((R-R_axis)^2 + (Z-Z_axis)^2)  minor-radius distance
   theta   = atan2(Z - Z_axis, R - R_axis)      poloidal angle
   G(r)    = exp(-r^2 / (2*sigma^2))            Gaussian envelope
   sigma   = sigma_frac * a                     width
 Converting to Cartesian (phi = atan2(y,x)):
   v_x = v_R * cos(phi) - v_phi * sin(phi)
   v_y = v_R * sin(phi) + v_phi * cos(phi)
   v_z = v_Z
 The conserved state (iMX, iMY, iMZ) is updated by rho * delta_v.
 The total energy iEN is updated by the kinetic energy change:
   delta_E = 0.5 * rho * (v_new^2 - v_old^2)
   (since the equilibrium has v=0, delta_E = 0.5 * rho * |delta_v|^2)
*/

#include "gs_perturb.hpp"
#include "mhd3d.hpp"
#include <cmath>
#include <algorithm>

static constexpr double PI = 3.14159265358979323846;

// make_perturb_config
PerturbConfig make_perturb_config(const TokamakMhdConfig& mhd_cfg,
                                  const GsGrid&           gs_grid,
                                  int m, int n, double eps)
{
    PerturbConfig pc;
    pc.m     = m;
    pc.n     = n;
    pc.eps   = eps;
    pc.v_ref = 1.0;   // overwrite with v_alfven_max after calling init_tokamak_from_gs

    pc.R_axis = gs_grid.R[gs_grid.iR_ax];
    pc.Z_axis = gs_grid.Z[gs_grid.iZ_ax];

    pc.sigma_frac = 0.5;
    pc.a          = mhd_cfg.gs_cfg->bdy.a;

    pc.Lx = mhd_cfg.Lx;
    pc.Ly = mhd_cfg.Ly;
    pc.Lz = mhd_cfg.Lz;
    return pc;
}

// apply_perturbation
void apply_perturbation(Grid3D& U, int Nx, int Ny, int Nz,
                        const PerturbConfig& pc,
                        const double* blend_mask)
{
    const double dx = 2.0*pc.Lx / Nx;
    const double dy = 2.0*pc.Ly / Ny;
    const double dz = 2.0*pc.Lz / Nz;

    const double sigma = pc.sigma_frac * pc.a;
    const double A     = pc.eps * pc.v_ref;   // perturbation amplitude

    for(int i = 2; i <= Nx+1; ++i)
    for(int j = 2; j <= Ny+1; ++j)
    for(int k = 2; k <= Nz+1; ++k){

        const double x   = -pc.Lx + (i-2+0.5)*dx;
        const double y   = -pc.Ly + (j-2+0.5)*dy;
        const double z   = -pc.Lz + (k-2+0.5)*dz;

        // Cylindrical coordinates
        const double R   = std::max(std::sqrt(x*x + y*y), 1.0e-6);
        const double phi = std::atan2(y, x);

        // Distance from magnetic axis in poloidal plane
        const double dR     = R  - pc.R_axis;
        const double dZ     = z  - pc.Z_axis;
        const double r_min  = std::sqrt(dR*dR + dZ*dZ);
        const double theta  = std::atan2(dZ, dR);   // poloidal angle

        // Gaussian envelope (localised inside plasma)
        const double G = std::exp(-0.5 * (r_min/sigma) * (r_min/sigma));

        // Mode phase (m*theta + n*phi)
        const double phase = pc.m * theta + pc.n * phi;

        // Plasma-only weight: use GS blend mask
        double w_plasma;
        if(blend_mask){
            // Linear index: i*(Ny+4)*(Nz+4) + j*(Nz+4) + k
            w_plasma = blend_mask[i*(Ny+4)*(Nz+4) + j*(Nz+4) + k];
        } else {
            // Fallback: circular approximation (no blend available)
            w_plasma = 0.5*(1.0 - std::tanh((r_min/pc.a - 0.9)/0.1));
        }
        const double Aeff = A * G * w_plasma;   // amplitude tapered by GS blend

        // Perturbation velocity in cylindrical components (m=1, n=1 kink):
        //   v_R = +eps * v_ref * G(r_minor) * cos(m*theta + n*phi)
        //   v_Z = +eps * v_ref * G(r_minor) * sin(m*theta + n*phi)
        //   v_phi = 0   (no toroidal angular momentum injection)
        // Signs: the + convention makes the initial displacement in the
        // +R direction at theta=0, phi=0 (outboard midplane).
        const double dv_R = Aeff * std::cos(phase);
        const double dv_Z = Aeff * std::sin(phase);

        // Convert to Cartesian
        const double cp = std::cos(phi), sp = std::sin(phi);
        const double dvx = dv_R * cp;
        const double dvy = dv_R * sp;
        const double dvz = dv_Z;

        // Update conserved momentum and energy (only where w_plasma > 0)
        if(Aeff > 1.0e-14){
            const double rho = U(i,j,k)[iRHO];
            U(i,j,k)[iMX] += rho * dvx;
            U(i,j,k)[iMY] += rho * dvy;
            U(i,j,k)[iMZ] += rho * dvz;
            // Kinetic energy change: v_eq=0 so new KE = 0.5*rho*|dv|^2
            U(i,j,k)[iEN] += 0.5 * rho * (dvx*dvx + dvy*dvy + dvz*dvz);
        }
    }
}