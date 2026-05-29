/*gs_solver.cpp Core Grad-Shafranov PDE solver
 Discretises Delta**psi = S(R,Z;psi) on a uniform (R,Z) grid.
 Second order finite differences:
   Delta**psi ~= (psi_{i+1,j}-2psi_{i,j}+psi_{i-1,j})/dR2
         - (psi_{i+1,j}-psi_{i-1,j})/(2*R_i*dR)
         + (psi_{i,j+1}-2psi_{i,j}+psi_{i,j-1})/dZ2
 Inner solve: SOR (Successive Over Relaxation) with omega = cfg.omega.
 Outer loop:  Picard iteration for the nonlinear source S(psi).
 Boundary condition: psi = 0 on the plasma separatrix and outside.
*/

#include "gs_solver.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cstring>

// GsBoundary
void GsBoundary::build()
{
    if(N_theta < 4) N_theta = 512;
    const double ds = std::asin(delta);  // arcsin(delta)
    const int N = N_theta;
    Rb.resize(N+1); Zb.resize(N+1);
    for(int i = 0; i < N; ++i){
        const double theta = 2.0 * 3.14159265358979323846 * i / N;
        Rb[i] = R0 + a * std::cos(theta + ds * std::sin(theta));
        Zb[i] = kappa * a * std::sin(theta);
    }
    Rb[N] = Rb[0]; Zb[N] = Zb[0];  // close polygon
}

bool GsBoundary::contains(double R, double Z) const
{
    // Ray-casting point-in-polygon: count crossings with a ray in +R direction
    const int n = (int)Rb.size() - 1;  // last = first (closed)
    bool inside = false;
    for(int i = 0, j = n-1; i < n; j = i++){
        const double Ri = Rb[i], Zi = Zb[i];
        const double Rj = Rb[j], Zj = Zb[j];
        if(((Zi > Z) != (Zj > Z)) &&
           (R < Rj + (Ri - Rj) * (Z - Zj) / (Zi - Zj)))
            inside = !inside;
    }
    return inside;
}

// Grid construction
GsGrid make_grid(const GsConfig& cfg)
{
    GsGrid g;
    g.NR = cfg.NR; g.NZ = cfg.NZ;
    g.dR = (cfg.R_max - cfg.R_min) / (cfg.NR - 1);
    g.dZ = (2.0 * cfg.Z_max)       / (cfg.NZ - 1);
    g.R.resize(cfg.NR); g.Z.resize(cfg.NZ);
    for(int i = 0; i < cfg.NR; ++i) g.R[i] = cfg.R_min + i * g.dR;
    for(int j = 0; j < cfg.NZ; ++j) g.Z[j] = -cfg.Z_max + j * g.dZ;
    const int N = cfg.NR * cfg.NZ;
    g.psi .assign(N, 0.0);
    g.mask.assign(N, false);
    g.psi_axis = 1.0; g.iR_ax = cfg.NR/2; g.iZ_ax = cfg.NZ/2;
    g.beta_tot = g.beta_pol = g.q_axis = g.q_95 = g.I_plasma = 0.0;
    return g;
}

void build_mask(GsGrid& g, const GsBoundary& bdy)
{
    for(int iR = 0; iR < g.NR; ++iR)
    for(int iZ = 0; iZ < g.NZ; ++iZ)
        g.mask[g.idx(iR,iZ)] = bdy.contains(g.R[iR], g.Z[iZ]);
}

// Axis finder
void find_axis(GsGrid& g)
{
    g.psi_axis = 0.0; g.iR_ax = 0; g.iZ_ax = 0;
    for(int iR = 1; iR < g.NR-1; ++iR)
    for(int iZ = 1; iZ < g.NZ-1; ++iZ){
        const int k = g.idx(iR,iZ);
        if(g.mask[k] && g.psi[k] > g.psi_axis){
            g.psi_axis = g.psi[k];
            g.iR_ax = iR; g.iZ_ax = iZ;
        }
    }
    if(g.psi_axis < 1e-30) g.psi_axis = 1.0;
}

// Source computation
// S(R,Z) = -mu0R2p'(psi) - FF'(psi)  at grid point (iR,iZ).
static double compute_source(const GsGrid& g, const GsConfig& cfg, int iR, int iZ)
{
    const double R    = g.R[iR];

    if(cfg.ptype == ProfileType::SOLOVEV){
        // Linear source: independent of psi; single Picard pass suffices
        return -MU0 * cfg.Cp * R * R - cfg.Cff;
    }

    // Power law profiles: psi_n=psi/psi_axis in[0,1] (0 at boundary, 1 at axis)
    // p(psi_n)=p0*psi_n^alpha_p -> p=0 at boundary, p=p0 at axis
    // dp/dpsi = p0*alpha_p*psi_n^(alpha_p-1)/psi_axis > 0
    // F2(psi_n)=F02+2Delta*F*(1-psi_n^alpha_f) -> larger off-axis, equals F02 at axis
    // FF'(psi)=-Delta*F*alpha_f*psi_n^(alpha_f-1)/psi_axis < 0
    // -> S = -mu0R2*(dp/dpsi) - FF'(psi) < 0  -> psi>0 inside
    const double psin = g.psin(iR,iZ);
    const double pn   = std::max(1e-12, std::min(1.0, psin));
    const double dp_dpsi = (g.psi_axis > 1e-30)
        ?  cfg.p0 * cfg.alpha_p * std::pow(pn, cfg.alpha_p-1.0) / g.psi_axis : 0.0;
    const double FFp = (g.psi_axis > 1e-30)
        ? -cfg.delta_F * cfg.alpha_f * std::pow(pn, cfg.alpha_f-1.0) / g.psi_axis : 0.0;
    return -MU0 * R * R * dp_dpsi - FFp;
}

// SOR inner solver
// Solves Delta**psi = S (with S fixed) using successive over-relaxation.
// Updates only mask=true points; psi=0 is enforced on mask=false.
static double sor_sweep(GsGrid& g, const GsConfig& cfg,
                        const std::vector<double>& S)
{
    const double dR = g.dR, dZ = g.dZ;
    const double dR2 = dR*dR, dZ2 = dZ*dZ;
    const double omega = cfg.omega;
    double max_res = 0.0;

    for(int iR = 1; iR < g.NR-1; ++iR){
        const double R  = g.R[iR];
        // Stencil coefficients
        const double aRp = (1.0/dR2 - 1.0/(2.0*R*dR));   // coeff of psi_{i+1,j}
        const double aRm = (1.0/dR2 + 1.0/(2.0*R*dR));   // coeff of psi_{i-1,j}
        const double aZ  = 1.0 / dZ2;                      // coeff of psi_{i,j+-1}
        const double diag = 2.0/dR2 + 2.0/dZ2;

        for(int iZ = 1; iZ < g.NZ-1; ++iZ){
            const int k = g.idx(iR,iZ);
            if(!g.mask[k]) continue; // keep psi=0 (exterior) or analytic (bdry-fixed)

            // Gauss-Seidel update (using updated neighbours already computed)
            // psi_GS = (neighbors - S) / diag
            const double rhs = -S[k]
                + aRp * g.psi[g.idx(iR+1,iZ)]
                + aRm * g.psi[g.idx(iR-1,iZ)]
                + aZ  * g.psi[g.idx(iR,iZ+1)]
                + aZ  * g.psi[g.idx(iR,iZ-1)];
            const double psi_GS = rhs / diag;
            const double delta  = psi_GS - g.psi[k];
            g.psi[k] += omega * delta;

            // Residual: |Delta**psi - S| at this cell
            const double res = std::fabs(
                aRp*g.psi[g.idx(iR+1,iZ)] + aRm*g.psi[g.idx(iR-1,iZ)]
               + aZ*(g.psi[g.idx(iR,iZ+1)]+g.psi[g.idx(iR,iZ-1)])
               - diag*g.psi[k] - S[k]);
            max_res = std::max(max_res, res);
        }
    }
    return max_res;
}

// Picard iteration
// Outer loop: recompute source S from current psi; inner loop: SOR.
bool picard_solve(GsGrid& g, const GsConfig& cfg)
{
    const int N = g.NR * g.NZ;
    std::vector<double> psi_old(N), S(N);

    // Warm start for power-law profiles: parabolic psi so psi_n != 0.
    // Without this, psi=0 -> psin=0 -> S=0 -> SOR solves trivially -> stuck at psi=0.
    if(cfg.ptype == ProfileType::POWER_LAW){
        const double R0 = cfg.bdy.R0, a = cfg.bdy.a, ka = cfg.bdy.kappa * a;
        for(int iR = 0; iR < g.NR; ++iR)
        for(int iZ = 0; iZ < g.NZ; ++iZ){
            const int k = g.idx(iR,iZ);
            if(!g.mask[k]){ g.psi[k]=0.0; continue; }
            const double dR = (g.R[iR]-R0)/a;
            const double dZ = g.Z[iZ] / ka;
            g.psi[k] = std::max(0.0, 1.0 - dR*dR - dZ*dZ);
        }
        find_axis(g);  
    }

    // Picard relaxation parameter: damp updates to improve convergence stability.
    // lambda=1 is pure Picard; lambda<1 adds inertia. 0.7 works well for nonlinear GS.
    const double lambda = (cfg.ptype == ProfileType::POWER_LAW) ? 0.7 : 1.0;

    for(int iter = 0; iter < cfg.max_picard; ++iter){

        // Snapshot of psi at START of this Picard step
        std::copy(g.psi.begin(), g.psi.end(), psi_old.begin());

        // Compute source S from current psi
        for(int iR = 1; iR < g.NR-1; ++iR)
        for(int iZ = 1; iZ < g.NZ-1; ++iZ){
            const int k = g.idx(iR,iZ);
            S[k] = g.mask[k] ? compute_source(g,cfg,iR,iZ) : 0.0;
        }

        // SOR inner solve
        double sor_res = 0.0;
        for(int s = 0; s < cfg.max_sor; ++s){
            sor_res = sor_sweep(g, cfg, S);
            if(sor_res < cfg.tol_sor) break;
        }

        // Picard relaxation: blend new and old psi for stability
        if(lambda < 1.0){
            for(int k = 0; k < N; ++k)
                if(g.mask[k])
                    g.psi[k] = lambda*g.psi[k] + (1.0-lambda)*psi_old[k];
        }

        // Update axis
        find_axis(g);

        // Convergence: relative L2 change between consecutive Picard iterates
        if(cfg.ptype == ProfileType::SOLOVEV)
            return (sor_res < cfg.tol_sor);

        {
            double sum2 = 0.0; int n_cells = 0;
            for(int k = 0; k < N; ++k){
                if(!g.mask[k]) continue;
                const double d = g.psi[k] - psi_old[k];
                sum2 += d*d; ++n_cells;
            }
            const double rel_L2 = (n_cells > 0)
                ? std::sqrt(sum2/n_cells) / std::max(g.psi_axis, 1e-30) : 1.0;
            if(rel_L2 < cfg.tol_picard) return true;
        }
    }
    return false;
}