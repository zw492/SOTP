/*
 gs_diagnostics.cpp; Equilibrium diagnostics

 Computes the key figures of merit from the converged GS solution:

   beta_tot     = 2mu0 <p> / <B2>       (total beta)
   beta_pol     = 2mu0 <p> / B_pol2     (poloidal beta; B_pol ~ mu0Ip/(2pia))
   I_plasma  = integralintegral J_tor dR dZ        (total plasma current)
   q_axis    = safety factor at the magnetic axis
   q_95      = safety factor at 95% normalized flux surface

 Safety factor: q(psi) ~= F(psi) / (2pi) * oint dell / (R*|gradpsi|)
 I use the flux-surface integral approximation (thin-surface averaging).
*/

#include "gs_solver.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

// F(psi) profile
static double Fpol(double psin, const GsConfig& cfg)
{
    if(cfg.ptype == ProfileType::SOLOVEV){
        // For Solov'ev: F treated as approximately F0 (constant) since Cff is constant.
        // A better model: F2= F02 + 2*Cff*psi, but since psi is small compared to F02,
        // F ~= sqrt(F02+2Cff*psi_n*psi_axis). We use a nominal F0 = R0*B0 ~ 15 T*m.
        // For diagnostics only (not used in the linear solve), this is sufficient.
        return cfg.bdy.R0 * 5.0;   // rough estimate: R0 x 5 T
    }
    const double pn = std::max(0.0, std::min(1.0, psin));

    const double F2 = cfg.F0*cfg.F0 + 2.0*cfg.delta_F*(1.0 - std::pow(pn, cfg.alpha_f));
    return std::sqrt(std::max(F2, 0.0));
}

// Pressure p(psi_n)
static double pressure(double psin, const GsConfig& cfg)
{
    if(cfg.ptype == ProfileType::SOLOVEV){
        // p(psi) = Cp*psi for linear profile (arbitrary normalisation for diagnostics)
        const double psi_ax = 0.1;  // nominal axis flux for display
        // Cp>0 in our convention, psi>0 inside -> positive pressure.
        return std::fabs(cfg.Cp) * psin * psi_ax;
    }
    // p(psi_n) = p0*psi_n^alpha_p: max at axis (psi_n=1), zero at boundary (psi_n=0).
    // NOT (1-psi_n)^alpha_p; that would be zero at axis, wrong for a tokamak.
    const double pn = std::max(0.0, std::min(1.0, psin));
    return cfg.p0 * std::pow(pn, cfg.alpha_p);
}

// Total plasma current
// J_tor = R*p'(psi) + FF'(psi)/R  ->  I_p = integralintegral J_tor dR dZ (simplified form)
// Using the GS identity: J_tor = -S/(mu0) where S is the GS source
// I_p = (1/mu0) integralintegral_{inside} S(R,Z) dR dZ / R  (this is an approximation)
static double compute_Ip(const GsGrid& g, const GsConfig& cfg)
{
    // Total plasma current Ip = integralintegral J_tor dR dZ
    // From GS equation: mu0 R J_tor = -Delta**psi = +S  (with our convention S<0 -> Jtor<0)
    // Physically, the current flows in the -phi direction for standard tokamak.
    // We report |Ip| as a positive number.
    double Ip = 0.0;
    for(int iR = 1; iR < g.NR-1; ++iR)
    for(int iZ = 1; iZ < g.NZ-1; ++iZ){
        if(!g.mask[g.idx(iR,iZ)]) continue;
        const double psin = g.psin(iR,iZ);
        const double pn   = std::max(0.0, std::min(1.0, psin));
        const double R    = g.R[iR];
        double Jtor = 0.0;
        if(cfg.ptype == ProfileType::POWER_LAW && g.psi_axis > 1e-30){
            // dp/dpsi = p0*alpha_p*psi_n^(alpha_p-1)/psi_axis  > 0
            // FF'(psi) = -Delta*F*alpha_f*psi_n^(alpha_f-1)/psi_axis < 0
            // J_tor = R*(dp/dpsi) + FF'(psi)/(mu0R)   [from GS equation divided by mu0R]
            const double dp = cfg.p0 * cfg.alpha_p
                            * std::pow(std::max(1e-12,pn), cfg.alpha_p-1.0) / g.psi_axis;
            const double FFp = -cfg.delta_F * cfg.alpha_f
                             * std::pow(std::max(1e-12,pn), cfg.alpha_f-1.0) / g.psi_axis;
            Jtor = R * dp + FFp / (MU0 * R);
        } else {
            // Solov'ev: dp/dpsi=Cp>0, FF'=Cff>0
            Jtor = R * cfg.Cp + cfg.Cff / (MU0 * R);
        }
        Ip += std::fabs(Jtor) * g.dR * g.dZ;   // accumulate |Jtor| dA
    }
    return Ip;
}

// Volume-averaged pressure
static double volume_avg_p(const GsGrid& g, const GsConfig& cfg)
{
    double sum_p = 0.0, vol = 0.0;
    for(int iR = 0; iR < g.NR; ++iR)
    for(int iZ = 0; iZ < g.NZ; ++iZ){
        if(!g.mask[g.idx(iR,iZ)]) continue;
        const double psin = g.psin(iR, iZ);
        const double p = pressure(psin, cfg);
        // Volume element in cylinder: 2pi R dR dZ
        const double dV = 2.0 * 3.14159265358979323846 * g.R[iR] * g.dR * g.dZ;
        sum_p += std::fabs(p) * dV;
        vol   += dV;
    }
    return (vol > 0.0) ? sum_p / vol : 0.0;
}

// Safety factor q on a flux surface
// Approximate q(psi_n) using the large-aspect-ratio formula:
//   q ~= F(psi) * area_enclosed / (integral 1/(R2|gradpsi|) dA)
//
// Here we use the cruder but robust estimate:
//   q ~= F * (2pi * r_eff) / (2pi * R_av * |gradpsi|_av)
// where r_eff = half-width of flux surface, and averages are over the surface.
// For a proper calculation, one should integrate along flux contours.

static double q_approx(double psin_target, const GsGrid& g, const GsConfig& cfg)
{
    if(g.psi_axis < 1e-30) return 0.0;
    const double psi_t = psin_target * g.psi_axis;
    const double F = Fpol(psin_target, cfg);
    double dpsidR2_sum = 0.0, n_cells = 0.0;

    for(int iR = 1; iR < g.NR-1; ++iR)
    for(int iZ = 1; iZ < g.NZ-1; ++iZ){
        if(!g.mask[g.idx(iR,iZ)]) continue;
        // Only sum cells near this flux surface (within +-5% of psi_t)
        const double psi_here = g.psi[g.idx(iR,iZ)];
        if(std::fabs(psi_here - psi_t) > 0.05*g.psi_axis) continue;
        // Compute |gradpsi|2
        const double dpR = (g.psi[g.idx(iR+1,iZ)] - g.psi[g.idx(iR-1,iZ)]) / (2.0*g.dR);
        const double dpZ = (g.psi[g.idx(iR,iZ+1)] - g.psi[g.idx(iR,iZ-1)]) / (2.0*g.dZ);
        const double grad2 = dpR*dpR + dpZ*dpZ;
        if(grad2 < 1e-60) continue;
        dpsidR2_sum += g.R[iR] / std::sqrt(grad2);
        n_cells += 1.0;
    }
    if(n_cells < 3.0 || dpsidR2_sum < 1e-30) return 0.0;
    // q ~= F / (2pi) * (2pi * sum_dR / (n_cells * R_mid * |gradpsi|_avg))
    // simplifies to: q ~= F * sum / (dpsidR2_sum_total)
    // Using the large-aspect-ratio approximation:
    return F * n_cells / (2.0 * 3.14159265358979323846 * dpsidR2_sum);
}

// Main diagnostics entry
void compute_diagnostics(GsGrid& g, const GsConfig& cfg)
{
    if(g.psi_axis < 1e-30) return;

    // Plasma current
    g.I_plasma = compute_Ip(g, cfg);

    // Volume-averaged pressure
    const double avg_p = volume_avg_p(g, cfg);

    // Volume-averaged B2 (approximation: B2 ~= B02 for large aspect ratio)
    // For a proper calculation, B2 = (gradpsi)2/R2 + F2/R2
    const double B0_approx = cfg.bdy.R0 > 0.1
        ? cfg.F0 / cfg.bdy.R0 : 5.0;  // use nominal F0/R0 = B0
    const double B02 = B0_approx * B0_approx;

    // Total beta = 2mu0<p>/B2
    g.beta_tot = (B02 > 0.0) ? 2.0 * MU0 * avg_p / B02 : 0.0;

    // Poloidal beta: beta_pol = 2mu0 <p> / B_pol2  where B_pol ~= mu0Ip/(2pia)
    const double a = cfg.bdy.a;
    const double Ip_min = 1.0e4;  // 10 kA minimum to avoid overflow
    const double Ip_use = std::max(std::fabs(g.I_plasma), Ip_min);
    const double Bpol2 = std::pow(MU0 * Ip_use / (2.0 * 3.14159265358979323846 * a), 2);
    g.beta_pol = 2.0 * MU0 * avg_p / Bpol2;

    // Safety factor at axis (psi_n -> 1): large-aspect-ratio estimate q ~= F*a2/(Ip*R0*mu0/2pi)
    // We use the approximate formula: q_axis ~= 2piF0*a2/(mu0*Ip*R02)  (for comparison)
    if(std::fabs(g.I_plasma) > 1e-3){
        g.q_axis = 2.0 * 3.14159265358979323846 * cfg.F0 * a * a
                 / (MU0 * std::fabs(g.I_plasma) * cfg.bdy.R0 * cfg.bdy.R0);
        g.q_95   = g.q_axis * (cfg.bdy.R0 / a) / 0.95;  // rough scaling
    } else {
        g.q_axis = 0.0; g.q_95 = 0.0;
    }

    // Better q estimate using the flux-surface averaging
    const double q_ax_fs = q_approx(0.95, g, cfg);  // near axis
    const double q_95_fs = q_approx(0.05, g, cfg);  // near boundary
    if(q_ax_fs > 0.1) g.q_axis = q_ax_fs;
    if(q_95_fs > 0.1) g.q_95   = q_95_fs;
}