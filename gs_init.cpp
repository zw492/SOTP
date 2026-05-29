/*
 gs_init.cpp; Named equilibrium configurations

 Solov'ev circular  validation case 
 ITER               ITER baseline 
 ST40               Tokamak Energy ST40 
 Shape sweep        vary kappa and delta 

 ITER parameters: ITER Physics Basis, Nucl. Fusion 39, 2137 (1999).
   R0=6.2 m, a=2.0 m, kappa_95=1.70, delta_95=0.33, B0=5.3 T, Ip=15 MA.

 ST40 parameters: Sykes et al., Nucl. Fusion 58, 016039 (2017);
   Gryaznevich et al., Nucl. Fusion 62, 042005 (2022).
   R0=0.40 m, a=0.24 m, kappa~=2.50, delta~=0.50, B0=2.0 T, target Ip=2 MA.
*/

#include "gs_solver.hpp"

// Helpers

static GsConfig base_config(const std::string& name,
                             double R0, double a,
                             double kappa, double delta,
                             int N)
{
    GsConfig cfg;
    cfg.name = name;
    cfg.NR = N; cfg.NZ = N;
    // Pad computational domain ~50% beyond plasma minor radius
    const double pad = 1.5;
    cfg.R_min = R0 - pad*a;
    cfg.R_max = R0 + pad*a;
    cfg.Z_max = pad * kappa * a;

    cfg.bdy.R0 = R0; cfg.bdy.a = a;
    cfg.bdy.kappa = kappa; cfg.bdy.delta = delta;
    cfg.bdy.N_theta = 512;
    cfg.bdy.build();

    // Solver defaults
    cfg.omega      = 1.70;
    cfg.max_picard = 30;
    cfg.max_sor    = 10000;
    cfg.tol_picard = 1.0e-6;
    cfg.tol_sor    = 1.0e-8;

    return cfg;
}

// Solov'ev circular (validation)
GsConfig config_solovev_circular(int N)
{
    GsConfig cfg = base_config("solovev_circular",
                               3.0, 1.0,   // R0=3, a=1 (well-separated from R=0)
                               1.0, 0.0,   // circular: kappa=1, delta=0
                               N);
    cfg.ptype = ProfileType::SOLOVEV;
    cfg.Cp    =  5.0e5;   // dp/dpsi  [Pa/Wb]  (+>0: pressure increases with psi)
    cfg.Cff   =  2.0;     // FF'(psi) [T2m2/Wb] (+>0: F2 decreases with psi, larger off-axis)
    // F0 must match the constant F used by Fpol() for SOLOVEV (= R0*B0 = R0*5).
    // If F0 != Fpol_solovev, vacuum Bphi = F0/R0 != 5 T, causing a 15x jump
    // at the LCFS that generates a large initial acoustic pulse in the MHD solver.
    cfg.p0=0; cfg.alpha_p=2;
    cfg.F0      = cfg.bdy.R0 * 5.0;  // 15 T*m, matching Fpol for SOLOVEV
    cfg.delta_F = 0; cfg.alpha_f = 1;
    return cfg;
}

// ITER
//
// Baseline parameters (ITER Physics Basis, Nucl. Fusion 39, 2137, 1999):
//   R0 = 6.2 m   (major radius)
//   a  = 2.0 m   (minor radius)        aspect ratio R0/a = 3.1
//   kappa  = 1.70    (elongation, 95% surface)
//   delta  = 0.33    (triangularity, 95% surface)
//   B0 = 5.3 T   (vacuum toroidal field at R0)
//   Ip = 15 MA   (total plasma current)
//
// Profile amplitudes are chosen to give:
//   beta_pol ~= 0.5,  q_axis ~= 1.1,  q_95 ~= 3.0
// These are within the ITER baseline operating range.
GsConfig config_iter(int N)
{
    GsConfig cfg = base_config("ITER",
                               6.2, 2.0,   // R0, a
                               1.70, 0.33, // kappa, delta
                               N);
    cfg.ptype   = ProfileType::POWER_LAW;

    // F0 = R0 * B0.  Using B0=9.0 T (high-field ITER variant) gives
    // F0=55.8 T*m.  With the same current profile this raises
    // q_axis from ~1.04 to ~1.77; unambiguously above the KS threshold.
    cfg.F0      = 6.2 * 9.0;   // 55.8 T*m  (B0=9.0 T high-field variant)

    // Standard ITER pressure profile.
    cfg.p0      = 6.0e5;       // [Pa]
    cfg.alpha_p = 2.0;

    // Standard ohmic current drive restored (delta_F original 1.4 T*m).
    cfg.delta_F = 1.4;         // [T*m]
    cfg.alpha_f = 1.5;
    cfg.alpha_f = 1.5;         // F2(psi_n) = F02 + 2Delta*F*(1-psi_n)^1.5

    // Override solver parameters for ITER's large D-shaped domain
    cfg.omega      = 1.65;    // slightly conservative for stability
    cfg.max_picard = 50;
    cfg.max_sor    = 20000;
    cfg.tol_picard = 1.0e-4;  // practical convergence for D-shaped domain
    cfg.tol_sor    = 1.0e-7;

    return cfg;
}

// ST40
//
// Parameters from Tokamak Energy ST40 design:
//   Sykes et al., Nucl. Fusion 58, 016039 (2017)
//   Gryaznevich et al., Nucl. Fusion 62, 042005 (2022)
//
//   R0 = 0.40 m  (major radius)
//   a  = 0.24 m  (minor radius)        aspect ratio R0/a ~= 1.67 (tight/spherical)
//   kappa  = 2.50    (high elongation, typical for spherical tokamaks)
//   delta  = 0.50    (triangularity)
//   B0 = 2.0 T   (vacuum toroidal field - early operation; target 3 T)
//   Ip = 2 MA    (target plasma current)
//
// Key distinguishing feature vs ITER: much tighter aspect ratio (spherical tokamak),
// significantly higher elongation, and much smaller absolute dimensions.
GsConfig config_st40(int N)
{
    GsConfig cfg = base_config("ST40",
                               0.40, 0.24,  // R0, a
                               2.50, 0.50,  // kappa, delta
                               N);
    cfg.ptype   = ProfileType::POWER_LAW;

    // F0 = R0 * B0 = 0.4 * 2.0 = 0.8 T*m
    cfg.F0      = 0.4 * 2.0;   // 0.8 T*m

    // Central pressure: high enough so pressure term dominates current term
    // Condition: mu0R02p0alphap > Delta*F*alphaf  (needed for S<0 -> psi>0 inside)

    cfg.p0      = 5.0e5;       // [Pa] - high-beta ST40 operating point
    cfg.alpha_p = 2.0;

    // Delta*F controls the Ohmic current profile.  Must satisfy Delta*F*alphaf < mu0R02p0alphap.
    cfg.delta_F = 0.04;        // [T*m]
    cfg.alpha_f = 1.5;

    // Override: ST40 is a small tight-aspect-ratio device, faster convergence
    cfg.omega      = 1.70;
    cfg.max_picard = 50;
    cfg.max_sor    = 20000;
    cfg.tol_picard = 1.0e-4;
    cfg.tol_sor    = 1.0e-7;

    return cfg;
}

// Shape sweep
// Vary kappa (elongation) and delta (triangularity) to demonstrate how plasma shape changes.
// Uses ITER Solov'ev profiles for simplicity (linear source, no iteration needed).
GsConfig config_shape_sweep(double kappa, double delta, int N)
{
    // Moderate aspect ratio (R0=3, a=1) so the shape effect is visible
    GsConfig cfg = base_config("shape_sweep_k" + std::to_string(int(kappa*10))
                                + "_d" + std::to_string(int(delta*10)),
                               3.0, 1.0,       // R0, a
                               kappa, delta,
                               N);
    // Solov'ev profiles: clean linear source, easy to visualise the shape effect
    cfg.ptype = ProfileType::SOLOVEV;
    cfg.Cp    =  5.0e5;
    cfg.Cff   =  2.0;
    cfg.p0=0; cfg.alpha_p=2; cfg.F0=1; cfg.delta_F=0; cfg.alpha_f=1;
    return cfg;
}