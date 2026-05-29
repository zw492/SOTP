/*gs_solver.hpp; Grad-Shafranov equilibrium solver

 Solves the Grad-Shafranov equation:
   Delta**psi = R d/dR(1/R * dpsi/dR) + d2psi/dZ2  =  -mu0R2p'(psi) - F*F'(psi)
 where psi is the poloidal flux function [Wb = V*s],
 p(psi) is the plasma pressure profile [Pa],
 F(psi) = R*Bphi is the poloidal current function [T*m].
 Geometry: 2-D (R,Z) half-plane, R > 0.
 Boundary: fixed-boundary; psi = 0 on the plasma separatrix (Miller shape).
 Solver:   Picard iteration (outer) + SOR (inner linear solve).
 Compile (with gs_solver.cpp, gs_solovev.cpp, gs_init.cpp, etc.):
   g++ -O3 -std=c++17 -o gs_main gs_main.cpp gs_solver.cpp gs_solovev.cpp \
       gs_init.cpp gs_diagnostics.cpp gs_io.cpp
*/

#pragma once
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

// Physical constants
static constexpr double MU0 = 4.0 * 3.14159265358979323846 * 1.0e-7; // [T*m/A]

// Plasma boundary (Miller parameterization)
//
//   R_b(theta) = R0 + a*cos(theta + arcsin(delta)*sin(theta))
//   Z_b(theta) = kappa*a*sin(theta),    theta in [0, 2pi]
//
// Handles circular (kappa=1,delta=0), ITER D-shape, and ST40 spherical geometry.
struct GsBoundary {
    double R0;       // major radius [m]
    double a;        // minor radius [m]
    double kappa;    // elongation  kappa  (> 1 for vertically elongated)
    double delta;    // triangularity delta (> 0 for D-shape pointing inward)
    int    N_theta;  // polygon resolution (default: 512)

    std::vector<double> Rb, Zb;  // polygon vertices

    void build();                                 // fill Rb, Zb
    bool contains(double R, double Z) const;      // point-in-polygon (ray-casting)
};

// Profile type
enum class ProfileType {
    SOLOVEV,    // p'(psi)=Cp, FF'(psi)=Cff (constants); linear PDE, exact solution known
    POWER_LAW   // p(psi_n)=p0*(1-psi_n)^alpha_p; nonlinear PDE, Picard iteration
};

// Configuration
struct GsConfig {
    std::string  name;         // label for output files

    // 2-D computational grid
    int    NR, NZ;             // number of grid points in R, Z
    double R_min, R_max;       // R extent [m]  (R_min > 0)
    double Z_max;              // Z extent [-Z_max, Z_max] [m]

    GsBoundary bdy;
    ProfileType ptype;

    // Solov'ev profile parameters (ptype == SOLOVEV)
    // RHS = -mu0Cp R2 - Cff  (both constants, independent of psi)
    double Cp;   // dp/dpsi      [Pa/Wb]      (< 0 for pressure decreasing outward)
    double Cff;  // F*dF/dpsi    [T2*m2/Wb]  (< 0)

    // Power-law profile parameters (ptype == POWER_LAW)
    double p0;       
    double alpha_p;  
    double F0;       
    double delta_F;  
    double alpha_f;  

    // Solver parameters
    double omega;       
    int    max_picard;  
    int    max_sor;     // max SOR sweeps per Picard
    double tol_picard;  // ||Delta*psi||/||psi|| < tol
    double tol_sor;     // max residual < tol
};

// Grid and converged solution
struct GsGrid {
    int NR, NZ;
    double dR, dZ;
    std::vector<double> R, Z;     // coordinate arrays [NR], [NZ]
    std::vector<double> psi;      // psi field [NR*NZ]
    std::vector<bool>   mask;     // true = inside plasma [NR*NZ]

    // Magnetic axis
    double psi_axis;              // psi at axis [Wb]
    int    iR_ax, iZ_ax;          // grid index of axis

    // Diagnostic scalars (filled by compute_diagnostics)
    double beta_tot;   // volume averaged beta = <p>/(B2/2mu0)
    double beta_pol;   // poloidal beta: 2mu0<p>*Volume/(mu0Ip/(2pi))2... 
    double q_axis;     
    double q_95;       
    double I_plasma;   // total toroidal plasma current [A]

    inline int    idx(int iR, int iZ) const { return iR * NZ + iZ; }
    inline double psin(int iR, int iZ) const {
        return (psi_axis > 1e-30) ? psi[idx(iR,iZ)] / psi_axis : 0.0;
    }
};

// Core solver (gs_solver.cpp)
GsGrid make_grid    (const GsConfig& cfg);
void   build_mask   (GsGrid& g, const GsBoundary& bdy);
void   find_axis    (GsGrid& g);
bool   picard_solve (GsGrid& g, const GsConfig& cfg);   // returns true if converged

// Solov'ev analytic solution (gs_solovev.cpp)
//
// For the CIRCULAR boundary case (kappa=1, delta=0):
//   Boundary circle: (R-R0)2 + Z2 = r_b2
//   Source: Delta**psi = -mu0Cp R2 - Cff
//   Exact: psi = -mu0Cp/8 R4 - Cff/2 Z2 + c0 + c1 R2 + c2(R4-4R2Z2)
//   with c0,c1,c2 determined by psi=0 on the boundary circle.
//
// Returns the exact psi at (R,Z). Coefficients computed once per (R0,r_b,Cp,Cff).
double solovev_exact(double R, double Z,
                     double R0, double r_b,
                     double Cp, double Cff);

// For external callers that want the coefficients directly:
struct SolovevCoeffs { double c0, c1, c2; double psi_axis; };
SolovevCoeffs solovev_coeffs(double R0, double r_b, double Cp, double Cff);

// Named configurations (gs_init.cpp)
GsConfig config_solovev_circular(int N = 128);  
GsConfig config_iter            (int N = 256);  
GsConfig config_st40            (int N = 256);  
GsConfig config_shape_sweep     (double kappa, double delta, int N = 128);

// Diagnostics (gs_diagnostics.cpp)
void compute_diagnostics(GsGrid& g, const GsConfig& cfg);

// I/O (gs_io.cpp)
void write_psi_dat (const GsGrid& g, const GsConfig& cfg, const std::string& f);
void write_vtk     (const GsGrid& g, const GsConfig& cfg, const std::string& f);
void write_diag_dat(const GsGrid& g, const GsConfig& cfg, const std::string& f);