/*
 gs_io.cpp; Output routines for the GS equilibrium solver

 write_psi_dat    ; text file: R Z psi psi_n Bpol Btor p
 write_vtk        ; VTK rectilinear grid for ParaView/VisIt
 write_diag_dat   ; scalar diagnostics: beta, q, Ip, axis location
*/

#include "gs_solver.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>

static constexpr double PI = 3.14159265358979323846;

// Poloidal field magnitude |Bpol| = |gradpsi| / R
static double Bpol_at(const GsGrid& g, int iR, int iZ)
{
    if(iR < 1 || iR > g.NR-2 || iZ < 1 || iZ > g.NZ-2) return 0.0;
    const double dpR = (g.psi[g.idx(iR+1,iZ)] - g.psi[g.idx(iR-1,iZ)]) / (2.0*g.dR);
    const double dpZ = (g.psi[g.idx(iR,iZ+1)] - g.psi[g.idx(iR,iZ-1)]) / (2.0*g.dZ);
    return std::sqrt(dpR*dpR + dpZ*dpZ) / g.R[iR];
}

// Toroidal field F = R*Bphi  ->  Btor = F/R
static double Btor_at(double psin, const GsConfig& cfg)
{
    if(cfg.ptype == ProfileType::SOLOVEV){
        return std::sqrt(std::max(0.0, cfg.F0*cfg.F0 + 2.0*cfg.Cff*psin*1.0))
               / cfg.bdy.R0;  // rough: use R0 as reference
    }
    const double pn = std::max(0.0, std::min(1.0, psin));
    // F^2 = F0^2 + 2*dF*(1 - psin^alpha_f); matches GS solver derivation.
    const double F2 = cfg.F0*cfg.F0 + 2.0*cfg.delta_F*(1.0 - std::pow(pn, cfg.alpha_f));
    return std::sqrt(std::max(0.0, F2)) / cfg.bdy.R0;  // ~= B_toroidal at R0
}

// Pressure
static double pressure_at(double psin, const GsConfig& cfg)
{
    if(cfg.ptype == ProfileType::SOLOVEV){
        // For Solov'ev: p ~ -Cp * psi (psi > 0 inside, Cp < 0 -> p > 0)
        return std::fabs(cfg.Cp) * psin * 0.1;  // Cp>0, psi>0 -> p>0
    }
    // p(psi_n)=p0*psi_n^alpha_p — max at axis, zero at boundary.
    return cfg.p0 * std::pow(std::max(0.0, psin), cfg.alpha_p);
}

// write_psi_dat
void write_psi_dat(const GsGrid& g, const GsConfig& cfg, const std::string& fname)
{
    std::ofstream f(fname);
    f << std::scientific << std::setprecision(8);
    f << "# GS equilibrium: " << cfg.name << "\n";
    f << "# R0=" << cfg.bdy.R0 << "  a=" << cfg.bdy.a
      << "  kappa=" << cfg.bdy.kappa << "  delta=" << cfg.bdy.delta << "\n";
    f << "# psi_axis=" << g.psi_axis
      << "  axis_R=" << g.R[g.iR_ax] << "  axis_Z=" << g.Z[g.iZ_ax] << "\n";
    f << "# Columns: R  Z  psi  psi_n  Bpol  Btor  p\n";
    for(int iR = 0; iR < g.NR; ++iR){
        for(int iZ = 0; iZ < g.NZ; ++iZ){
            if(!g.mask[g.idx(iR,iZ)]) continue;
            const double psi  = g.psi[g.idx(iR,iZ)];
            const double psin = g.psin(iR,iZ);
            f << g.R[iR] << "  " << g.Z[iZ] << "  "
              << psi     << "  " << psin     << "  "
              << Bpol_at(g,iR,iZ) << "  "
              << Btor_at(psin,cfg) << "  "
              << pressure_at(psin,cfg) << "\n";
        }
        f << "\n";   // blank line between R-columns (gnuplot pm3d format)
    }
}

// write_vtk
void write_vtk(const GsGrid& g, const GsConfig& cfg, const std::string& fname)
{
    std::ofstream f(fname);
    f << std::scientific << std::setprecision(6);
    f << "# vtk DataFile Version 3.0\n";
    f << "GS equilibrium: " << cfg.name << "\n";
    f << "ASCII\n";
    f << "DATASET RECTILINEAR_GRID\n";
    f << "DIMENSIONS " << g.NR << " " << g.NZ << " 1\n";
    f << "X_COORDINATES " << g.NR << " double\n";
    for(int iR=0;iR<g.NR;iR++) f << g.R[iR] << " ";
    f << "\n";
    f << "Y_COORDINATES " << g.NZ << " double\n";
    for(int iZ=0;iZ<g.NZ;iZ++) f << g.Z[iZ] << " ";
    f << "\n";
    f << "Z_COORDINATES 1 double\n0\n";
    const int Ncells = (g.NR-1)*(g.NZ-1);
    f << "CELL_DATA " << Ncells << "\n";

    // Helper lambda; writes scalar field averaged over cell corners
    auto write_scalar=[&](const std::string& name, auto fn){
        f << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
        for(int iZ=0;iZ<g.NZ-1;iZ++) for(int iR=0;iR<g.NR-1;iR++)
            f << fn(iR,iZ) << "\n";
    };

    write_scalar("psi",[&](int iR,int iZ){
        return g.psi[g.idx(iR,iZ)]; });
    write_scalar("psi_n",[&](int iR,int iZ){
        return g.psin(iR,iZ); });
    write_scalar("Bpol",[&](int iR,int iZ){
        return Bpol_at(g,iR,iZ); });
    write_scalar("pressure",[&](int iR,int iZ){
        return pressure_at(g.psin(iR,iZ),cfg); });
    write_scalar("mask",[&](int iR,int iZ){
        return g.mask[g.idx(iR,iZ)] ? 1.0 : 0.0; });
}

// write_diag_dat
void write_diag_dat(const GsGrid& g, const GsConfig& cfg, const std::string& fname)
{
    std::ofstream f(fname);
    f << std::scientific << std::setprecision(6);
    f << "# GS equilibrium diagnostics: " << cfg.name << "\n";
    f << "# Geometry\n";
    f << "R0       = " << cfg.bdy.R0    << "  [m]\n";
    f << "a        = " << cfg.bdy.a     << "  [m]\n";
    f << "kappa    = " << cfg.bdy.kappa << "\n";
    f << "delta    = " << cfg.bdy.delta << "\n";
    f << "# Axis\n";
    f << "psi_axis = " << g.psi_axis    << "  [Wb]\n";
    f << "R_axis   = " << g.R[g.iR_ax] << "  [m]\n";
    f << "Z_axis   = " << g.Z[g.iZ_ax] << "  [m]\n";
    f << "# Plasma parameters\n";
    f << "I_plasma = " << g.I_plasma    << "  [A]\n";
    f << "beta_tot = " << g.beta_tot    << "\n";
    f << "beta_pol = " << g.beta_pol    << "\n";
    f << "q_axis   = " << g.q_axis      << "\n";
    f << "q_95     = " << g.q_95        << "\n";
}