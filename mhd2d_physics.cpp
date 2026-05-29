/*mhd2d_physics.cpp
Primitive <-> conserved conversions, physical flux functions, and fast magnetosonic wave speed estimates for the CFL condition.
 The GLM modified flux functions follow as:
   In the x-flux:  F[Bx]  = psi,        F[psi] = ch^2 * Bx
   In the y-flux:  G[By]  = psi,        G[psi] = ch^2 * By

   Units/conventions: mu_0 = 1, magnetic energy density = B^2/2.
   This is identical to the convention in mhd_practical5_ex4.cpp. (from Michaelmas term)
*/

#include "mhd2d.hpp"
#include <algorithm>
#include <iostream>

double GAMMA  = 5.0 / 3.0;
double CH_GLM = 0.0;

// Primitive -> Conserved
//  W = { rho, vx, vy, vz, p, Bx, By, Bz, psi }
//  U = { rho, rho*vx, rho*vy, rho*vz, E, Bx, By, Bz, psi }
//  E = p/(gamma-1) + 0.5*rho*v^2 + 0.5*B^2
State prim2cons(const State& W)
{
    const double rho = W[iRHO];
    const double vx  = W[iMX],  vy = W[iMY],  vz = W[iMZ];
    const double p   = W[iEN];
    const double Bx  = W[iBX],  By = W[iBY],  Bz = W[iBZ];
    const double psi = W[iPSI];

    const double B2 = Bx*Bx + By*By + Bz*Bz;
    const double v2 = vx*vx + vy*vy + vz*vz;
    const double E  = p / (GAMMA - 1.0) + 0.5*rho*v2 + 0.5*B2;

    return { rho, rho*vx, rho*vy, rho*vz, E, Bx, By, Bz, psi };
}

// Conserved -> Primitive
State cons2prim(const State& U)
{
    // Density floor to prevent division by 0
    const double rho = std::max(U[iRHO], 1.0e-12);

    const double vx  = U[iMX] / rho;
    const double vy  = U[iMY] / rho;
    const double vz  = U[iMZ] / rho;
    const double Bx  = U[iBX],  By = U[iBY],  Bz = U[iBZ];
    const double psi = U[iPSI];

    const double B2 = Bx*Bx + By*By + Bz*Bz;
    const double v2 = vx*vx + vy*vy + vz*vz;
    double p = (GAMMA - 1.0) * (U[iEN] - 0.5*rho*v2 - 0.5*B2);

    // Pressure floor: numerical errors near strong shocks can drive p slightly negative
    if (p < 0.0) p = 1.0e-10;

    return { rho, vx, vy, vz, p, Bx, By, Bz, psi };
}

// Physical flux in x-direction (GLM-modified)
//  F[rho]  = rho*vx
//  F[mx]   = rho*vx^2 + p_tot - Bx^2
//  F[my]   = rho*vx*vy - Bx*By
//  F[mz]   = rho*vx*vz - Bx*Bz
//  F[E]    = (E + p_tot)*vx - Bx*(v.B)
//  F[Bx]   = psi                    <- GLM: replaces the standard 0
//  F[By]   = By*vx - Bx*vy          <- standard induction (transverse)
//  F[Bz]   = Bz*vx - Bx*vz          <- standard induction (transverse)
//  F[psi]  = ch^2 * Bx              <- GLM: propagates div-B errors at speed ch

State physFlux_x(const State& U)
{
    const double rho  = U[iRHO];
    const double vx   = U[iMX] / rho;
    const double vy   = U[iMY] / rho;
    const double vz   = U[iMZ] / rho;
    const double Bx   = U[iBX],  By = U[iBY],  Bz = U[iBZ];
    const double psi  = U[iPSI];

    const double B2   = Bx*Bx + By*By + Bz*Bz;
    const double v2   = vx*vx + vy*vy + vz*vz;
    const double p    = (GAMMA - 1.0) * (U[iEN] - 0.5*rho*v2 - 0.5*B2);
    const double ptot = p + 0.5*B2;            // total (thermal + magnetic) pressure
    const double BdV  = Bx*vx + By*vy + Bz*vz;

    State F;
    F[iRHO] = rho * vx;
    F[iMX]  = rho*vx*vx + ptot - Bx*Bx;
    F[iMY]  = rho*vx*vy         - Bx*By;
    F[iMZ]  = rho*vx*vz         - Bx*Bz;
    F[iEN]  = (U[iEN] + ptot)*vx - Bx*BdV;
    F[iBX]  = psi;                             // GLM
    F[iBY]  = By*vx - Bx*vy;
    F[iBZ]  = Bz*vx - Bx*vz;
    F[iPSI] = CH_GLM * CH_GLM * Bx;            // GLM
    return F;
}

// Physical flux in y-direction (GLM-modified)
//  G[rho]  = rho*vy
//  G[mx]   = rho*vy*vx - By*Bx       <- standard induction (transverse)
//  G[my]   = rho*vy^2 + p_tot - By^2
//  G[mz]   = rho*vy*vz - By*Bz
//  G[E]    = (E + p_tot)*vy - By*(v.B)
//  G[Bx]   = Bx*vy - By*vx           <- standard induction (transverse)
//  G[By]   = psi                     <- GLM
//  G[Bz]   = Bz*vy - By*vz           <- standard induction (transverse)
//  G[psi]  = ch^2 * By               <- GLM

State physFlux_y(const State& U)
{
    const double rho  = U[iRHO];
    const double vx   = U[iMX] / rho;
    const double vy   = U[iMY] / rho;
    const double vz   = U[iMZ] / rho;
    const double Bx   = U[iBX],  By = U[iBY],  Bz = U[iBZ];
    const double psi  = U[iPSI];

    const double B2   = Bx*Bx + By*By + Bz*Bz;
    const double v2   = vx*vx + vy*vy + vz*vz;
    const double p    = (GAMMA - 1.0) * (U[iEN] - 0.5*rho*v2 - 0.5*B2);
    const double ptot = p + 0.5*B2;
    const double BdV  = Bx*vx + By*vy + Bz*vz;

    State G;
    G[iRHO] = rho * vy;
    G[iMX]  = rho*vy*vx - By*Bx;
    G[iMY]  = rho*vy*vy + ptot - By*By;
    G[iMZ]  = rho*vy*vz         - By*Bz;
    G[iEN]  = (U[iEN] + ptot)*vy - By*BdV;
    G[iBX]  = Bx*vy - By*vx;                   // transverse induction
    G[iBY]  = psi;                             // GLM
    G[iBZ]  = Bz*vy - By*vz;                   // transverse induction
    G[iPSI] = CH_GLM * CH_GLM * By;            // GLM
    return G;
}

// Maximum signal speed in x: |vx| + c_{f,x}
// c_{f,x}^2 = 0.5*(a^2 + vA^2) + 0.5*sqrt( (a^2+vA^2)^2 - 4*a^2*vAx^2 )
// where a^2 = gamma*p/rho (sound speed squared),
//       vA^2 = B^2/rho    (total Alfven speed squared),
//       vAx^2 = Bx^2/rho  (x-direction Alfven speed squared).
double maxSpeed_x(const State& U)
{
    const double rho  = std::max(U[iRHO], 1.0e-12);
    const double vx   = U[iMX] / rho;
    const double Bx   = U[iBX],  By = U[iBY],  Bz = U[iBZ];
    const double B2   = Bx*Bx + By*By + Bz*Bz;
    const double v2   = (U[iMX]*U[iMX] + U[iMY]*U[iMY] + U[iMZ]*U[iMZ]) / (rho*rho);
    const double p    = std::max((GAMMA-1.0)*(U[iEN] - 0.5*rho*v2 - 0.5*B2), 1.0e-12);

    const double a2   = GAMMA * p / rho;
    const double vA2  = B2 / rho;
    const double vAx2 = Bx*Bx / rho;
    const double disc = std::max(0.0, (a2+vA2)*(a2+vA2) - 4.0*a2*vAx2);
    const double cf   = std::sqrt(0.5*(a2+vA2) + 0.5*std::sqrt(disc));

    return std::fabs(vx) + cf;
}

// Maximum signal speed in y: |vy| + c_{f,y}
double maxSpeed_y(const State& U)
{
    const double rho  = std::max(U[iRHO], 1.0e-12);
    const double vy   = U[iMY] / rho;
    const double Bx   = U[iBX],  By = U[iBY],  Bz = U[iBZ];
    const double B2   = Bx*Bx + By*By + Bz*Bz;
    const double v2   = (U[iMX]*U[iMX] + U[iMY]*U[iMY] + U[iMZ]*U[iMZ]) / (rho*rho);
    const double p    = std::max((GAMMA-1.0)*(U[iEN] - 0.5*rho*v2 - 0.5*B2), 1.0e-12);

    const double a2   = GAMMA * p / rho;
    const double vA2  = B2 / rho;
    const double vAy2 = By*By / rho;
    const double disc = std::max(0.0, (a2+vA2)*(a2+vA2) - 4.0*a2*vAy2);
    const double cf   = std::sqrt(0.5*(a2+vA2) + 0.5*std::sqrt(disc));

    return std::fabs(vy) + cf;
}
