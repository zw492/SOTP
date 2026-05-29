/*
mhd2d_init.cpp
*/

#include "mhd2d.hpp"
#include <cmath>

// 1. Orszag-Tang vortex
// Domain: [0,1] x [0,1], periodic.
// Primitive variables (in terms of the parameter B0 = 1/sqrt(4*pi)):
//   rho = 25 / (36*pi)
//   p   =  5 / (12*pi)
//   vx  = -sin(2*pi*y)
//   vy  =  sin(2*pi*x)
//   vz  = 0
//   Bx  = -B0 * sin(2*pi*y)
//   By  =  B0 * sin(4*pi*x)  <- period 1/2 in x, producing the 2:1 helicity ratio
//   Bz  = 0
//   psi = 0
// Physical significance:
//   The density and pressure values set the plasma beta such that the initial
//   sound speed and Alfven speed are both of order 1, producing a rich
//   interaction between the two velocity/magnetic field vortices.
//   The 2:1 ratio of By-to-Bx wave-numbers is the defining feature of the
//   Orszag-Tang problem; it produces a complex pattern of current sheets,
//   shocks, and reconnection events that thoroughly exercises all MHD waves.
void init_orszag_tang(Grid& U, int Nx, int Ny, double dx, double dy)
{
    const double pi    = 3.14159265358979323846;
    const double B0    = 1.0 / std::sqrt(4.0 * pi);  
    const double rho0  = 25.0 / (36.0 * pi);
    const double p0    =  5.0 / (12.0 * pi);

    for (int i = 2; i <= Nx+1; ++i) {
        for (int j = 2; j <= Ny+1; ++j) {

            const double x = (i - 2 + 0.5) * dx;
            const double y = (j - 2 + 0.5) * dy;

            State W;
            W[iRHO] = rho0;
            W[iMX]  = -std::sin(2.0*pi*y);
            W[iMY]  =  std::sin(2.0*pi*x);
            W[iMZ]  = 0.0;
            W[iEN]  = p0;
            W[iBX]  = -B0 * std::sin(2.0*pi*y);
            W[iBY]  =  B0 * std::sin(4.0*pi*x);
            W[iBZ]  = 0.0;
            W[iPSI] = 0.0;

            U[i][j] = prim2cons(W);
        }
    }
}

// 2. MHD rotor
// Domain: [0,1] x [0,1], periodic.
// A dense, rapidly rotating cylinder (radius r0 = 0.1) embedded in a uniform
// ambient magnetic field Bx = 5/sqrt(4*pi).  The rotation winds up the field,
// launching a sequence of fast and Alfven waves that test the code's ability
// to handle large magnetic torques and rapid density contrasts.
// Setup following Balsara & Spicer (1999) and Toth (2000):
//   r  = sqrt((x-0.5)^2 + (y-0.5)^2)
//   r0 = 0.1    (rotor edge)
//   r1 = 0.115  (taper outer edge; smooth transition to avoid sharp ICs)
//   Inside  (r <= r0):
//     rho = 10,  v_phi = v0 = 2  (rigid-body rotation)
//     vx = -v0*(y-0.5)/r0,  vy = v0*(x-0.5)/r0
//   Taper   (r0 < r < r1):
//     f = (r1-r)/(r1-r0)   <- tapers linearly from 1 to 0
//     rho = 1 + 9*f
//     vx = -f*v0*(y-0.5)/r0,  vy = f*v0*(x-0.5)/r0
//   Outside (r >= r1):
//     rho = 1,  vx = vy = 0
//   Everywhere: p = 1,  vz = 0,  Bx = 5/sqrt(4*pi),  By = Bz = 0,  psi = 0
void init_mhd_rotor(Grid& U, int Nx, int Ny, double dx, double dy)
{   const double pi    = 3.14159265358979323846;
    const double Bx0 = 5.0 / std::sqrt(4.0 * pi);   
    const double p0  = 1.0;
    const double v0  = 2.0;     
    const double r0  = 0.1;     
    const double r1  = 0.115;   

    for (int i = 2; i <= Nx+1; ++i) {
        for (int j = 2; j <= Ny+1; ++j) {
            const double x  = (i - 2 + 0.5) * dx;
            const double y  = (j - 2 + 0.5) * dy;
            const double cx = x - 0.5;   
            const double cy = y - 0.5;
            const double r  = std::sqrt(cx*cx + cy*cy);

            double rho, vx, vy;

            if (r <= r0) {
                // Dense rotor: rigid body rotation
                rho = 10.0;
                vx  = -v0 * cy / r0;
                vy  =  v0 * cx / r0;
            } else if (r < r1) {
                // Linear taper: interpolate density and velocity
                const double f = (r1 - r) / (r1 - r0);
                rho = 1.0 + 9.0 * f;
                vx  = -f * v0 * cy / r0;
                vy  =  f * v0 * cx / r0;
            } else {
                // Ambient: stationary background
                rho = 1.0;
                vx  = 0.0;
                vy  = 0.0;
            }

            State W;
            W[iRHO] = rho;
            W[iMX]  = vx;
            W[iMY]  = vy;
            W[iMZ]  = 0.0;
            W[iEN]  = p0;
            W[iBX]  = Bx0;
            W[iBY]  = 0.0;
            W[iBZ]  = 0.0;
            W[iPSI] = 0.0;

            U[i][j] = prim2cons(W);
        }
    }
}
