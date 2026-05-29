/*convergence3d.cpp
   Alfvén wave convergence test for the 3-D MHD solver.
 The circularly polarised Alfvén wave has an exact nonlinear solution.
 At t = 1 (one full Alfvén crossing, exactly one spatial period),
 the wave returns to its initial position, so the exact solution equals
 the initial condition and the L2 error is:
   err_vy  = ||vy_numerical(t=1) − vy_initial||₂
   err_By  = ||By_numerical(t=1) − By_initial||₂
 where vy_exact(x) = A sin(2πx) and By_exact(x) = −A sin(2πx).
   N : number of cells per dimension (must be ≥ 4).
       Typical values: 16, 32, 64, 128.
 Output (one line):
   N  L2_vy  L2_By  L2_vz  L2_Bz  L2_rho  L2_p
 Run the Python validation script to automate multiple N and fit the
 convergence order.
 Compile:   g++ -O3 -std=c++17 -o convergence3d convergence3d.cpp \
       mhd3d_physics.cpp mhd3d_solver.cpp mhd3d_init.cpp mhd3d_io.cpp
*/

#include "mhd3d.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <stdexcept>

extern double GAMMA;

int main(int argc, char* argv[])
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " N\n";
        return 1;
    }
    const int N = std::stoi(argv[1]);
    if (N < 4) { std::cerr << "N must be >= 4\n"; return 1; }

    // Setup
    GAMMA = 5.0 / 3.0;
    const double L = 1.0;                  // domain [0,1]
    const double dx = L/N, dy = L/N, dz = L/N;
    const double CFL   = 0.3;
    const double t_end = 1.0;             // one full Alfvén crossing: exact solution = initial condition

    // Exact solution parameters (must match mhd3d_init.cpp)
    const double A   = 0.1;
    const double pi  = 3.14159265358979323846;
    // t_end = 1.0: one Alfvén crossing (vA=1), wave returns exactly to IC.

    // Allocate and initialise
    Grid3D U(N,N,N);

    init_alfven_wave_3d(U, N, N, N, dx, dy, dz);
    apply_bc_periodic(U, N, N, N);
    ct_alloc(N, N, N);
    ct_init_faces(U, N, N, N);

    // Time loop
    double t = 0.0; int step = 0;
    while (t < t_end - 1.0e-12)
    {
        double Sx=0, Sy=0, Sz=0;
        for (int i=2;i<=N+1;i++)
        for (int j=2;j<=N+1;j++)
        for (int k=2;k<=N+1;k++){
            Sx=std::max(Sx,maxSpeed_x(U(i,j,k)));
            Sy=std::max(Sy,maxSpeed_y(U(i,j,k)));
            Sz=std::max(Sz,maxSpeed_z(U(i,j,k)));
        }
        if(Sx<1e-14) Sx=1e-14;
        if(Sy<1e-14) Sy=1e-14;
        if(Sz<1e-14) Sz=1e-14;
        double dt = CFL * std::min({dx/Sx, dy/Sy, dz/Sz});
        dt = std::min(dt, t_end - t);
        if (dt <= 0.0) break;
        // CH_GLM removed; CT replaces GLM; no wave-speed update needed
        advance_strang3d(U, N, N, N, dx, dy, dz, dt, step);
        t += dt; step++;
    }

    // Compute L2 errors against exact solution (= initial condition)
    // Exact solution at t=t_end: wave phase advances by 2*pi*vA*t_end.
    double sum_vy=0, sum_By=0, sum_vz=0, sum_Bz=0, sum_rho=0, sum_p=0;
    double abs_vy=0, abs_By=0, abs_vz=0, abs_Bz=0;
    double inf_vy=0, inf_By=0, inf_vz=0, inf_Bz=0;
    const long long Ncells = (long long)N*N*N;

    const double vA = 1.0;  // Alfven speed = Bx/sqrt(rho) = 1/1 = 1
    for (int i=2;i<=N+1;i++){
        const double x = (i-2+0.5)*dx;
        const double phase_t = 2.0*pi*(x - vA*t);   // phase-shifted exact solution
        const double vy_ex  =  A*std::sin(phase_t);
        const double vz_ex  =  A*std::cos(phase_t);
        const double By_ex  = -A*std::sin(phase_t);
        const double Bz_ex  = -A*std::cos(phase_t);

        for (int j=2;j<=N+1;j++)
        for (int k=2;k<=N+1;k++){
            const State W = cons2prim(U(i,j,k));
            const double evy=std::fabs(W[iMY]-vy_ex);
            const double eBy=std::fabs(W[iBY]-By_ex);
            const double evz=std::fabs(W[iMZ]-vz_ex);
            const double eBz=std::fabs(W[iBZ]-Bz_ex);
            sum_vy  += evy*evy; abs_vy  += evy; inf_vy  = std::max(inf_vy, evy);
            sum_By  += eBy*eBy; abs_By  += eBy; inf_By  = std::max(inf_By, eBy);
            sum_vz  += evz*evz; abs_vz  += evz; inf_vz  = std::max(inf_vz, evz);
            sum_Bz  += eBz*eBz; abs_Bz  += eBz; inf_Bz  = std::max(inf_Bz, eBz);
            sum_rho += std::pow(W[iRHO]-1.0,2);
            sum_p   += std::pow(W[iEN] -0.1,2);
        }
    }

    const double fac = 1.0/Ncells;
    // L2
    const double L2_vy=std::sqrt(sum_vy*fac), L2_By=std::sqrt(sum_By*fac);
    const double L2_vz=std::sqrt(sum_vz*fac), L2_Bz=std::sqrt(sum_Bz*fac);
    // L1
    const double L1_vy=abs_vy*fac, L1_By=abs_By*fac;
    const double L1_vz=abs_vz*fac, L1_Bz=abs_Bz*fac;
    // Linf (already max, no scaling needed)
    const double Li_vy=inf_vy, Li_By=inf_By;
    const double Li_vz=inf_vz, Li_Bz=inf_Bz;

    std::cout << std::scientific << std::setprecision(6);
    // Output format: N  L1_vy L2_vy Linf_vy  L1_By L2_By Linf_By  L1_vz ...
    std::cout << N << "  "
              << L1_vy << "  " << L2_vy << "  " << Li_vy << "  "
              << L1_By << "  " << L2_By << "  " << Li_By << "  "
              << L1_vz << "  " << L2_vz << "  " << Li_vz << "  "
              << L1_Bz << "  " << L2_Bz << "  " << Li_Bz << "\n";
    return 0;
}