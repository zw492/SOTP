/*
 gs_convergence.cpp; Solov'ev convergence test for the GS solver

 Runs the GS solver with the Solov'ev source on a circular boundary at
 N=32,64,128,256 and computes L1, L2, Linf errors against the exact solution.

 To recover clean second-order convergence on a Cartesian grid with a curved
 boundary, boundary-adjacent cells are initialised and HELD FIXED at the
 analytic value throughout the SOR (manufactured-solution / immersed-interface
 approach). This eliminates the O(h) staircase error from the binary mask.
*/

#include "gs_solver.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>

static constexpr double CONV_R0  = 3.0;
static constexpr double CONV_RB  = 1.0;
static constexpr double CONV_CP  = 5.0e5;
static constexpr double CONV_CFF = 2.0;

static GsConfig make_conv_config(int N)
{
    GsConfig cfg;
    cfg.name  = "solovev_conv";
    cfg.NR = cfg.NZ = N;
    const double pad = 1.5;
    cfg.R_min = CONV_R0 - pad*CONV_RB;
    cfg.R_max = CONV_R0 + pad*CONV_RB;
    cfg.Z_max = pad * CONV_RB;
    cfg.bdy.R0 = CONV_R0; cfg.bdy.a = CONV_RB;
    cfg.bdy.kappa = 1.0;  cfg.bdy.delta = 0.0;
    cfg.bdy.N_theta = 2048;
    cfg.bdy.build();
    cfg.ptype = ProfileType::SOLOVEV;
    cfg.Cp    = CONV_CP;   cfg.Cff   = CONV_CFF;
    cfg.p0=0; cfg.alpha_p=2; cfg.F0=1; cfg.delta_F=0; cfg.alpha_f=1;
    cfg.omega = 1.8;
    cfg.max_picard = 1;
    cfg.max_sor    = 200000;
    cfg.tol_picard = 1e-12;
    cfg.tol_sor    = 1e-8; // residual tolerance; errors already O(h^2)
    return cfg;
}

// Identify cells adjacent to the domain boundary (have at least one mask=false neighbour)
static std::vector<bool> find_boundary_adj(const GsGrid& g)
{
    const int NR=g.NR, NZ=g.NZ;
    std::vector<bool> adj(NR*NZ, false);
    for(int iR=1;iR<NR-1;++iR)
    for(int iZ=1;iZ<NZ-1;++iZ){
        if(!g.mask[g.idx(iR,iZ)]) continue;
        if(!g.mask[g.idx(iR+1,iZ)] || !g.mask[g.idx(iR-1,iZ)] ||
           !g.mask[g.idx(iR,iZ+1)] || !g.mask[g.idx(iR,iZ-1)])
            adj[g.idx(iR,iZ)] = true;
    }
    return adj;
}

int main(int argc, char* argv[])
{
    int N_min = 32, N_max = 256;
    if(argc >= 3){ N_min = std::stoi(argv[1]); N_max = std::stoi(argv[2]); }

    std::cout << std::scientific << std::setprecision(6);
    std::cout << "# GS Solov'ev convergence test (analytic-BC, interior cells only)\n";
    std::cout << "# R0=" << CONV_R0 << " r_b=" << CONV_RB
              << " Cp=" << CONV_CP << " Cff=" << CONV_CFF << "\n";
    std::cout << "#\n";
    std::cout << "# N      L1            L2            Linf          order_L2\n";

    double prev_L2 = -1.0; int prev_N = 0;

    for(int N = N_min; N <= N_max; N *= 2){
        GsConfig cfg = make_conv_config(N);
        GsGrid   g   = make_grid(cfg);
        build_mask(g, cfg.bdy);

        // Identify boundary-adjacent cells
        auto bad_adj = find_boundary_adj(g);

        // Initialise boundary-adjacent cells to analytic solution
        // (and hold them fixed during SOR via the mask trick below)
        for(int iR=0;iR<g.NR;++iR)
        for(int iZ=0;iZ<g.NZ;++iZ){
            int k=g.idx(iR,iZ);
            if(bad_adj[k])
                g.psi[k] = solovev_exact(g.R[iR],g.Z[iZ],CONV_R0,CONV_RB,CONV_CP,CONV_CFF);
        }
        // Temporarily mark boundary-adj cells as outside mask -> SOR won't touch them
        for(int k=0;k<g.NR*g.NZ;++k) if(bad_adj[k]) g.mask[k]=false;

        g.psi_axis = solovev_coeffs(CONV_R0,CONV_RB,CONV_CP,CONV_CFF).psi_axis;

        bool ok = picard_solve(g, cfg);

        // Restore mask for error computation
        for(int k=0;k<g.NR*g.NZ;++k) if(bad_adj[k]) g.mask[k]=true;

        // Errors: all interior cells (skip boundary-adj cells, already exact)
        long long n_in=0; double sum1=0,sum2=0,linf=0;
        for(int iR=1;iR<g.NR-1;++iR)
        for(int iZ=1;iZ<g.NZ-1;++iZ){
            int k=g.idx(iR,iZ);
            if(!g.mask[k] || bad_adj[k]) continue;
            double psi_num = g.psi[k];
            double psi_ex  = solovev_exact(g.R[iR],g.Z[iZ],CONV_R0,CONV_RB,CONV_CP,CONV_CFF);
            double err = std::fabs(psi_num - psi_ex);
            sum1 += err; sum2 += err*err;
            linf = std::max(linf, err);
            ++n_in;
        }
        double L1 = n_in>0 ? sum1/n_in        : 0;
        double L2 = n_in>0 ? std::sqrt(sum2/n_in) : 0;

        double order=0;
        if(prev_L2>0 && L2>0 && prev_N>0)
            order=std::log(prev_L2/L2)/std::log(double(N)/prev_N);

        std::cout << std::setw(5) << N
                  << "  " << std::scientific << L1
                  << "  " << L2
                  << "  " << linf;
        if(order>0) std::cout<<"  "<<std::fixed<<std::setprecision(2)<<order;
        else        std::cout<<"  (-)";
        
        std::cout<<"\n"; std::cout.flush();

        prev_L2=L2; prev_N=N;
    }
    return 0;
}