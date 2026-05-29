/*
 gs_main.cpp; Main driver for the Grad-Shafranov equilibrium solver

 Usage:
   ./gs_main solovev_circular          Solov'ev validation case 
   ./gs_main ITER                      ITER baseline 
   ./gs_main ST40                      ST40 
   ./gs_main shape_sweep k25_d05       kappa=2.5, delta=0.5 shape demo 
   ./gs_main all                       run all configurations

 Outputs per run:
   <name>_psi.dat    psi field (R Z psi psi_n Bpol Btor p)
   <name>_diag.dat   scalar diagnostics
   <name>_psi.vtk    VTK file for ParaView

 Compile:  g++ -O3 -std=c++17 -o gs_main gs_main.cpp gs_solver.cpp gs_solovev.cpp \
        gs_init.cpp gs_diagnostics.cpp gs_io.cpp
*/

#include "gs_solver.hpp"
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cmath>

static void run_case(const GsConfig& cfg)
{
    std::cout << "\n== " << cfg.name << " ==\n";
    std::cout << "  Grid: " << cfg.NR << "x" << cfg.NZ
              << "  R=[" << cfg.R_min << "," << cfg.R_max << "]"
              << "  Z=[-" << cfg.Z_max << "," << cfg.Z_max << "]  [m]\n";
    std::cout << "  Boundary: R0=" << cfg.bdy.R0
              << " a=" << cfg.bdy.a
              << " kappa=" << cfg.bdy.kappa
              << " delta=" << cfg.bdy.delta << "\n";
    std::cout << "  Profile: "
              << (cfg.ptype == ProfileType::SOLOVEV ? "Solov'ev (linear)" : "Power-law") << "\n";

    // Build grid and mask
    GsGrid g = make_grid(cfg);
    build_mask(g, cfg.bdy);

    // Initial guess: psi = 0 everywhere; psi_axis seed = 1
    g.psi_axis = 1.0;

    // Solve
    const bool ok = picard_solve(g, cfg);
    find_axis(g);
    compute_diagnostics(g, cfg);

    // Report
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "  Picard: " << (ok ? "converged [OK]" : "NOT converged [FAIL]") << "\n";
    std::cout << "  psi_axis = " << g.psi_axis << " Wb"
              << "  axis at (R,Z) = (" << g.R[g.iR_ax] << ", " << g.Z[g.iZ_ax] << ") m\n";
    std::cout << "  beta_tot  = " << g.beta_tot
              << "   beta_pol = " << g.beta_pol << "\n";
    std::cout << "  q_axis = " << g.q_axis
              << "   q_95  = " << g.q_95 << "\n";
    std::cout << "  I_p    = " << g.I_plasma << " A\n";

    // Write output files
    const std::string base = cfg.name;
    write_psi_dat (g, cfg, base + "_psi.dat");
    write_vtk     (g, cfg, base + "_psi.vtk");
    write_diag_dat(g, cfg, base + "_diag.dat");
    std::cout << "  Wrote: " << base << "_psi.dat, "
              << base << "_psi.vtk, " << base << "_diag.dat\n";
}

int main(int argc, char* argv[])
{
    std::string test = (argc > 1) ? argv[1] : "all";

    std::cout << "===\n";
    std::cout << " Grad-Shafranov Equilibrium Solver\n";
    std::cout << " Fixed-boundary | SOR + Picard | Miller shape\n";
    std::cout << "===\n";

    if(test == "solovev_circular" || test == "all")
        run_case(config_solovev_circular(128));

    if(test == "ITER" || test == "all")
        run_case(config_iter(256));

    if(test == "ST40" || test == "all")
        run_case(config_st40(256));

    // Shape sweep: fixed R0=3, a=1; vary kappa and delta 
    if(test == "shape_sweep" || test == "all"){
        // Four representative shapes showing the effect of kappa and delta
        for(auto [kap, del] : std::vector<std::pair<double,double>>{
                {1.0, 0.00},   // circular
                {1.7, 0.33},   // ITER
                {2.5, 0.50},   // ST40
                {3.0, 0.70}})  // highly elongated/triangular
        {
            run_case(config_shape_sweep(kap, del, 128));
        }
    }

    if(test == "shape_sweep_k25_d05")
        run_case(config_shape_sweep(2.5, 0.5, 128));

    return 0;
}