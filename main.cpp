/*
 main.cpp; Driver for the 2-D ideal MHD solver
 Both test cases use the unit square [0,1]x[0,1] with periodic BCs.
 Scheme summary:
   MUSCL-Hancock (SLIC) finite-volume, minmod limiter, primitive reconstruction
   FORCE numerical flux (average of Lax-Friedrichs and Richtmyer)
   Strang dimensional splitting (alternating XYX / YXY each step)
 CFL condition (2-D Strang splitting):
   The Strang substeps each advance by at most dt/2 (for the half-sweeps),
   but the full-sweep substep advances by dt.  The stable condition for
   each 1-D sweep is:
       dt <= CFL * dz / S_max_z    for z in {x, y}
   Taking the minimum over both directions gives the global dt.
 Output:
   Snapshots are written to  <prefix>_NNNN.dat  at regular time intervals.
   The final state is always written.
*/

#include "mhd2d.hpp"
#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <stdexcept>

// Helpers
// Zero padded integer filename, e.g. snap_0042.dat
static std::string snapname(const std::string& prefix, int n)
{
    std::ostringstream ss;
    ss << prefix << "_" << std::setw(4) << std::setfill('0') << n << ".dat";
    return ss.str();
}

int main(int argc, char* argv[])
{
    // Select test case
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " ot|rotor\n";
        return 1;
    }
    const std::string test = argv[1];
    if (test != "ot" && test != "rotor") {
        std::cerr << "Unknown test case '" << test
                  << "'.  Choose 'ot' or 'rotor'.\n";
        return 1;
    }

    // Physical parameters
    // Allow override via environment variable for benchmark convention tests
    const char* g_env = std::getenv("MHD2D_GAMMA");
    GAMMA = g_env ? std::atof(g_env) : 5.0/3.0;
    const int Nx = 256;
    const int Ny = 256;

    const double Lx = 1.0, Ly = 1.0;
    const double dx = Lx / Nx;
    const double dy = Ly / Ny;

    double t_end;
    if (test == "ot") {
        // Orszag-Tang
        t_end = 0.5;
    } else {
        // MHD rotor
        t_end = 0.15;
    }

    // The theoretical 2-D Courant limit for FORCE/SLIC is 0.5 per sweep; using 0.4 gives a comfortable safety margin.
    const double CFL = 0.4;
    const int n_out = 10;
    const double dt_out = t_end / n_out;

    // Allocate grid  (Nx+4) x (Ny+4)  including 2 ghost layers each side
    Grid U(Nx+4, std::vector<State>(Ny+4));


    if (test == "ot") {
        std::cout << "Orszag-Tang vortex: Nx=" << Nx << " Ny=" << Ny
                  << "  t_end=" << t_end << "\n";
        init_orszag_tang(U, Nx, Ny, dx, dy);
    } else {
        std::cout << "MHD rotor:          Nx=" << Nx << " Ny=" << Ny
                  << "  t_end=" << t_end << "\n";
        init_mhd_rotor(U, Nx, Ny, dx, dy);
    }

    // Fill ghost cells with periodic data before the first output
    apply_bc_periodic(U, Nx, Ny);


    write_output(U, Nx, Ny, dx, dy, 0.0, snapname(test, 0));
    std::cout << "  Snapshot 0  t = 0.0\n";

    // Time integration
    double t           = 0.0;
    int    step        = 0;
    int    snap_count  = 1;
    double t_next_out  = dt_out;

    while (t < t_end - 1.0e-14)
    {
        // CFL: compute maximum signal speeds over all physical cells
        double Smax_x = 0.0, Smax_y = 0.0;
        for (int i = 2; i <= Nx+1; ++i) {
            for (int j = 2; j <= Ny+1; ++j) {
                Smax_x = std::max(Smax_x, maxSpeed_x(U[i][j]));
                Smax_y = std::max(Smax_y, maxSpeed_y(U[i][j]));
            }
        }

        // Guard against degenerate states at t=0
        if (Smax_x < 1.0e-14) Smax_x = 1.0e-14;
        if (Smax_y < 1.0e-14) Smax_y = 1.0e-14;


        double dt = CFL * std::min(dx / Smax_x, dy / Smax_y);

        dt = std::min(dt, t_next_out - t);
        dt = std::min(dt, t_end      - t);
        if (dt <= 0.0) break;


        const char* no_glm = std::getenv("NO_GLM");
        CH_GLM = (no_glm && std::atoi(no_glm)==1) ? 0.0
                 : std::max(Smax_x, Smax_y);

        // Advance one full time step (Strang splitting)
        advance_strang(U, Nx, Ny, dx, dy, dt, step);

        t    += dt;
        step += 1;

        // Scheduled output
        if (t >= t_next_out - 1.0e-14) {
            write_output(U, Nx, Ny, dx, dy, t, snapname(test, snap_count));
            std::cout << "  Snapshot " << snap_count
                      << "  t = " << t
                      << "  step = " << step
                      << "  dt = " << dt
                      << "  CH_GLM = " << CH_GLM << "\n";
            ++snap_count;
            t_next_out += dt_out;
        }
    }

    // Final snapshot 
    if (snap_count <= n_out) {
        write_output(U, Nx, Ny, dx, dy, t, snapname(test, snap_count));
        std::cout << "  Final snapshot  t = " << t << "  steps = " << step << "\n";
    }

    // Global diagnostics
    // Compute max |div-B| and max |psi| over physical cells at final time
    double max_divB = 0.0, max_psi = 0.0;
    double rho_min = 1e30, p_min = 1e30;
    for (int i = 2; i <= Nx+1; ++i) {
        for (int j = 2; j <= Ny+1; ++j) {
            const double divB =
                std::fabs((U[i+1][j][iBX] - U[i-1][j][iBX]) / (2.0*dx)
                        + (U[i][j+1][iBY] - U[i][j-1][iBY]) / (2.0*dy));
            max_divB = std::max(max_divB, divB);
            max_psi  = std::max(max_psi,  std::fabs(U[i][j][iPSI]));

            const State W = cons2prim(U[i][j]);
            rho_min = std::min(rho_min, W[iRHO]);
            p_min   = std::min(p_min,   W[iEN]);
        }
    }

    std::cout << "\nFinal diagnostics at t = " << t << ":\n";
    std::cout << "  Steps completed   : " << step    << "\n";
    std::cout << "  Max |div B|       : " << max_divB << "\n";
    std::cout << "  Max |psi|         : " << max_psi  << "\n";
    std::cout << "  Min density       : " << rho_min  << "\n";
    std::cout << "  Min pressure      : " << p_min    << "\n";
    std::cout << "  Output files      : " << test << "_0000.dat .. "
              << snapname(test, snap_count-1) << "\n";

    return 0;
}
