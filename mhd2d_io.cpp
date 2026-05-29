/*
 mhd2d_io.cpp
 Output: writes the primitive variables at all physical cells to a
 plain ASCII file suitable for plotting with gnuplot, Python/matplotlib,
 or any column format reader.
 Format:
   Line 1..4  : comment lines (# prefix)
   Data lines : x  y  rho  vx  vy  vz  p  Bx  By  Bz  psi  divB
 divB is the cell centred finite difference estimate:
   divB_{i,j} = (Bx_{i+1,j} - Bx_{i-1,j}) / (2*dx)
              + (By_{i,j+1} - By_{i,j-1}) / (2*dy)
 This is the diagnostic used to verify GLM cleaning performance.
 In a well-converged run at moderate resolution it should be O(dx) or smaller.
*/

#include "mhd2d.hpp"
#include <fstream>
#include <iomanip>
#include <string>
#include <cmath>

void write_output(const Grid& U, int Nx, int Ny,
                  double dx, double dy, double t,
                  const std::string& filename)
{
    std::ofstream out(filename);

    out << "# 2-D ideal MHD solver — MUSCL-Hancock/FORCE/Strang + GLM\n";
    out << "# t = " << t << "\n";
    out << "# Grid: Nx=" << Nx << " Ny=" << Ny
        << "  dx=" << dx << "  dy=" << dy << "\n";
    out << "# Columns: x  y  rho  vx  vy  vz  p  Bx  By  Bz  psi  divB\n";

    out << std::scientific << std::setprecision(8);

    for (int i = 2; i <= Nx+1; ++i) {
        for (int j = 2; j <= Ny+1; ++j) {
            const double x = (i - 2 + 0.5) * dx;
            const double y = (j - 2 + 0.5) * dy;

            const State W = cons2prim(U[i][j]);

            // Cell-centred div-B estimate (central differences)
            const double divB =
                (U[i+1][j][iBX] - U[i-1][j][iBX]) / (2.0*dx)
              + (U[i][j+1][iBY] - U[i][j-1][iBY]) / (2.0*dy);

            out << x          << "  "
                << y          << "  "
                << W[iRHO]    << "  "   
                << W[iMX]     << "  "   // vx
                << W[iMY]     << "  "   // vy
                << W[iMZ]     << "  "   // vz
                << W[iEN]     << "  "   // p
                << W[iBX]     << "  "   
                << W[iBY]     << "  "   
                << W[iBZ]     << "  "   
                << W[iPSI]    << "  "   // psi (GLM)
                << divB       << "\n";
        }
        // Blank line between x-rows so gnuplot treats data as a 2-D grid
        out << "\n";
    }
    out.close();
}
