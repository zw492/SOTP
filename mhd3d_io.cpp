/*
 mhd3d_io.cpp
*/

#include "mhd3d.hpp"
#include <fstream>
#include <iomanip>
#include <string>
#include <cmath>
#include <algorithm>

// Cell writer: 14 columns
static void write_cell(std::ofstream& f,
                        double x, double y, double z,
                        const State& U, double divB)
{
    const State W = cons2prim(U);
    const double E = U[iEN];
    f << x       << "  " << y       << "  " << z       << "  "
      << W[iRHO] << "  " << W[iMX] << "  " << W[iMY]  << "  "
      << W[iMZ]  << "  " << W[iEN] << "  " << W[iBX]  << "  "
      << W[iBY]  << "  " << W[iBZ] << "  " << W[iPSI] << "  "
      << E       << "  " << divB    << "\n";
}

// xy midplane slice
void write_slice_xy(const Grid3D& U, int Nx, int Ny, int Nz,
                    double dx, double dy, double dz,
                    double t, const std::string& filename)
{
    const int k_mid = Nz/2 + 2;
    std::ofstream out(filename);
    out << std::scientific << std::setprecision(12);
    out << "# slice_xy t=" << t << " z_index=" << k_mid << "\n";
    out << "# Nx=" << Nx << " Ny=" << Ny << " dx=" << dx << " dy=" << dy << "\n";
    out << "# Columns(14): x y z rho vx vy vz p Bx By Bz psi E divB\n";
    for (int i=2;i<=Nx+1;++i){
        for (int j=2;j<=Ny+1;++j){
            const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy, z=(k_mid-2+0.5)*dz;
            const double divB=
                (U(i+1,j,k_mid)[iBX]-U(i-1,j,k_mid)[iBX])/(2.0*dx)
               +(U(i,j+1,k_mid)[iBY]-U(i,j-1,k_mid)[iBY])/(2.0*dy)
               +(U(i,j,k_mid+1)[iBZ]-U(i,j,k_mid-1)[iBZ])/(2.0*dz);
            write_cell(out,x,y,z,U(i,j,k_mid),divB);
        }
        out << "\n";
    }
    out.close();
}

// xz midplane slice
void write_slice_xz(const Grid3D& U, int Nx, int Ny, int Nz,
                    double dx, double dy, double dz,
                    double t, const std::string& filename)
{
    const int j_mid = Ny/2 + 2;
    std::ofstream out(filename);
    out << std::scientific << std::setprecision(12);
    out << "# slice_xz t=" << t << " y_index=" << j_mid << "\n";
    out << "# Nx=" << Nx << " Nz=" << Nz << " dx=" << dx << " dz=" << dz << "\n";
    out << "# Columns(14): x y z rho vx vy vz p Bx By Bz psi E divB\n";
    for (int i=2;i<=Nx+1;++i){
        for (int k=2;k<=Nz+1;++k){
            const double x=(i-2+0.5)*dx, y=(j_mid-2+0.5)*dy, z=(k-2+0.5)*dz;
            const double divB=
                (U(i+1,j_mid,k)[iBX]-U(i-1,j_mid,k)[iBX])/(2.0*dx)
               +(U(i,j_mid+1,k)[iBY]-U(i,j_mid-1,k)[iBY])/(2.0*dy)
               +(U(i,j_mid,k+1)[iBZ]-U(i,j_mid,k-1)[iBZ])/(2.0*dz);
            write_cell(out,x,y,z,U(i,j_mid,k),divB);
        }
        out << "\n";
    }
    out.close();
}

// Full 3-D volume output
void write_output_3d(const Grid3D& U, int Nx, int Ny, int Nz,
                      double dx, double dy, double dz,
                      double t, const std::string& filename)
{
    std::ofstream out(filename);
    out << std::scientific << std::setprecision(12);
    out << "# volume3d t=" << t
        << " Nx=" << Nx << " Ny=" << Ny << " Nz=" << Nz
        << " dx=" << dx << " dy=" << dy << " dz=" << dz << "\n";
    out << "# Columns(14): x y z rho vx vy vz p Bx By Bz psi E divB\n";
    for (int i=2;i<=Nx+1;++i){
        for (int j=2;j<=Ny+1;++j){
            for (int k=2;k<=Nz+1;++k){
                const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy, z=(k-2+0.5)*dz;
                const double divB=
                    (U(i+1,j,k)[iBX]-U(i-1,j,k)[iBX])/(2.0*dx)
                   +(U(i,j+1,k)[iBY]-U(i,j-1,k)[iBY])/(2.0*dy)
                   +(U(i,j,k+1)[iBZ]-U(i,j,k-1)[iBZ])/(2.0*dz);
                write_cell(out,x,y,z,U(i,j,k),divB);
            }
            out << "\n";
        }
        out << "\n";
    }
    out.close();
}

// Conservation integrals: long double accumulators
// Using long double for the inner summation reduces cancellation errors when summing O(N³) terms (N=64 -> 262144 cells).
// File format: # t  mass  energy  px  py  pz
// Appends one line per call; header written when t==0.
void write_conservation(const Grid3D& U, int Nx, int Ny, int Nz,
                         double dx, double dy, double dz,
                         double t, const std::string& filename)
{
    const long double dV = (long double)dx * dy * dz;
    long double mass=0, energy=0, px=0, py=0, pz=0;
    for (int i=2;i<=Nx+1;++i)
    for (int j=2;j<=Ny+1;++j)
    for (int k=2;k<=Nz+1;++k){
        mass  += (long double)U(i,j,k)[iRHO];
        energy+= (long double)U(i,j,k)[iEN];
        px    += (long double)U(i,j,k)[iMX];
        py    += (long double)U(i,j,k)[iMY];
        pz    += (long double)U(i,j,k)[iMZ];
    }
    mass*=dV; energy*=dV; px*=dV; py*=dV; pz*=dV;
    std::ofstream out(filename, (t==0.0) ? std::ios::out : std::ios::app);
    out << std::scientific << std::setprecision(14);
    if (t==0.0) out << "# t  mass  energy  px  py  pz\n";
    out << t<<"  "<<(double)mass<<"  "<<(double)energy<<"  "
        <<(double)px<<"  "<<(double)py<<"  "<<(double)pz<<"\n";
    out.close();
}

// Full-volume div-B statistics
// CT codes: face div-B = 0 exactly by construction. reports BOTH:
//   face_Linf : max|(BxF(i+1)-BxF(i))/dx + (ByF(j+1)-ByF(j))/dy + (BzF(k+1)-BzF(k))/dz|
//   cell_Linf : max|(Bx(i+1)-Bx(i-1))/(2dx) + ...|  (traditional diagnostic, O(dx^2))
void write_divB_stats(const Grid3D& U, int Nx, int Ny, int Nz,
                       double dx, double dy, double dz,
                       double t, const std::string& filename)
{
    const double dx_min = std::min({dx, dy, dz});
    // Face div-B (CT guarantee: should be machine precision)
    double face_max=0;
    long double face_sum1=0, face_sum2=0;
    // Cell div-B (centred-difference)
    double cell_max=0;
    long double cell_sum1=0, cell_sum2=0, Brms2=0;
    const long long Nc = (long long)Nx*Ny*Nz;

    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
        // Face div-B (using face arrays)
        const double fdB = std::fabs(
            (g_BxF(i+1,j,k)-g_BxF(i,j,k))/dx +
            (g_ByF(i,j+1,k)-g_ByF(i,j,k))/dy +
            (g_BzF(i,j,k+1)-g_BzF(i,j,k))/dz );
        face_max=std::max(face_max,fdB);
        face_sum1+=(long double)fdB;
        face_sum2+=(long double)(fdB*fdB);

        const double cdB = std::fabs(
            (U(i+1,j,k)[iBX]-U(i-1,j,k)[iBX])/(2.0*dx)+
            (U(i,j+1,k)[iBY]-U(i,j-1,k)[iBY])/(2.0*dy)+
            (U(i,j,k+1)[iBZ]-U(i,j,k-1)[iBZ])/(2.0*dz));
        const double Bx=U(i,j,k)[iBX],By=U(i,j,k)[iBY],Bz=U(i,j,k)[iBZ];
        Brms2+=(long double)(Bx*Bx+By*By+Bz*Bz);
        cell_max=std::max(cell_max,cdB);
        cell_sum1+=(long double)cdB;
        cell_sum2+=(long double)(cdB*cdB);
    }
    const double Brms=std::sqrt((double)(Brms2/Nc));
    const double norm=std::max(Brms,1e-12)/dx_min;

    const double fL1 =(double)(face_sum1/Nc)/norm;
    const double fL2 =std::sqrt((double)(face_sum2/Nc))/norm;
    const double fLi = face_max/norm;

    const double cL1 =(double)(cell_sum1/Nc)/norm;
    const double cL2 =std::sqrt((double)(cell_sum2/Nc))/norm;
    const double cLi = cell_max/norm;

    std::ofstream out(filename, (t==0.0)?std::ios::out:std::ios::app);
    out << std::scientific << std::setprecision(12);
    if(t==0.0) out << "# t  fL1_norm fL2_norm fLinf_norm  Brms face_max_abs  cL1_norm cL2_norm cLinf_norm\n";
    out << t<<"  "<<fL1<<"  "<<fL2<<"  "<<fLi<<"  "<<Brms<<"  "<<face_max
        <<"  "<<cL1<<"  "<<cL2<<"  "<<cLi<<"\n";
    out.close();
}

void write_vtk(const Grid3D& U, int Nx, int Ny, int Nz,
               double dx, double dy, double dz,
               double t, const std::string& filename)
{
    std::ofstream out(filename);
    out << std::scientific << std::setprecision(6);
    out << "# vtk DataFile Version 3.0\n";
    out << "MHD3D t=" << t << "\n";
    out << "ASCII\n";
    out << "DATASET RECTILINEAR_GRID\n";
    out << "DIMENSIONS " << Nx+1 << " " << Ny+1 << " " << Nz+1 << "\n";
    out << "X_COORDINATES " << Nx+1 << " double\n";
    for(int i=0;i<=Nx;i++) out << i*dx << " ";
    out << "\n";
    out << "Y_COORDINATES " << Ny+1 << " double\n";
    for(int j=0;j<=Ny;j++) out << j*dy << " ";
    out << "\n";
    out << "Z_COORDINATES " << Nz+1 << " double\n";
    for(int k=0;k<=Nz;k++) out << k*dz << " ";
    out << "\n";
    const int Ncells=Nx*Ny*Nz;
    out << "CELL_DATA " << Ncells << "\n";
    // Helper: write one scalar field
    auto write_scalar=[&](const std::string& name, auto fn){
        out << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
        for(int k=2;k<=Nz+1;k++) for(int j=2;j<=Ny+1;j++) for(int i=2;i<=Nx+1;i++) {
            out << fn(U(i,j,k)) << "\n"; }
    };
    write_scalar("rho",[](const State& u){ return cons2prim(u)[iRHO]; });
    write_scalar("p",  [](const State& u){ return cons2prim(u)[iEN];  });
    write_scalar("E",  [](const State& u){ return u[iEN]; });
    write_scalar("Bx", [](const State& u){ return u[iBX]; });
    write_scalar("By", [](const State& u){ return u[iBY]; });
    write_scalar("Bz", [](const State& u){ return u[iBZ]; });
    write_scalar("Bmag",[](const State& u){
        return std::sqrt(u[iBX]*u[iBX]+u[iBY]*u[iBY]+u[iBZ]*u[iBZ]); });
    // divB
    out << "SCALARS divB double 1\nLOOKUP_TABLE default\n";
    for(int k=2;k<=Nz+1;k++) for(int j=2;j<=Ny+1;j++) for(int i=2;i<=Nx+1;i++){
        const double db=(U(i+1,j,k)[iBX]-U(i-1,j,k)[iBX])/(2.0*dx)
                       +(U(i,j+1,k)[iBY]-U(i,j-1,k)[iBY])/(2.0*dy)
                       +(U(i,j,k+1)[iBZ]-U(i,j,k-1)[iBZ])/(2.0*dz);
        out << db << "\n";
    }

    out << "VECTORS velocity double\n";
    for(int k=2;k<=Nz+1;k++) for(int j=2;j<=Ny+1;j++) for(int i=2;i<=Nx+1;i++){
        const State W=cons2prim(U(i,j,k));
        out << W[iMX] << " " << W[iMY] << " " << W[iMZ] << "\n";
    }
    out.close();
}