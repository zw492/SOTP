/*
 mhd3d.hpp; 3D ideal MHD solver
  Scheme: MUSCL-Hancock / HLLD with MC limiter,
          Strang dimensional splitting (3-D),
          Constrained Transport for exact nabla.B = 0 maintenance.
 Grid indexing:
   Physical cells: i in [2, Nx+1], j in [2, Ny+1], k in [2, Nz+1]
   Ghost width: 2.  Total size: (Nx+4)*(Ny+4)*(Nz+4).
 3-D Strang splitting:
   step%3==0:  X(dt/2)->Y(dt/2)->Z(dt)->Y(dt/2)->X(dt/2)
   step%3==1:  Y(dt/2)->Z(dt/2)->X(dt)->Z(dt/2)->Y(dt/2)
   step%3==2:  Z(dt/2)->X(dt/2)->Y(dt)->X(dt/2)->Z(dt/2)
*/

#pragma once
#include <array>
#include <vector>
#include <string>
#include <cmath>
#include <cstddef>

// Global physical parameters
extern double GAMMA;
extern double CH_GLM;   // = 0.0; CT replaces GLM, never updated

// State vector, 9 components
static const int NV3D = 9;
enum Var3D { iRHO=0, iMX=1, iMY=2, iMZ=3, iEN=4, iBX=5, iBY=6, iBZ=7, iPSI=8 };
using State = std::array<double,NV3D>;

// Grid3D: flat 1-D contiguous array
// data layout: data[i*(Ny+4)*(Nz+4) + j*(Nz+4) + k]
// i,j,k in [0..Nx+3] (includes 2 ghost cells each side)
struct Grid3D {
    int NX,NY,NZ;  // NX=Nx+4, NY=Ny+4, NZ=Nz+4, careful with it!
    std::vector<State> data;
    Grid3D() : NX(0),NY(0),NZ(0) {}
    Grid3D(int Nx,int Ny,int Nz)
        : NX(Nx+4),NY(Ny+4),NZ(Nz+4),
          data(std::size_t(Nx+4)*std::size_t(Ny+4)*std::size_t(Nz+4)) {}
    inline State& operator()(int i,int j,int k)
        { return data[std::size_t(i)*NY*NZ + std::size_t(j)*NZ + k]; }
    inline const State& operator()(int i,int j,int k) const
        { return data[std::size_t(i)*NY*NZ + std::size_t(j)*NZ + k]; }
};

// FaceArray: flat 1D double array, same indexing as Grid3D
struct FaceArray {
    int NX,NY,NZ;
    std::vector<double> data;
    FaceArray() : NX(0),NY(0),NZ(0) {}
    FaceArray(int Nx,int Ny,int Nz,double v=0.0)
        : NX(Nx+4),NY(Ny+4),NZ(Nz+4),
          data(std::size_t(Nx+4)*std::size_t(Ny+4)*std::size_t(Nz+4),v) {}
    inline double& operator()(int i,int j,int k)
        { return data[std::size_t(i)*NY*NZ + std::size_t(j)*NZ + k]; }
    inline double  operator()(int i,int j,int k) const
        { return data[std::size_t(i)*NY*NZ + std::size_t(j)*NZ + k]; }
    void reset(double v=0.0) { std::fill(data.begin(),data.end(),v); }
};

// mhd3d_physics.cpp
State  prim2cons (const State& W);
State  cons2prim (const State& U);
State  physFlux_x(const State& U);   
State  physFlux_y(const State& U);
State  physFlux_z(const State& U);
double maxSpeed_x(const State& U);
double maxSpeed_y(const State& U);
double maxSpeed_z(const State& U);

// mhd3d_hlld.cpp
State  hlldFlux_x(const State& UL, const State& UR);
State  hlldFlux_y(const State& UL, const State& UR);
State  hlldFlux_z(const State& UL, const State& UR);

// mhd3d_solver.cpp
double mc_limiter(double a, double b);

// Trigger counters
extern long long g_floor_cell_triggers;
extern long long g_ctapply_repair_triggers;

// Blend-binned trigger counters
extern long long g_floor_bins[3];
extern long long g_repair_bins[3];
extern long long g_ctapply_repair_initial;  
extern long long g_ctapply_repair_step;    

// Blend pointer; set by tokamak_main before simulation starts
extern const double* g_blend_ptr;
extern int g_blend_NNY, g_blend_NNZ;

// CT setup; call once after grid dimensions are known
void ct_alloc      (int Nx, int Ny, int Nz);
void ct_init_faces (const Grid3D& U, int Nx, int Ny, int Nz);
void ct_reset_emf  ();
void ct_apply      (Grid3D& U, int Nx, int Ny, int Nz,
                    double dx, double dy, double dz,
                    bool outflow=false, bool tx=false);

// CT face arrays (accessible for face div-B diagnostics)
extern FaceArray g_BxF, g_ByF, g_BzF;

// Pre-allocated sweep column buffer
extern std::vector<State>  g_col_buf;
// Pre-allocated face-flux buffers for MUSCL-Hancock (sized Nmax+5 by ct_alloc)
extern std::vector<State>  g_UL_buf, g_UR_buf, g_Flux_buf;

void sweep_x(Grid3D& U, int Nx, int Ny, int Nz, double dx, double dt, bool outflow=false, bool tx=false);
void sweep_y(Grid3D& U, int Nx, int Ny, int Nz, double dy, double dt, bool outflow=false, bool tx=false);
void sweep_z(Grid3D& U, int Nx, int Ny, int Nz, double dz, double dt, bool outflow=false, bool tx=false);

void apply_bc_periodic      (Grid3D& U, int Nx, int Ny, int Nz);
void apply_bc_outflow_all   (Grid3D& U, int Nx, int Ny, int Nz);
void apply_bc_transmissive_x(Grid3D& U, int Nx, int Ny, int Nz);

// No-op stub retained for compatibility
inline void apply_glm_damping(Grid3D&,int,int,int,double,double) {}
// outflow=true: blast wave test (outflow BC on all faces)
void advance_strang3d(Grid3D& U, int Nx, int Ny, int Nz,
                      double dx, double dy, double dz,
                      double dt, int step, bool outflow=false);

// mhd3d_init.cpp
void init_orszag_tang_3d(Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_blast_wave_3d (Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_alfven_wave_3d(Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_brio_wu_3d    (Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_field_loop_3d (Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void ct_init_faces_field_loop(int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_kh_3d         (Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);
void init_rotor_3d      (Grid3D& U,int Nx,int Ny,int Nz,double dx,double dy,double dz);

// mhd3d_io.cpp
void write_slice_xy    (const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);
void write_slice_xz    (const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);
void write_output_3d   (const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);
void write_conservation(const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);
void write_divB_stats  (const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);
void write_vtk         (const Grid3D& U,int Nx,int Ny,int Nz,
                        double dx,double dy,double dz,double t,const std::string& f);