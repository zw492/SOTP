/*mhd3d_solver.cpp; MUSCL-Hancock / HLLD / Evans-Hawley Constrained Transport
 CT design (Evans & Hawley 1988, Toth 2000):
   Face-centred B arrays (g_BxF, g_ByF, g_BzF).
   Each sweep deposits EMFs into per-direction accumulators.
   After the full Strang step, ct_apply corner-averages those EMFs and updates the face B via a discrete curl.
   (giving face div(B) = 0 exactly.)
   Cell B evolves through HLLD fluxes (standard Godunov, 2nd-order).
   The write_divB_stats function reports FACE div(B) as the primary metric.
 EMF sign convention (E = -v×B):
   x-sweep: Ey = +F_x[iBZ],  Ez = -F_x[iBY]
   y-sweep: Ez = +G_y[iBX],  Ex = -G_y[iBZ]
   z-sweep: Ey = -H_z[iBX],  Ex = +H_z[iBY]
 Positivity floor (rho ≥ 1e-6, p ≥ 1e-8):
   Applied after each Godunov update. Prevents CFL collapse in OT current sheets where MUSCL-Hancock predictor overshoots.
   NOT triggered at all. But used to be triggered during the (early) debugging stage of this project. Thus is arguably useful.
 Pre-allocated buffers: g_col_buf, g_UL_buf, g_UR_buf, g_Flux_buf
*/

#include "mhd3d.hpp"
#include <cmath>
#include <algorithm>

// Trigger counters
long long g_floor_cell_triggers   = 0;   
long long g_ctapply_repair_triggers = 0; 

// Blend-binned floor counters
long long g_floor_bins[3]   = {0,0,0};  
long long g_repair_bins[3]  = {0,0,0};  

// Split ct_apply repair
long long g_ctapply_repair_initial = 0; 
long long g_ctapply_repair_step    = 0; 

// Pointer to blend mask; set by tokamak_main after compute_blend_mask.
// floor_cell() and ct_apply() use this to bin triggers by blend band.
const double* g_blend_ptr = nullptr;
int g_blend_NNY = 0, g_blend_NNZ = 0;

std::vector<State> g_col_buf, g_UL_buf, g_UR_buf, g_Flux_buf;

// CT face-B and EMF accumulator arrays
FaceArray g_BxF, g_ByF, g_BzF;           // face-centred B
static FaceArray g_FEy_x, g_FEz_x;       // EMF*dt from x-sweeps
static FaceArray g_FEz_y, g_FEx_y;       // EMF*dt from y-sweeps
static FaceArray g_FEy_z, g_FEx_z;       // EMF*dt from z-sweeps
static FaceArray g_Ex_c,  g_Ey_c, g_Ez_c;// corner-averaged EMFs

void ct_alloc(int Nx, int Ny, int Nz)
{
    g_BxF=FaceArray(Nx,Ny,Nz); g_ByF=FaceArray(Nx,Ny,Nz); g_BzF=FaceArray(Nx,Ny,Nz);
    g_FEy_x=FaceArray(Nx,Ny,Nz); g_FEz_x=FaceArray(Nx,Ny,Nz);
    g_FEz_y=FaceArray(Nx,Ny,Nz); g_FEx_y=FaceArray(Nx,Ny,Nz);
    g_FEy_z=FaceArray(Nx,Ny,Nz); g_FEx_z=FaceArray(Nx,Ny,Nz);
    g_Ex_c =FaceArray(Nx,Ny,Nz); g_Ey_c =FaceArray(Nx,Ny,Nz); g_Ez_c=FaceArray(Nx,Ny,Nz);
    const int Nm=std::max({Nx,Ny,Nz})+4;
    g_col_buf.resize(Nm); g_UL_buf.resize(Nm+1); g_UR_buf.resize(Nm+1); g_Flux_buf.resize(Nm+1);
}

void ct_init_faces(const Grid3D& U, int Nx, int Ny, int Nz)
{
    for(int i=1;i<=Nx+2;i++) for(int j=1;j<=Ny+2;j++) for(int k=1;k<=Nz+2;k++){
        g_BxF(i,j,k)=0.5*(U(i-1,j,k)[iBX]+U(i,j,k)[iBX]);
        g_ByF(i,j,k)=0.5*(U(i,j-1,k)[iBY]+U(i,j,k)[iBY]);
        g_BzF(i,j,k)=0.5*(U(i,j,k-1)[iBZ]+U(i,j,k)[iBZ]);
    }
}

void ct_reset_emf()
{
    g_FEy_x.reset(); g_FEz_x.reset();
    g_FEz_y.reset(); g_FEx_y.reset();
    g_FEy_z.reset(); g_FEx_z.reset();
}

// Corner-averaged EMF update:
//   Ez_corner(i,j,k) = 0.25*(FEz_x(i,j,k)+FEz_x(i,j-1,k)+FEz_y(i,j,k)+FEz_y(i-1,j,k))
// Face B update via discrete curl (FE arrays already include factor dt):
//   dBxF = -(Ez_corner(j+1)-Ez_corner(j))/dy + (Ey_corner(k+1)-Ey_corner(k))/dz
// Cell B is NOT touched here, it evolves via HLLD and maintains 2nd-order accuracy.
void ct_apply(Grid3D& U, int Nx, int Ny, int Nz,
              double dx, double dy, double dz,
              bool outflow, bool tx)
{
    // Fill EMF accumulator ghost positions before corner averaging
    // The sweeps only fill indices 2..N+1. The corner avg at i/j/k=2 reads index 1.
    // Which is 0 (never filled). Apply BC to fill these ghost positions correct.
    if(outflow){
        // All directions: zero-gradient (copy from nearest interior)
        for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
            g_FEz_x(i,1,k)=g_FEz_x(i,2,k); g_FEz_x(i,0,k)=g_FEz_x(i,2,k);
            g_FEz_x(i,Ny+2,k)=g_FEz_x(i,Ny+1,k); g_FEz_x(i,Ny+3,k)=g_FEz_x(i,Ny+1,k);
            g_FEx_z(i,1,k)=g_FEx_z(i,2,k); g_FEx_z(i,0,k)=g_FEx_z(i,2,k);
            g_FEx_z(i,Ny+2,k)=g_FEx_z(i,Ny+1,k); g_FEx_z(i,Ny+3,k)=g_FEx_z(i,Ny+1,k);
        }
        for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
            g_FEy_z(1,j,k)=g_FEy_z(2,j,k); g_FEy_z(0,j,k)=g_FEy_z(2,j,k);
            g_FEy_z(Nx+2,j,k)=g_FEy_z(Nx+1,j,k); g_FEy_z(Nx+3,j,k)=g_FEy_z(Nx+1,j,k);
            g_FEz_y(1,j,k)=g_FEz_y(2,j,k); g_FEz_y(0,j,k)=g_FEz_y(2,j,k);
            g_FEz_y(Nx+2,j,k)=g_FEz_y(Nx+1,j,k); g_FEz_y(Nx+3,j,k)=g_FEz_y(Nx+1,j,k);
        }
        for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
            g_FEy_x(i,j,1)=g_FEy_x(i,j,2); g_FEy_x(i,j,0)=g_FEy_x(i,j,2);
            g_FEy_x(i,j,Nz+2)=g_FEy_x(i,j,Nz+1); g_FEy_x(i,j,Nz+3)=g_FEy_x(i,j,Nz+1);
            g_FEx_y(i,j,1)=g_FEx_y(i,j,2); g_FEx_y(i,j,0)=g_FEx_y(i,j,2);
            g_FEx_y(i,j,Nz+2)=g_FEx_y(i,j,Nz+1); g_FEx_y(i,j,Nz+3)=g_FEx_y(i,j,Nz+1);
        }
    } else if(tx){
        // x: outflow; y,z: periodic
        for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
            g_FEy_z(1,j,k)=g_FEy_z(2,j,k); g_FEy_z(0,j,k)=g_FEy_z(2,j,k);
            g_FEy_z(Nx+2,j,k)=g_FEy_z(Nx+1,j,k); g_FEy_z(Nx+3,j,k)=g_FEy_z(Nx+1,j,k);
            g_FEz_y(1,j,k)=g_FEz_y(2,j,k); g_FEz_y(0,j,k)=g_FEz_y(2,j,k);
            g_FEz_y(Nx+2,j,k)=g_FEz_y(Nx+1,j,k); g_FEz_y(Nx+3,j,k)=g_FEz_y(Nx+1,j,k);
        }
        for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
            g_FEz_x(i,1,k)=g_FEz_x(i,Ny+1,k); g_FEz_x(i,0,k)=g_FEz_x(i,Ny,k);
            g_FEz_x(i,Ny+2,k)=g_FEz_x(i,2,k); g_FEz_x(i,Ny+3,k)=g_FEz_x(i,3,k);
            g_FEx_z(i,1,k)=g_FEx_z(i,Ny+1,k); g_FEx_z(i,0,k)=g_FEx_z(i,Ny,k);
            g_FEx_z(i,Ny+2,k)=g_FEx_z(i,2,k); g_FEx_z(i,Ny+3,k)=g_FEx_z(i,3,k);
        }
        for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
            g_FEy_x(i,j,1)=g_FEy_x(i,j,Nz+1); g_FEy_x(i,j,0)=g_FEy_x(i,j,Nz);
            g_FEy_x(i,j,Nz+2)=g_FEy_x(i,j,2); g_FEy_x(i,j,Nz+3)=g_FEy_x(i,j,3);
            g_FEx_y(i,j,1)=g_FEx_y(i,j,Nz+1); g_FEx_y(i,j,0)=g_FEx_y(i,j,Nz);
            g_FEx_y(i,j,Nz+2)=g_FEx_y(i,j,2); g_FEx_y(i,j,Nz+3)=g_FEx_y(i,j,3);
        }
    } else {
        // All directions periodic
        for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
            g_FEz_x(i,1,k)=g_FEz_x(i,Ny+1,k); g_FEz_x(i,0,k)=g_FEz_x(i,Ny,k);
            g_FEz_x(i,Ny+2,k)=g_FEz_x(i,2,k); g_FEz_x(i,Ny+3,k)=g_FEz_x(i,3,k);
            g_FEx_z(i,1,k)=g_FEx_z(i,Ny+1,k); g_FEx_z(i,0,k)=g_FEx_z(i,Ny,k);
            g_FEx_z(i,Ny+2,k)=g_FEx_z(i,2,k); g_FEx_z(i,Ny+3,k)=g_FEx_z(i,3,k);
        }
        for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
            g_FEy_z(1,j,k)=g_FEy_z(Nx+1,j,k); g_FEy_z(0,j,k)=g_FEy_z(Nx,j,k);
            g_FEy_z(Nx+2,j,k)=g_FEy_z(2,j,k); g_FEy_z(Nx+3,j,k)=g_FEy_z(3,j,k);
            g_FEz_y(1,j,k)=g_FEz_y(Nx+1,j,k); g_FEz_y(0,j,k)=g_FEz_y(Nx,j,k);
            g_FEz_y(Nx+2,j,k)=g_FEz_y(2,j,k); g_FEz_y(Nx+3,j,k)=g_FEz_y(3,j,k);
        }
        for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
            g_FEy_x(i,j,1)=g_FEy_x(i,j,Nz+1); g_FEy_x(i,j,0)=g_FEy_x(i,j,Nz);
            g_FEy_x(i,j,Nz+2)=g_FEy_x(i,j,2); g_FEy_x(i,j,Nz+3)=g_FEy_x(i,j,3);
            g_FEx_y(i,j,1)=g_FEx_y(i,j,Nz+1); g_FEx_y(i,j,0)=g_FEx_y(i,j,Nz);
            g_FEx_y(i,j,Nz+2)=g_FEx_y(i,j,2); g_FEx_y(i,j,Nz+3)=g_FEx_y(i,j,3);
        }
    }

    // Corner EMFs (using ghost-filled accumulators)
    for(int i=2;i<=Nx+2;i++) for(int j=2;j<=Ny+2;j++) for(int k=2;k<=Nz+2;k++){
        g_Ex_c(i,j,k)=0.25*(g_FEx_y(i,j,k)+g_FEx_y(i,j,k-1)
                            +g_FEx_z(i,j,k)+g_FEx_z(i,j-1,k));
        g_Ey_c(i,j,k)=0.25*(g_FEy_x(i,j,k)+g_FEy_x(i,j,k-1)
                            +g_FEy_z(i,j,k)+g_FEy_z(i-1,j,k));
        g_Ez_c(i,j,k)=0.25*(g_FEz_x(i,j,k)+g_FEz_x(i,j-1,k)
                            +g_FEz_y(i,j,k)+g_FEz_y(i-1,j,k));
    }
    // Face B update via discrete curl
    for(int i=2;i<=Nx+2;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++)
        g_BxF(i,j,k)+= -(g_Ez_c(i,j+1,k)-g_Ez_c(i,j,k))/dy
                       +(g_Ey_c(i,j,k+1)-g_Ey_c(i,j,k))/dz;
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+2;j++) for(int k=2;k<=Nz+1;k++)
        g_ByF(i,j,k)+= -(g_Ex_c(i,j,k+1)-g_Ex_c(i,j,k))/dz
                       +(g_Ez_c(i+1,j,k)-g_Ez_c(i,j,k))/dx;
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+2;k++)
        g_BzF(i,j,k)+= -(g_Ey_c(i+1,j,k)-g_Ey_c(i,j,k))/dx
                       +(g_Ex_c(i,j+1,k)-g_Ex_c(i,j,k))/dy;
    // Feed CT-corrected face B back into cell B; energy consistent update
    // The CT step changed the face B without touching the total energy E.
    // We must add dEmag = 0.5*(|B_new|^2 - |B_old|^2) to E.
    // Without this, dEmag > 0 spuriously depletes p -> unnecessary repairs;
    // dEmag < 0 spuriously creates thermal energy from nothing.
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
        const double Bxo = U(i,j,k)[iBX];
        const double Byo = U(i,j,k)[iBY];
        const double Bzo = U(i,j,k)[iBZ];
        const double Bxn = 0.5*(g_BxF(i,j,k)+g_BxF(i+1,j,k));
        const double Byn = 0.5*(g_ByF(i,j,k)+g_ByF(i,j+1,k));
        const double Bzn = 0.5*(g_BzF(i,j,k)+g_BzF(i,j,k+1));
        const double dEmag = 0.5*((Bxn*Bxn + Byn*Byn + Bzn*Bzn)
                                 -(Bxo*Bxo + Byo*Byo + Bzo*Bzo));
        const double rho     = std::max(U(i,j,k)[iRHO], 1e-12);
        const double mx      = U(i,j,k)[iMX];
        const double my      = U(i,j,k)[iMY];
        const double mz      = U(i,j,k)[iMZ];
        U(i,j,k)[iBX] = Bxn;
        U(i,j,k)[iBY] = Byn;
        U(i,j,k)[iBZ] = Bzn;
        U(i,j,k)[iEN] += dEmag;         
        U(i,j,k)[iPSI] = 0.0;
        const double kinetic  = 0.5*(mx*mx + my*my + mz*mz)/rho;
        const double magnetic = 0.5*(Bxn*Bxn + Byn*Byn + Bzn*Bzn);
        const double p_after  = (GAMMA-1.0)*(U(i,j,k)[iEN] - kinetic - magnetic);
        if(!(p_after > 1.0e-8)){
            U(i,j,k)[iEN] = kinetic + magnetic + 1.0e-8/(GAMMA-1.0);
            ++g_ctapply_repair_triggers;

            if(g_blend_ptr){
                const double bl = g_blend_ptr[i*g_blend_NNY*g_blend_NNZ
                                            + j*g_blend_NNZ + k];
                const int bin = (bl < 0.5) ? 0 : (bl < 0.9) ? 1 : 2;
                ++g_repair_bins[bin];
            }
        }
    }
}

// Positivity floor
static inline void floor_cell(Grid3D& U, int i, int j, int k)
{
    bool triggered = false;
    double r=U(i,j,k)[iRHO];
    if(r < 1e-6){ r=1e-6; U(i,j,k)[iRHO]=r; triggered=true; }
    const double v2=(U(i,j,k)[iMX]*U(i,j,k)[iMX]+U(i,j,k)[iMY]*U(i,j,k)[iMY]+
                     U(i,j,k)[iMZ]*U(i,j,k)[iMZ])/(r*r);
    const double B2=U(i,j,k)[iBX]*U(i,j,k)[iBX]+U(i,j,k)[iBY]*U(i,j,k)[iBY]+
                     U(i,j,k)[iBZ]*U(i,j,k)[iBZ];
    const double Em=0.5*r*v2+0.5*B2+1e-8/(GAMMA-1.0);
    if(U(i,j,k)[iEN]<Em){ U(i,j,k)[iEN]=Em; triggered=true; }
    if(triggered){
        ++g_floor_cell_triggers;

        if(g_blend_ptr){
            const double bl = g_blend_ptr[i*g_blend_NNY*g_blend_NNZ
                                        + j*g_blend_NNZ + k];
            const int bin = (bl < 0.5) ? 0 : (bl < 0.9) ? 1 : 2;
            ++g_floor_bins[bin];
        }
    }
}

// MC limiter
double mc_limiter(double a, double b)
{
    if(a*b<=0.0) return 0.0;
    return std::copysign(std::min({2.0*std::fabs(a),2.0*std::fabs(b),0.5*std::fabs(a+b)}),a+b);
}

// sweep_x
// MUSCL-Hancock/HLLD in x. 
// Deposits Ey=+F[iBZ]*dt and Ez=-F[iBY]*dt into g_FEy_x and g_FEz_x at x-faces for later ct_apply.
void sweep_x(Grid3D& U, int Nx, int Ny, int Nz, double dx, double dt,
             bool /*outflow*/, bool /*tx*/)
{
    const double r=dt/dx;
    for(int j=2;j<=Ny+1;j++)
    for(int k=2;k<=Nz+1;k++){
        for(int i=0;i<=Nx+3;i++) g_col_buf[i]=U(i,j,k);
        for(int i=1;i<=Nx+2;i++){
            const State Wm=cons2prim(g_col_buf[i-1]),Wc=cons2prim(g_col_buf[i]),
                        Wp=cons2prim(g_col_buf[i+1]);
            State WL=Wc,WR=Wc;
            for(int v=0;v<NV3D;v++){
                const double s=mc_limiter(Wc[v]-Wm[v],Wp[v]-Wc[v]);
                WL[v]=Wc[v]-0.5*s; WR[v]=Wc[v]+0.5*s;
            }
            const State UL=prim2cons(WL),UR=prim2cons(WR);
            const State FL=physFlux_x(UL),FR=physFlux_x(UR);
            State Lh=UL,Rh=UR;
            for(int v=0;v<NV3D;v++){
                const double d=0.5*r*(FR[v]-FL[v]); Lh[v]-=d; Rh[v]-=d;
            }
            g_UL_buf[i]=Lh; g_UR_buf[i]=Rh;
        }
        for(int f=2;f<=Nx+2;f++){
            g_Flux_buf[f]=hlldFlux_x(g_UR_buf[f-1],g_UL_buf[f]);
            g_FEy_x(f,j,k)+=g_Flux_buf[f][iBZ]*dt;    // Ey = +F_x[iBZ]
            g_FEz_x(f,j,k)+=-g_Flux_buf[f][iBY]*dt;   // Ez = -F_x[iBY]
        }
        for(int i=2;i<=Nx+1;i++){
            for(int v=0;v<NV3D;v++)
                U(i,j,k)[v]-=r*(g_Flux_buf[i+1][v]-g_Flux_buf[i][v]);
            U(i,j,k)[iPSI]=0.0;
            floor_cell(U,i,j,k);
        }
    }
}

// sweep_y
void sweep_y(Grid3D& U, int Nx, int Ny, int Nz, double dy, double dt,
             bool /*outflow*/, bool /*tx*/)
{
    const double r=dt/dy;
    for(int i=2;i<=Nx+1;i++)
    for(int k=2;k<=Nz+1;k++){
        for(int j=0;j<=Ny+3;j++) g_col_buf[j]=U(i,j,k);
        for(int j=1;j<=Ny+2;j++){
            const State Wm=cons2prim(g_col_buf[j-1]),Wc=cons2prim(g_col_buf[j]),
                        Wp=cons2prim(g_col_buf[j+1]);
            State WL=Wc,WR=Wc;
            for(int v=0;v<NV3D;v++){
                const double s=mc_limiter(Wc[v]-Wm[v],Wp[v]-Wc[v]);
                WL[v]=Wc[v]-0.5*s; WR[v]=Wc[v]+0.5*s;
            }
            const State UL=prim2cons(WL),UR=prim2cons(WR);
            const State GL=physFlux_y(UL),GR=physFlux_y(UR);
            State Lh=UL,Rh=UR;
            for(int v=0;v<NV3D;v++){
                const double d=0.5*r*(GR[v]-GL[v]); Lh[v]-=d; Rh[v]-=d;
            }
            g_UL_buf[j]=Lh; g_UR_buf[j]=Rh;
        }
        for(int f=2;f<=Ny+2;f++){
            g_Flux_buf[f]=hlldFlux_y(g_UR_buf[f-1],g_UL_buf[f]);
            g_FEz_y(i,f,k)+=g_Flux_buf[f][iBX]*dt;    // Ez = +G_y[iBX]
            g_FEx_y(i,f,k)+=-g_Flux_buf[f][iBZ]*dt;   // Ex = -G_y[iBZ]
        }
        for(int j=2;j<=Ny+1;j++){
            for(int v=0;v<NV3D;v++)
                U(i,j,k)[v]-=r*(g_Flux_buf[j+1][v]-g_Flux_buf[j][v]);
            U(i,j,k)[iPSI]=0.0;
            floor_cell(U,i,j,k);
        }
    }
}

// sweep_z
void sweep_z(Grid3D& U, int Nx, int Ny, int Nz, double dz, double dt,
             bool /*outflow*/, bool /*tx*/)
{
    const double r=dt/dz;
    for(int i=2;i<=Nx+1;i++)
    for(int j=2;j<=Ny+1;j++){
        for(int k=0;k<=Nz+3;k++) g_col_buf[k]=U(i,j,k);
        for(int k=1;k<=Nz+2;k++){
            const State Wm=cons2prim(g_col_buf[k-1]),Wc=cons2prim(g_col_buf[k]),
                        Wp=cons2prim(g_col_buf[k+1]);
            State WL=Wc,WR=Wc;
            for(int v=0;v<NV3D;v++){
                const double s=mc_limiter(Wc[v]-Wm[v],Wp[v]-Wc[v]);
                WL[v]=Wc[v]-0.5*s; WR[v]=Wc[v]+0.5*s;
            }
            const State UL=prim2cons(WL),UR=prim2cons(WR);
            const State HL=physFlux_z(UL),HR=physFlux_z(UR);
            State Lh=UL,Rh=UR;
            for(int v=0;v<NV3D;v++){
                const double d=0.5*r*(HR[v]-HL[v]); Lh[v]-=d; Rh[v]-=d;
            }
            g_UL_buf[k]=Lh; g_UR_buf[k]=Rh;
        }
        for(int f=2;f<=Nz+2;f++){
            g_Flux_buf[f]=hlldFlux_z(g_UR_buf[f-1],g_UL_buf[f]);
            g_FEy_z(i,j,f)+=-g_Flux_buf[f][iBX]*dt;   // Ey = -H_z[iBX]
            g_FEx_z(i,j,f)+=g_Flux_buf[f][iBY]*dt;    // Ex = +H_z[iBY]
        }
        for(int k=2;k<=Nz+1;k++){
            for(int v=0;v<NV3D;v++)
                U(i,j,k)[v]-=r*(g_Flux_buf[k+1][v]-g_Flux_buf[k][v]);
            U(i,j,k)[iPSI]=0.0;
            floor_cell(U,i,j,k);
        }
    }
}

// BCs
void apply_bc_periodic(Grid3D& U, int Nx, int Ny, int Nz)
{
    for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
        U(0,j,k)=U(Nx,j,k);   U(1,j,k)=U(Nx+1,j,k);
        U(Nx+2,j,k)=U(2,j,k); U(Nx+3,j,k)=U(3,j,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
        U(i,0,k)=U(i,Ny,k);   U(i,1,k)=U(i,Ny+1,k);
        U(i,Ny+2,k)=U(i,2,k); U(i,Ny+3,k)=U(i,3,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
        U(i,j,0)=U(i,j,Nz);   U(i,j,1)=U(i,j,Nz+1);
        U(i,j,Nz+2)=U(i,j,2); U(i,j,Nz+3)=U(i,j,3);
    }
}
void apply_bc_outflow_all(Grid3D& U, int Nx, int Ny, int Nz)
{
    for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
        U(0,j,k)=U(2,j,k); U(1,j,k)=U(2,j,k);
        U(Nx+2,j,k)=U(Nx+1,j,k); U(Nx+3,j,k)=U(Nx+1,j,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
        U(i,0,k)=U(i,2,k); U(i,1,k)=U(i,2,k);
        U(i,Ny+2,k)=U(i,Ny+1,k); U(i,Ny+3,k)=U(i,Ny+1,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
        U(i,j,0)=U(i,j,2); U(i,j,1)=U(i,j,2);
        U(i,j,Nz+2)=U(i,j,Nz+1); U(i,j,Nz+3)=U(i,j,Nz+1);
    }
}
void apply_bc_transmissive_x(Grid3D& U, int Nx, int Ny, int Nz)
{
    for(int j=0;j<=Ny+3;j++) for(int k=0;k<=Nz+3;k++){
        U(0,j,k)=U(2,j,k); U(1,j,k)=U(2,j,k);
        U(Nx+2,j,k)=U(Nx+1,j,k); U(Nx+3,j,k)=U(Nx+1,j,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int k=0;k<=Nz+3;k++){
        U(i,0,k)=U(i,Ny,k);   U(i,1,k)=U(i,Ny+1,k);
        U(i,Ny+2,k)=U(i,2,k); U(i,Ny+3,k)=U(i,3,k);
    }
    for(int i=0;i<=Nx+3;i++) for(int j=0;j<=Ny+3;j++){
        U(i,j,0)=U(i,j,Nz);   U(i,j,1)=U(i,j,Nz+1);
        U(i,j,Nz+2)=U(i,j,2); U(i,j,Nz+3)=U(i,j,3);
    }
}

// Strang advance with CT
void advance_strang3d(Grid3D& U, int Nx, int Ny, int Nz,
                      double dx, double dy, double dz,
                      double dt, int step, bool outflow)
{
    auto bc=[&](){ if(outflow) apply_bc_outflow_all(U,Nx,Ny,Nz);
                   else        apply_bc_periodic    (U,Nx,Ny,Nz); };
    ct_reset_emf();
    const int p=step%3;
    if(p==0){
        bc(); sweep_x(U,Nx,Ny,Nz,dx,dt*.5,outflow,false); bc();
              sweep_y(U,Nx,Ny,Nz,dy,dt*.5,outflow,false); bc();
              sweep_z(U,Nx,Ny,Nz,dz,dt,   outflow,false); bc();
              sweep_y(U,Nx,Ny,Nz,dy,dt*.5,outflow,false); bc();
              sweep_x(U,Nx,Ny,Nz,dx,dt*.5,outflow,false); bc();
    } else if(p==1){
        bc(); sweep_y(U,Nx,Ny,Nz,dy,dt*.5,outflow,false); bc();
              sweep_z(U,Nx,Ny,Nz,dz,dt*.5,outflow,false); bc();
              sweep_x(U,Nx,Ny,Nz,dx,dt,   outflow,false); bc();
              sweep_z(U,Nx,Ny,Nz,dz,dt*.5,outflow,false); bc();
              sweep_y(U,Nx,Ny,Nz,dy,dt*.5,outflow,false); bc();
    } else {
        bc(); sweep_z(U,Nx,Ny,Nz,dz,dt*.5,outflow,false); bc();
              sweep_x(U,Nx,Ny,Nz,dx,dt*.5,outflow,false); bc();
              sweep_y(U,Nx,Ny,Nz,dy,dt,   outflow,false); bc();
              sweep_x(U,Nx,Ny,Nz,dx,dt*.5,outflow,false); bc();
              sweep_z(U,Nx,Ny,Nz,dz,dt*.5,outflow,false); bc();
    }
    ct_apply(U,Nx,Ny,Nz,dx,dy,dz,outflow,false);
    bc();
}