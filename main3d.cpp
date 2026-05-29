/*
 main3d.cpp; 3-D ideal MHD solver driver
   Flat Grid3D(Nx,Ny,Nz) constructor (1D contiguous storage).
   ct_alloc(Nx,Ny,Nz) pre-allocates CT face arrays and sweep buffers.
   ct_init_faces(...) initialises face B from initial conditions.
   Per-test Lx/Ly/Lz (not all 1.0).
   Blast wave uses outflow BC (no periodic wrap -> no corner contamination).
   No CH_GLM updates; CT replaces GLM entirely.
   No positivity floors; no apply_positivity_floor calls.
   Brio-Wu: transmissive x-BC, own Nx=256/Ny=Nz=4, Lx=1/Ly=Lz=0.015625.
   VTK output written at t_end for each test.
 Usage: ./mhd3d ot|blast|alfven|brio_wu|field_loop|kh|rotor3d
*/

#include "mhd3d.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cmath>
#include <algorithm>

static std::string snapname(const std::string& p,const std::string& s,int n)
{
    std::ostringstream ss;
    ss<<p<<"_"<<std::setw(4)<<std::setfill('0')<<n<<"_"<<s<<".dat";
    return ss.str();
}

int main(int argc, char* argv[])
{
    if(argc<2){
        std::cerr<<"Usage: "<<argv[0]<<" ot|blast|alfven|brio_wu|field_loop|kh|rotor3d\n";
        return 1;
    }
    const std::string test=argv[1];

    // Per-test parameters
    double t_end, Lx, Ly, Lz;
    int Nx, Ny, Nz, n_out=10;
    bool use_transmissive_x=false, use_outflow_all=false;

    if(test=="ot"){
        GAMMA=5./3.; t_end=0.5; Nx=Ny=Nz=64;
        Lx=1.0; Ly=1.0; Lz=1.0;  
    } else if(test=="blast"){
        GAMMA=5./3.; t_end=0.1; Nx=Ny=Nz=64;
        Lx=1.0; Ly=1.0; Lz=1.0;  
        use_outflow_all=true;     
    } else if(test=="alfven"){
        GAMMA=5./3.; t_end=1.0; Nx=Ny=Nz=64;
        Lx=1.0; Ly=1.0; Lz=1.0;   
    } else if(test=="brio_wu"){
        GAMMA=2.0; t_end=0.1; Nx=256; Ny=Nz=4;
        Lx=1.0; Ly=Lx*Ny/Nx; Lz=Lx*Nz/Nx; 
        use_transmissive_x=true;
    } else if(test=="field_loop"){
        GAMMA=5./3.; t_end=1.0; Nx=Ny=Nz=64;
        Lx=2.0; Ly=1.0; Lz=1.0;   // loop centred at (1.0,0.5,0.5); vx=1 -> transit in Lx/vx=2
    } else if(test=="kh"){
        GAMMA=5./3.; t_end=4.0; Nx=Ny=Nz=64; n_out=20;
        Lx=1.0; Ly=1.0; Lz=1.0;  
    } else if(test=="rotor3d"){
        GAMMA=1.4; t_end=0.15; Nx=Ny=Nz=64;
        Lx=1.0; Ly=1.0; Lz=1.0;  
    } else {
        std::cerr<<"Unknown test: "<<test<<"\n"; return 1;
    }

    const double dx=Lx/Nx, dy=Ly/Ny, dz=Lz/Nz;
    const double CFL=(use_transmissive_x)?0.4:0.3;
    const double dt_out=t_end/n_out;

    // Allocate flat Grid3D and CT arrays
    std::cout<<"Allocating "<<(Nx+4)<<"x"<<(Ny+4)<<"x"<<(Nz+4)
             <<" grid ("
             <<(double)(Nx+4)*(Ny+4)*(Nz+4)*NV3D*8/1e6<<" MB)...\n";

    Grid3D U(Nx,Ny,Nz);     
    ct_alloc(Nx,Ny,Nz);     

    std::cout<<"Test: "<<test<<"  gamma="<<GAMMA
             <<"  Nx="<<Nx<<" Ny="<<Ny<<" Nz="<<Nz
             <<"  Lx="<<Lx<<" Ly="<<Ly<<" Lz="<<Lz
             <<"  t_end="<<t_end<<"  CFL="<<CFL<<"\n";

    // Initialise
    if     (test=="ot"        ) init_orszag_tang_3d(U,Nx,Ny,Nz,dx,dy,dz);
    else if(test=="blast"     ) init_blast_wave_3d (U,Nx,Ny,Nz,dx,dy,dz);
    else if(test=="alfven"    ) init_alfven_wave_3d(U,Nx,Ny,Nz,dx,dy,dz);
    else if(test=="brio_wu"   ) init_brio_wu_3d    (U,Nx,Ny,Nz,dx,dy,dz);
    else if(test=="field_loop") init_field_loop_3d (U,Nx,Ny,Nz,dx,dy,dz);
    else if(test=="kh"        ) init_kh_3d         (U,Nx,Ny,Nz,dx,dy,dz);
    else                        init_rotor_3d       (U,Nx,Ny,Nz,dx,dy,dz);

    // Apply BC and initialise CT face arrays from initial condition
    if(use_outflow_all)       apply_bc_outflow_all   (U,Nx,Ny,Nz);
    else if(use_transmissive_x) apply_bc_transmissive_x(U,Nx,Ny,Nz);
    else                       apply_bc_periodic      (U,Nx,Ny,Nz);
    ct_init_faces(U,Nx,Ny,Nz);
    if(test=="field_loop"){
        ct_init_faces_field_loop(Nx,Ny,Nz,dx,dy,dz);
        // Feed staggered face-B back into cell-B so cell and face B are consistent.
        for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
            const double Bxo=U(i,j,k)[iBX], Byo=U(i,j,k)[iBY], Bzo=U(i,j,k)[iBZ];
            const double Bxn=0.5*(g_BxF(i,j,k)+g_BxF(i+1,j,k));
            const double Byn=0.5*(g_ByF(i,j,k)+g_ByF(i,j+1,k));
            const double Bzn=0.5*(g_BzF(i,j,k)+g_BzF(i,j,k+1));
            U(i,j,k)[iBX]=Bxn;
            U(i,j,k)[iBY]=Byn;
            U(i,j,k)[iBZ]=Bzn;
            U(i,j,k)[iEN]+=0.5*((Bxn*Bxn+Byn*Byn+Bzn*Bzn)
                               -(Bxo*Bxo+Byo*Byo+Bzo*Bzo));
        }
    }

    const std::string cons_file=test+"_conservation.dat";
    const std::string divB_file=test+"_divB.dat";

    // Initial snapshot
    write_slice_xy    (U,Nx,Ny,Nz,dx,dy,dz,0.0,snapname(test,"xy",0));
    write_slice_xz    (U,Nx,Ny,Nz,dx,dy,dz,0.0,snapname(test,"xz",0));
    write_conservation(U,Nx,Ny,Nz,dx,dy,dz,0.0,cons_file);
    write_divB_stats  (U,Nx,Ny,Nz,dx,dy,dz,0.0,divB_file);
    std::cout<<"  Snap 0  t=0.0\n";

    // Time loop
    double t=0.0; int step=0, snap=1;
    double t_next_out=dt_out;

    while(t < t_end-1e-14){
        double Sx=0,Sy=0,Sz=0;
        for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
            const double sx=maxSpeed_x(U(i,j,k));
            const double sy=maxSpeed_y(U(i,j,k));
            const double sz=maxSpeed_z(U(i,j,k));
            // Fail-fast: if any wave speed is NaN, dump the bad cell and abort.
            // A NaN means a cell has gone unphysical (negative pressure/density).
            if(!(sx==sx) || !(sy==sy) || !(sz==sz)){
                const State W=cons2prim(U(i,j,k));
                const double Bx=U(i,j,k)[iBX],By=U(i,j,k)[iBY],Bz=U(i,j,k)[iBZ];
                const double B2=Bx*Bx+By*By+Bz*Bz;
                const double rho=U(i,j,k)[iRHO],E=U(i,j,k)[iEN];
                const double mx=U(i,j,k)[iMX],my=U(i,j,k)[iMY],mz=U(i,j,k)[iMZ];
                const double ke=0.5*(mx*mx+my*my+mz*mz)/std::max(rho,1e-300);
                const double p=(GAMMA-1.0)*(E-ke-0.5*B2);
                std::cerr<<"\n[ABORT] NaN wave speed at cell ("
                         <<i<<","<<j<<","<<k<<") t="<<t<<"\n"
                         <<"  rho="<<rho<<"  p="<<p<<"  E="<<E<<"\n"
                         <<"  mx="<<mx<<"  my="<<my<<"  mz="<<mz<<"\n"
                         <<"  Bx="<<Bx<<"  By="<<By<<"  Bz="<<Bz<<"\n"
                         <<"  |B|^2="<<B2<<"  KE="<<ke<<"\n"
                         <<"  sx="<<sx<<"  sy="<<sy<<"  sz="<<sz<<"\n"
                         <<"  step="<<step<<"  test="<<test<<"\n";
                return 2;
            }
            Sx=std::max(Sx,sx); Sy=std::max(Sy,sy); Sz=std::max(Sz,sz);
        }
        // Floor: prevent dt=inf when field is uniform (all speeds legitimately zero)
        if(!(Sx>1e-14)) Sx=1e-14;
        if(!(Sy>1e-14)) Sy=1e-14;
        if(!(Sz>1e-14)) Sz=1e-14;
        double dt=CFL*std::min({dx/Sx,dy/Sy,dz/Sz});
        dt=std::min(dt,t_next_out-t);
        dt=std::min(dt,t_end-t);
        if(dt<=0.0) break;
        // CH_GLM not updated (CT replaces GLM)

        if(use_transmissive_x){
            // Brio-Wu: transmissive x, periodic y/z, Strang splitting
            ct_reset_emf();  // must reset each step before sweeps deposit new EMFs
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            sweep_x(U,Nx,Ny,Nz,dx,dt*0.5,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            sweep_y(U,Nx,Ny,Nz,dy,dt*0.5,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            sweep_z(U,Nx,Ny,Nz,dz,dt,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            sweep_y(U,Nx,Ny,Nz,dy,dt*0.5,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            sweep_x(U,Nx,Ny,Nz,dx,dt*0.5,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
            ct_apply(U,Nx,Ny,Nz,dx,dy,dz,false,true);
            apply_bc_transmissive_x(U,Nx,Ny,Nz);
        } else {
            advance_strang3d(U,Nx,Ny,Nz,dx,dy,dz,dt,step,use_outflow_all);
        }
        t+=dt; step++;

        if(t >= t_next_out-1e-14){
            write_slice_xy    (U,Nx,Ny,Nz,dx,dy,dz,t,snapname(test,"xy",snap));
            write_slice_xz    (U,Nx,Ny,Nz,dx,dy,dz,t,snapname(test,"xz",snap));
            write_conservation(U,Nx,Ny,Nz,dx,dy,dz,t,cons_file);
            write_divB_stats  (U,Nx,Ny,Nz,dx,dy,dz,t,divB_file);
            std::cout<<"  Snap "<<snap<<"  t="<<t
                     <<"  step="<<step<<"  dt="<<dt<<"\n";
            snap++; t_next_out+=dt_out;
        }
    }

    // Final outputs
    write_output_3d(U,Nx,Ny,Nz,dx,dy,dz,t,test+"_final_3d.dat");
    write_vtk      (U,Nx,Ny,Nz,dx,dy,dz,t,test+"_final.vtk"); 

    // Final diagnostics
    // Face div-B (should be machine precision)
    double face_divB_max=0;
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++)
        face_divB_max=std::max(face_divB_max,std::fabs(
            (g_BxF(i+1,j,k)-g_BxF(i,j,k))/dx+
            (g_ByF(i,j+1,k)-g_ByF(i,j,k))/dy+
            (g_BzF(i,j,k+1)-g_BzF(i,j,k))/dz));

    // Cell div-B (O(dx^2) from face-cell averaging)
    double max_divB=0, rho_min=1e30, rho_max=-1e30, p_min=1e30, p_max=-1e30;
    double Bmag_max=-1e30;
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
        const double db=std::fabs(
            (U(i+1,j,k)[iBX]-U(i-1,j,k)[iBX])/(2.0*dx)+
            (U(i,j+1,k)[iBY]-U(i,j-1,k)[iBY])/(2.0*dy)+
            (U(i,j,k+1)[iBZ]-U(i,j,k-1)[iBZ])/(2.0*dz));
        max_divB=std::max(max_divB,db);
        const State W=cons2prim(U(i,j,k));
        rho_min=std::min(rho_min,W[iRHO]); rho_max=std::max(rho_max,W[iRHO]);
        p_min  =std::min(p_min,  W[iEN]);   p_max  =std::max(p_max,  W[iEN]);
        Bmag_max=std::max(Bmag_max,std::sqrt(W[iBX]*W[iBX]+W[iBY]*W[iBY]+W[iBZ]*W[iBZ]));
    }
    std::cout<<"\nFinal diagnostics at t="<<t<<":\n"
             <<"  Steps       : "<<step    <<"\n"
             <<"  Face |divB| max: "<<face_divB_max<<"  (~machine eps for CT)\n"
             <<"  Cell |divB| max: "<<max_divB<<"  (informational, O(dx^2))\n"
             <<"  rho [min,max]: ["<<rho_min<<", "<<rho_max<<"]\n"
             <<"  p   [min,max]: ["<<p_min  <<", "<<p_max  <<"]\n"
             <<"  Max |B|     : "<<Bmag_max<<"\n"
             <<"  Scheme      : MUSCL-Hancock/HLLD/CT (no GLM)\n"
             <<"  floor_cell triggers   : "<<g_floor_cell_triggers<<"\n"
             <<"  ct_apply repair triggers: "<<g_ctapply_repair_triggers<<"\n"
             <<"  VTK output  : "<<test<<"_final.vtk\n";
    return 0;
}