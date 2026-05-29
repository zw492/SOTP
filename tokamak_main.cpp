/*
 tokamak_main.cpp
 Workflow:
   1. Solve the GS equilibrium for a named tokamak configuration (solovev_circular | ITER | ST40) using the GS solver.
   2. Map the 2D (R,Z) equilibrium onto a 3D Cartesian grid using gs_to_mhd.
   3. Apply a small (m,n) velocity perturbation using gs_perturb.
   4. Advance the full 3D ideal MHD equations (MUSCL-Hancock/HLLD/CT) with reflecting wall BCs until t_end.
   5. Write snapshots for stability analysis.
*/

#include "gs_solver.hpp"
#include "gs_to_mhd.hpp"
#include "gs_perturb.hpp"
#include "mhd3d.hpp"
#include <iostream>
#include <iomanip>
#include <string>
#include <cmath>
#include <algorithm>
#include <sstream>
extern double GAMMA;

// String formatting helpers
static std::string snap_name(const std::string& prefix, int snap,
                              const std::string& plane)
{
    std::ostringstream ss;
    ss << prefix << "_t" << std::setw(3) << std::setfill('0') << snap
       << "_" << plane << ".dat";
    return ss.str();
}

// Build GS configuration by name
static GsConfig get_gs_config(const std::string& name, int gs_N)
{
    if(name == "solovev_circular") return config_solovev_circular(gs_N);
    if(name == "ITER")             return config_iter(gs_N);
    if(name == "ST40")             return config_st40(gs_N);
    throw std::runtime_error("Unknown case: " + name
          + "  (use: solovev_circular | ITER | ST40)");
}


int main(int argc, char* argv[])
{
    const std::string cas  = (argc > 1) ? argv[1] : "solovev_circular";
    const int    m         = (argc > 2) ? std::stoi(argv[2]) : 1;
    const int    n         = (argc > 3) ? std::stoi(argv[3]) : 1;
    const double eps       = (argc > 4) ? std::stod(argv[4]) : 0.01;
    const int    N         = (argc > 5) ? std::stoi(argv[5]) : 32;
    const double t_end     = (argc > 6) ? std::stod(argv[6]) : 2.0;
    const double CFL       = 0.3;
    const int    n_out     = 20;   

    const std::string prefix = cas + "_m" + std::to_string(m)
                                    + "n" + std::to_string(n);

    std::cout << "===\n"; std::cout.flush();
    std::cout << " Tokamak MHD:\n"; std::cout.flush();
    std::cout << " Case : " << cas << "\n";
    std::cout << " Mode : (m=" << m << ", n=" << n << ")  eps=" << eps << "\n";
    std::cout << " Grid : " << N << "^3   t_end=" << t_end << "\n";
    std::cout << "===\n";

    // Solve GS equilibrium
    std::cout.flush();
    std::cout << "\n[1] Solving GS equilibrium (" << cas << ") ...\n";
    const int gs_N = 128;   
    GsConfig gs_cfg  = get_gs_config(cas, gs_N);
    GsGrid   gs_grid = make_grid(gs_cfg);
    build_mask(gs_grid, gs_cfg.bdy);
    bool gs_ok = picard_solve(gs_grid, gs_cfg);
    find_axis(gs_grid);
    compute_diagnostics(gs_grid, gs_cfg);
    std::cout << "    Picard: " << (gs_ok ? "converged [OK]" : "NOT converged [WARN]") << "\n";
    std::cout << "    psi_axis = " << gs_grid.psi_axis
              << "  R_axis = "   << gs_grid.R[gs_grid.iR_ax]
              << "  Z_axis = "   << gs_grid.Z[gs_grid.iZ_ax] << "\n";
    std::cout << "    beta_tot = " << gs_grid.beta_tot
              << "  q_axis = "     << gs_grid.q_axis << "\n";

    // Map equilibrium onto 3-D Cartesian grid
    std::cout.flush();
    std::cout << "\n[2] Mapping equilibrium to " << N << "^3 Cartesian grid ...\n";
    TokamakMhdConfig mhd_cfg = default_tokamak_config(gs_cfg, gs_grid, N);

    // Set gamma consistently with MHD solver
    GAMMA = mhd_cfg.gamma;

    const int Nx = N, Ny = N, Nz = N;
    const double Lx = mhd_cfg.Lx, Ly = mhd_cfg.Ly, Lz = mhd_cfg.Lz;
    const double dx = 2.0*Lx/Nx, dy = 2.0*Ly/Ny, dz = 2.0*Lz/Nz;

    std::cout << "    Box: Lx=" << Lx << " Ly=" << Ly << " Lz=" << Lz << " [m]\n";
    std::cout << "    Allocating " << (Nx+4) << "x" << (Ny+4) << "x" << (Nz+4)
              << " grid ...\n";

    Grid3D U(Nx, Ny, Nz);  // constructor adds +4 ghost cells internally
    double v_max = init_tokamak_from_gs(U, mhd_cfg);

    apply_bc_outflow_all(U, Nx, Ny, Nz);

    std::cout << "    Max fast speed = " << v_max << "\n";

    ct_alloc(Nx, Ny, Nz);
    ct_init_faces(U, Nx, Ny, Nz);          // cell averages, O(dx)
    ct_init_faces_tokamak(mhd_cfg, Nx, Ny, Nz);  // GS field at face centres, O(dx^2)

    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
        const double Bxo = U(i,j,k)[iBX];
        const double Byo = U(i,j,k)[iBY];
        const double Bzo = U(i,j,k)[iBZ];
        const double Bxn = 0.5*(g_BxF(i,j,k)+g_BxF(i+1,j,k));
        const double Byn = 0.5*(g_ByF(i,j,k)+g_ByF(i,j+1,k));
        const double Bzn = 0.5*(g_BzF(i,j,k)+g_BzF(i,j,k+1));
        const double dEmag = 0.5*((Bxn*Bxn + Byn*Byn + Bzn*Bzn)
                                 -(Bxo*Bxo + Byo*Byo + Bzo*Bzo));
        const double rho = std::max(U(i,j,k)[iRHO], 1e-12);
        const double mx  = U(i,j,k)[iMX];
        const double my  = U(i,j,k)[iMY];
        const double mz  = U(i,j,k)[iMZ];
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
            ++g_ctapply_repair_initial;    // initial face-B sync repair (t=0)
        }
    }

    // Vacuum solver: precompute per cell vacuum state
    const double VAC_THRESH_PROJ = 0.5;  
    // Precompute blend and vacuum (rho,p) for every physical cell.
    // rho_vac, p_vac depend on (R,Z) through the iso-Alfvenic profile in gs_to_mhd.cpp.
    std::vector<double> cell_blend((Nx+4)*(Ny+4)*(Nz+4), 0.0);
    std::vector<double> cell_rho_vac((Nx+4)*(Ny+4)*(Nz+4), mhd_cfg.rho_floor);
    std::vector<double> cell_p_vac  ((Nx+4)*(Ny+4)*(Nz+4), mhd_cfg.p_floor);
    compute_blend_mask(mhd_cfg, Nx, Ny, Nz, cell_blend);
    {
        // Snapshot initial rho and p for each vacuum cell from the current state.
        // For vacuum cells (blend < VAC_THRESH_PROJ) the perturbation has not been applied yet, so this is the true vacuum state.
        const int NNY=Ny+4, NNZ=Nz+4;
        for(int i=2;i<=Nx+1;++i) for(int j=2;j<=Ny+1;++j) for(int k=2;k<=Nz+1;++k){
            const double bl = cell_blend[i*NNY*NNZ + j*NNZ + k];
            if(bl < VAC_THRESH_PROJ){
                const State W = cons2prim(U(i,j,k));
                cell_rho_vac[i*NNY*NNZ+j*NNZ+k] = W[iRHO];
                cell_p_vac  [i*NNY*NNZ+j*NNZ+k] = W[iEN];  
            }
        }
    }
    // Wire the blend mask pointer into mhd3d_solver so floor_cell() and ct_apply() can accumulate blend-binned trigger counts.
    g_blend_ptr  = cell_blend.data();
    g_blend_NNY  = Ny+4;
    g_blend_NNZ  = Nz+4;
    std::cout << "    Proper vacuum solver: blend mask + vacuum state precomputed.\n";
    std::cout.flush();

    // Apply perturbation
    std::cout.flush();
    std::cout << "\n[3] Applying (m=" << m << ",n=" << n
              << ") perturbation  eps=" << eps << " ...\n";
    PerturbConfig pcfg = make_perturb_config(mhd_cfg, gs_grid, m, n, eps);
    pcfg.v_ref = v_max;   // use Alfven speed as reference
    apply_perturbation(U, Nx, Ny, Nz, pcfg, cell_blend.data());
    apply_bc_outflow_all(U, Nx, Ny, Nz);

    // Time integration
    std::cout << "\n[4] Running MHD simulation to t=" << t_end << " ...\n";
    std::cout.flush();

    double t = 0.0;
    int step = 0, snap = 0;
    const double dt_out    = (t_end > 0.0) ? t_end / n_out : 1.0;
    double       t_next_out = (t_end > 0.0) ? dt_out        : 1.0e30;

    write_slice_xy(U, Nx, Ny, Nz, dx, dy, dz, t, snap_name(prefix, snap, "xy"));
    write_slice_xz(U, Nx, Ny, Nz, dx, dy, dz, t, snap_name(prefix, snap, "xz"));
    write_conservation(U, Nx, Ny, Nz, dx, dy, dz, t, prefix + "_conservation.dat");
    write_divB_stats  (U, Nx, Ny, Nz, dx, dy, dz, t, prefix + "_divB.dat");
    ++snap; t_next_out = dt_out;

    // Diagnostic counters
    // rho_min cell tracker
    double rho_min_val = 1e30;
    int    rho_min_i=-1, rho_min_j=-1, rho_min_k=-1;
    double rho_min_R=-1, rho_min_Z=-1, rho_min_blend=-1;
    int    rho_min_step=-1;
    bool   rho_min_after_proj=false;  // true=found after projection, false=after sweep.

    // Helper: update rho_min tracker after each sweep or projection.
    // 'after_proj': true if called after vacuum projection, false if after sweep.
    const int NNY_dm=Ny+4, NNZ_dm=Nz+4;
    auto track_rho_min = [&](bool after_proj){
        for(int i=2;i<=Nx+1;++i) for(int j=2;j<=Ny+1;++j) for(int k=2;k<=Nz+1;++k){
            const State W = cons2prim(U(i,j,k));
            if(W[iRHO] < rho_min_val){
                rho_min_val = W[iRHO];
                rho_min_i=i; rho_min_j=j; rho_min_k=k;
                const double xi=-mhd_cfg.Lx+(i-2+0.5)*dx;
                const double yi=-mhd_cfg.Ly+(j-2+0.5)*dy;
                rho_min_R = std::sqrt(xi*xi+yi*yi);
                rho_min_Z = -mhd_cfg.Lz+(k-2+0.5)*dz;
                rho_min_blend = cell_blend[i*NNY_dm*NNZ_dm+j*NNZ_dm+k];
                rho_min_step  = step;
                rho_min_after_proj = after_proj;
            }
        }
    };


    double dt_cfl_raw     = 0.0;  // last unclipped CFL dt; updated each step
    double dt_cfl_raw_min = 1e30; // global minimum dt_cfl_raw over full run
    while(t < t_end - 1.0e-12){
        // CFL time step
        double Sx=0, Sy=0, Sz=0;
        for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
            const double sx=maxSpeed_x(U(i,j,k));
            const double sy=maxSpeed_y(U(i,j,k));
            const double sz=maxSpeed_z(U(i,j,k));
            if(!(sx==sx)||!(sy==sy)||!(sz==sz)){
                // NaN guard: fail fast
                const State W = cons2prim(U(i,j,k));
                std::cerr << "\n[ABORT] NaN at (" << i << "," << j << "," << k
                          << ") t=" << t << " step=" << step << "\n"
                          << "  rho=" << W[iRHO] << " p=" << W[iEN]
                          << " Bx=" << W[iBX] << " By=" << W[iBY] << " Bz=" << W[iBZ] << "\n";
                return 2;
            }
            Sx=std::max(Sx,sx); Sy=std::max(Sy,sy); Sz=std::max(Sz,sz);
        }
        if(!(Sx>1e-14)) Sx=1e-14;
        if(!(Sy>1e-14)) Sy=1e-14;
        if(!(Sz>1e-14)) Sz=1e-14;
        dt_cfl_raw = CFL * std::min({dx/Sx, dy/Sy, dz/Sz}); // unclipped, saved for diag
        dt_cfl_raw_min = std::min(dt_cfl_raw_min, dt_cfl_raw);   // track global minimum
        double dt = dt_cfl_raw;
        dt = std::min(dt, t_next_out - t);
        dt = std::min(dt, t_end - t);
        if(dt <= 0.0) break;

        // Strang advance with CT, reflecting-wall BC
        ct_reset_emf();
        const int p = step % 3;

        // Vacuum projection lambda (applied ONCE after the full Strang+CT step).
        // Resets ρ, v, p for vacuum cells (blend < VAC_THRESH_PROJ) to the iso-Alfvenic equilibrium, keeping the CT-updated B.
        const int NNY_vp=Ny+4, NNZ_vp=Nz+4;
        auto vac_proj = [&](){
            for(int i=2;i<=Nx+1;++i) for(int j=2;j<=Ny+1;++j) for(int k=2;k<=Nz+1;++k){
                const double bl = cell_blend[i*NNY_vp*NNZ_vp + j*NNZ_vp + k];
                if(bl < VAC_THRESH_PROJ){
                    const double rho_v = cell_rho_vac[i*NNY_vp*NNZ_vp+j*NNZ_vp+k];
                    const double p_v   = cell_p_vac  [i*NNY_vp*NNZ_vp+j*NNZ_vp+k];
                    const double Bx = U(i,j,k)[iBX];
                    const double By = U(i,j,k)[iBY];
                    const double Bz = U(i,j,k)[iBZ];
                    U(i,j,k)[iRHO] = rho_v;
                    U(i,j,k)[iMX]  = 0.0;
                    U(i,j,k)[iMY]  = 0.0;
                    U(i,j,k)[iMZ]  = 0.0;
                    U(i,j,k)[iEN]  = p_v/(GAMMA-1.0) + 0.5*(Bx*Bx+By*By+Bz*Bz);
                    U(i,j,k)[iPSI] = 0.0;
                }
            }
        };
        auto bc = [&](){ apply_bc_outflow_all(U, Nx, Ny, Nz); };

        if(p==0){
            bc(); sweep_x(U,Nx,Ny,Nz,dx,dt*.5); bc();
            sweep_y(U,Nx,Ny,Nz,dy,dt*.5);        bc();
            sweep_z(U,Nx,Ny,Nz,dz,dt);           bc();
            sweep_y(U,Nx,Ny,Nz,dy,dt*.5);        bc();
            sweep_x(U,Nx,Ny,Nz,dx,dt*.5);
        } else if(p==1){
            bc(); sweep_y(U,Nx,Ny,Nz,dy,dt*.5); bc();
            sweep_z(U,Nx,Ny,Nz,dz,dt*.5);        bc();
            sweep_x(U,Nx,Ny,Nz,dx,dt);           bc();
            sweep_z(U,Nx,Ny,Nz,dz,dt*.5);        bc();
            sweep_y(U,Nx,Ny,Nz,dy,dt*.5);
        } else {
            bc(); sweep_z(U,Nx,Ny,Nz,dz,dt*.5); bc();
            sweep_x(U,Nx,Ny,Nz,dx,dt*.5);        bc();
            sweep_y(U,Nx,Ny,Nz,dy,dt);           bc();
            sweep_x(U,Nx,Ny,Nz,dx,dt*.5);        bc();
            sweep_z(U,Nx,Ny,Nz,dz,dt*.5);
        }
        track_rho_min(false); // after sweeps, before ct_apply
        ct_apply(U,Nx,Ny,Nz,dx,dy,dz,true,false);  // outflow=true: absorbing EMF ghosts
        bc();

        // Vacuum projection: applied once after the complete Strang+CT step.
        // This is the correct timing: ct_apply has finished updating B via CT,
        // so the B values read by vac_proj are the final CT-consistent values.
        vac_proj();
        bc();
        track_rho_min(true);  

        t += dt; ++step;

        // Snapshot output
        if(t >= t_next_out - 1.0e-12){
            std::cout << "  Snap " << snap << "  t=" << t
                      << "  step=" << step << "  dt=" << dt << "\n";
            write_slice_xy(U,Nx,Ny,Nz,dx,dy,dz,t,snap_name(prefix,snap,"xy"));
            write_slice_xz(U,Nx,Ny,Nz,dx,dy,dz,t,snap_name(prefix,snap,"xz"));
            write_conservation(U,Nx,Ny,Nz,dx,dy,dz,t,prefix+"_conservation.dat");
            write_divB_stats  (U,Nx,Ny,Nz,dx,dy,dz,t,prefix+"_divB.dat");
            ++snap; t_next_out += dt_out;
        }
    }

    // Final diagnostics
    double face_divB_max=0, cell_divB_max=0;
    double rho_min_fin=1e30, rho_max_fin=-1e30;

    long long cells_b[3]={0,0,0};
    long long floor_near[3]={0,0,0}; // cells with rho < 1.01*rho_floor per band
    for(int i=2;i<=Nx+1;i++) for(int j=2;j<=Ny+1;j++) for(int k=2;k<=Nz+1;k++){
        face_divB_max=std::max(face_divB_max,std::fabs(
            (g_BxF(i+1,j,k)-g_BxF(i,j,k))/dx+
            (g_ByF(i,j+1,k)-g_ByF(i,j,k))/dy+
            (g_BzF(i,j,k+1)-g_BzF(i,j,k))/dz));
        const double db=std::fabs(
            (U(i+1,j,k)[iBX]-U(i-1,j,k)[iBX])/(2*dx)+
            (U(i,j+1,k)[iBY]-U(i,j-1,k)[iBY])/(2*dy)+
            (U(i,j,k+1)[iBZ]-U(i,j,k-1)[iBZ])/(2*dz));
        cell_divB_max=std::max(cell_divB_max,db);
        const State W=cons2prim(U(i,j,k));
        rho_min_fin=std::min(rho_min_fin,W[iRHO]);
        rho_max_fin=std::max(rho_max_fin,W[iRHO]);
        const double bl = cell_blend[i*(Ny+4)*(Nz+4)+j*(Nz+4)+k];
        const int bin = (bl < 0.5) ? 0 : (bl < 0.9) ? 1 : 2;
        cells_b[bin]++;
        if(W[iRHO] < mhd_cfg.rho_floor * 1.01) floor_near[bin]++;
    }
    const long long repair_step = g_ctapply_repair_triggers - g_ctapply_repair_initial;
    std::cout << "\nFinal diagnostics at t=" << t << ":\n";
    std::cout << "  Steps             : " << step << "\n";
    std::cout << "  Face div(B) max   : " << face_divB_max
              << "  (machine precision: exact discrete curl of A derived from GS psi)\n";
    std::cout << "  Cell div(B) max   : " << cell_divB_max << "  (informational)\n";
    std::cout << "  rho [min,max]     : [" << rho_min_fin << ", " << rho_max_fin << "]\n";
    // floor triggers
    std::cout << "  floor_cell triggers   : " << g_floor_cell_triggers
              << "  (total)\n";
    std::cout << "    blend < 0.50  (pure vac) : cells=" << cells_b[0]
              << "  floor=" << g_floor_bins[0]     
              << "  rho-at-floor=" << floor_near[0] << "\n";
    std::cout << "    0.50<=blend<0.90 (iface) : cells=" << cells_b[1]
              << "  floor=" << g_floor_bins[1]     
              << "  rho-at-floor=" << floor_near[1] << "\n";
    std::cout << "    blend >= 0.90  (plasma)  : cells=" << cells_b[2]
              << "  floor=" << g_floor_bins[2]     
              << "  rho-at-floor=" << floor_near[2] << "\n";

    // ct_apply repair: total + split initial/step + blend bins
    std::cout << "  ct_apply repair       : " << g_ctapply_repair_triggers
              << "  (total)\n";
    std::cout << "    initial face-B sync   : " << g_ctapply_repair_initial << "\n";
    std::cout << "    time-loop ct_apply    : " << repair_step << "\n";
    std::cout << "    blend < 0.50  (pure vac): repair=" << g_repair_bins[0] << "\n";
    std::cout << "    0.50<=blend<0.90 (iface): repair=" << g_repair_bins[1] << "\n";
    std::cout << "    blend >= 0.90  (plasma) : repair=" << g_repair_bins[2] << "\n";

    // rho_min cell
    if(rho_min_step >= 0){
        std::cout << "  rho_min cell          : R=" << rho_min_R
                  << "  Z=" << rho_min_Z
                  << "  blend=" << rho_min_blend
                  << "  step=" << rho_min_step
                  << (rho_min_after_proj ? "  (after proj)" : "  (after sweep)")
                  << "  rho=" << rho_min_val << "\n";
        const std::string band = (rho_min_blend<0.5)?"pure vacuum":
                                 (rho_min_blend<0.9)?"interface band":"plasma";
        std::cout << "    -> " << band << "\n";
    }

    // dt_cfl_raw
    std::cout << "  dt_cfl_raw last step  : " << (step>0 ? dt_cfl_raw : 0.0) << "\n";
    std::cout << "  dt_cfl_raw min (run)  : "
              << (dt_cfl_raw_min < 1e29 ? dt_cfl_raw_min : 0.0) << "\n";
    std::cout << "  Scheme            : MUSCL-Hancock/HLLD/CT + outflow BC + proper vacuum projection\n";

    return 0;
}