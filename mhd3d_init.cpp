/*
 mhd3d_init.cpp

 Initial conditions for three 3D ideal MHD test cases:
 1. 3-D Orszag-Tang vortex
    Direct 3-D extension of the 2-D OT problem.
    Domain [0,1]³, periodic.  z-velocity/z-field components added so
    the problem is genuinely 3D while preserving the 2-D reference
    in the xy-plane at z=const.
    Reference: Londrillo & Del Zanna (2000) ApJ 530, 508.
 2. MHD blast wave
    Over-pressured sphere in a uniform magnetic field.
    Domain [−0.5,0.5]³, periodic.
    Reference: Londrillo & Del Zanna (2000); Stone et al. (2008) Fig 22.
 3. Circularly polarised Alfvén wave (exact solution)
    Propagates along x with frequency ω = 2π.  Because an exact
    solution exists, this test can be used for convergence order
    verification (expected order ≈ 2 with MUSCL-Hancock).
    Reference: Toth (2000) J.Comput.Phys. 161, 605 (Section 4.1).
               Mignone et al. (2007) ApJS 170, 228.
 All psi values initialised to zero.
*/

#include "mhd3d.hpp"
#include <cmath>

// 1. 3-D Orszag-Tang vortex (2.5-D extension)
void init_orszag_tang_3d(Grid3D& U, int Nx, int Ny, int Nz,
                          double dx, double dy, double dz)
{
    const double pi  = 3.14159265358979323846;
    const double B0  = 1.0 / std::sqrt(4.0*pi);
    const double rho0= 25.0/(36.0*pi);
    const double p0  =  5.0/(12.0*pi);

    for (int i=2;i<=Nx+1;i++)
    for (int j=2;j<=Ny+1;j++)
    for (int k=2;k<=Nz+1;k++){
        const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy;
        (void)dz;  
        State W;
        W[iRHO] = rho0;
        W[iMX]  = -std::sin(2.0*pi*y);
        W[iMY]  =  std::sin(2.0*pi*x);
        W[iMZ]  = 0.0;
        W[iEN]  = p0;
        W[iBX]  = -B0*std::sin(2.0*pi*y);
        W[iBY]  =  B0*std::sin(4.0*pi*x);
        W[iBZ]  = 0.0;
        W[iPSI] = 0.0;
        U(i,j,k) = prim2cons(W);
    }
}

// 2. MHD blast wave
void init_blast_wave_3d(Grid3D& U, int Nx, int Ny, int Nz,
                         double dx, double dy, double dz)
{
    const double pi   = 3.14159265358979323846;
    const double B0   = 10.0 / std::sqrt(4.0*pi);
    const double Bx0  = B0 / std::sqrt(2.0);
    const double By0  = B0 / std::sqrt(2.0);
    const double r0   = 0.1;
    const double p_in = 100.0, p_out = 1.0, rho0 = 1.0;

    for (int i=2;i<=Nx+1;i++)
    for (int j=2;j<=Ny+1;j++)
    for (int k=2;k<=Nz+1;k++){

        const double x=(i-2+0.5)*dx - 0.5;
        const double y=(j-2+0.5)*dy - 0.5;
        const double z=(k-2+0.5)*dz - 0.5;
        const double r=std::sqrt(x*x+y*y+z*z);
        const double p = (r <= r0) ? p_in : p_out;
        State W;
        W[iRHO]=rho0; W[iMX]=0.0; W[iMY]=0.0; W[iMZ]=0.0;
        W[iEN]=p; W[iBX]=Bx0; W[iBY]=By0; W[iBZ]=0.0; W[iPSI]=0.0;
        U(i,j,k)=prim2cons(W);
    }
}

// 3. Circularly polarised Alfvén wave
void init_alfven_wave_3d(Grid3D& U, int Nx, int Ny, int Nz,
                          double dx, double dy, double dz)
{
    (void)dy; (void)dz;  // x-only wave: dy,dz unused but kept for interface
    const double pi  = 3.14159265358979323846;
    const double A   = 0.1;   
    const double Bx0 = 1.0;   // background field (= Alfvén speed with ρ=1)
    const double p0  = 0.1;
    const double rho0= 1.0;

    for (int i=2;i<=Nx+1;i++)
    for (int j=2;j<=Ny+1;j++)
    for (int k=2;k<=Nz+1;k++){
        const double x = (i-2+0.5)*dx;
        const double phase = 2.0*pi*x;
        State W;
        W[iRHO] = rho0;
        W[iMX]  = 0.0;
        W[iMY]  =  A*std::sin(phase);   // right-circular polarisation
        W[iMZ]  =  A*std::cos(phase);
        W[iEN]  = p0;
        W[iBX]  = Bx0;
        W[iBY]  = -A*std::sin(phase);   // anti-parallel to v⊥ (Alfvénic)
        W[iBZ]  = -A*std::cos(phase);
        W[iPSI] = 0.0;
        U(i,j,k) = prim2cons(W);
    }
}


// ADDITIONAL TEST CASES
// Brio-Wu shock tube (Ryu-Jones variant)
// Standard 1-D shock tube run on a 3-D grid (Ny=Nz=4, trivial in y,z).
// Shock interface at x=0.5.
// Initial conditions (Brio & Wu 1988; γ=2):
//   Left:  ρ=1,     p=1,   v=(0,0,0), B=(0.75, +1, 0)
//   Right: ρ=0.125, p=0.1, v=(0,0,0), B=(0.75, -1, 0)
// Bx=0.75 is constant on both sides (div-free in 1-D: dBx/dx=0).
// γ=2 (set in main before calling this function).
// Use transmissive BC in x (apply_bc_transmissive_x).
void init_brio_wu_3d(Grid3D& U, int Nx, int Ny, int Nz,
                      double dx, double dy, double dz)
{
    (void)dy; (void)dz;  // y and z trivial
    const double Bx0 = 0.75;

    for (int i=2;i<=Nx+1;++i){
        const double x=(i-2+0.5)*dx;
        const bool left = (x < 0.5);
        const double rho = left ? 1.0   : 0.125;
        const double p   = left ? 1.0   : 0.1;
        const double By  = left ? 1.0   : -1.0;
        State W;
        W[iRHO]=rho; W[iMX]=0.0; W[iMY]=0.0; W[iMZ]=0.0;
        W[iEN]=p; W[iBX]=Bx0; W[iBY]=By; W[iBZ]=0.0; W[iPSI]=0.0;
        const State Uc=prim2cons(W);
        for (int j=2;j<=Ny+1;++j)
        for (int k=2;k<=Nz+1;++k)
            U(i,j,k)=Uc;
    }
}

// Field-loop advection
// A weak magnetic field loop (B from a vector potential Az) is advected
// at velocity vx=1 across the periodic domain.  At t=1 (one full crossing)
// the loop returns to its initial position.
// Validation: max(|B|) should be preserved (CT would preserve it exactly)
void init_field_loop_3d(Grid3D& U, int Nx, int Ny, int Nz,
                         double dx, double dy, double dz)
{
    (void)dz;
    const double A  = 0.001;
    const double r0 = 0.3;
    const double rho0=1.0, p0=1.0, vx0=1.0;

    for (int i=2;i<=Nx+1;++i)
    for (int j=2;j<=Ny+1;++j)
    for (int k=2;k<=Nz+1;++k){
        const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy;
        const double cx=x-0.5, cy=y-0.5;
        const double r=std::sqrt(cx*cx+cy*cy);
        double Bx=0.0, By=0.0;
        if (r < r0 && r > 1.0e-14){
            // B = curl(Az*z_hat): Bx = dAz/dy, By = -dAz/dx
            // Az = A*(r0-r),  dAz/dr = -A
            Bx = -A*cy/r;   // = dAz/dy = (dAz/dr)*(dr/dy) = -A*(cy/r)
            By =  A*cx/r;   // = -dAz/dx = -(-A)*(cx/r)
        }
        State W;
        W[iRHO]=rho0; W[iMX]=vx0; W[iMY]=0.0; W[iMZ]=0.0;
        W[iEN]=p0; W[iBX]=Bx; W[iBY]=By; W[iBZ]=0.0; W[iPSI]=0.0;
        U(i,j,k)=prim2cons(W);
    }

}

// Field-loop staggered face-B initialisation
// Must be called AFTER ct_init_faces (which would overwrite face B with cell averages).
// Computes face B from finite differences of Az = A*(r0-r), giving EXACT face div-B=0.
// ct_init_faces gives face div-B ~ 1 normalised for the field loop because the tiny B (0.001) amplifies any absolute error; this function fixes that.
void ct_init_faces_field_loop(int Nx, int Ny, int Nz,
                               double dx, double dy, double /*dz*/)
{
    const double A  = 0.001;
    const double r0 = 0.3;
    auto Az=[&](double x, double y)->double{
        const double cx=x-0.5, cy=y-0.5;
        const double r=std::sqrt(cx*cx+cy*cy);
        return (r < r0) ? A*(r0-r) : 0.0;
    };
    for(int i=1;i<=Nx+2;i++) for(int j=1;j<=Ny+2;j++) for(int k=1;k<=Nz+2;k++){
        const double xf=(i-2)*dx, yb=(j-2)*dy, yt=(j-1)*dy;
        g_BxF(i,j,k)=-(Az(xf,yt)-Az(xf,yb))/dy;
        const double yf=(j-2)*dy, xl=(i-2)*dx, xr=(i-1)*dx;
        g_ByF(i,j,k)=(Az(xr,yf)-Az(xl,yf))/dx;
        g_BzF(i,j,k)=0.0;
    }
}

// Kelvin-Helmholtz instability
// Two counter-flowing fluid layers separated by a shear interface at y=0.5.
// A small sinusoidal perturbation seeds the KH instability.
// Weak magnetic field along x stabilises at short wavelengths but cannot prevent the KH mode from growing at long wavelengths (v0 > vA).
void init_kh_3d(Grid3D& U, int Nx, int Ny, int Nz,
                 double dx, double dy, double dz)
{
    (void)dz;
    const double pi  = 3.14159265358979323846;
    const double p0  = 2.5;
    const double Bx0 = 0.5 / std::sqrt(2.0);
    const double v0  = 0.5;
    const double a   = 0.025;  
    const double ap  = 0.05;  
    const double A   = 0.01;   

    for (int i=2;i<=Nx+1;++i)
    for (int j=2;j<=Ny+1;++j)
    for (int k=2;k<=Nz+1;++k){
        const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy;
        // Smooth density and velocity using tanh at y=0.25 and y=0.75
        // rho: 1 → 2 at y=0.25, 2 → 1 at y=0.75
        const double rho = 1.0
            + 0.5*std::tanh((y-0.25)/a)
            - 0.5*std::tanh((y-0.75)/a);
        // vx: transitions from +v0 outside to 0 inside the shear layer
        const double vx = v0
                        - v0*std::tanh((y-0.25)/a)
                        + v0*std::tanh((y-0.75)/a);
        // Sinusoidal perturbation localised near the two interfaces
        const double vy = A * std::sin(2.0*pi*x)
            * (std::exp(-std::pow((y-0.25)/ap,2))
             + std::exp(-std::pow((y-0.75)/ap,2)));

        State W;
        W[iRHO]=rho; W[iMX]=vx; W[iMY]=vy; W[iMZ]=0.0;
        W[iEN]=p0; W[iBX]=Bx0; W[iBY]=0.0; W[iBZ]=0.0; W[iPSI]=0.0;
        U(i,j,k)=prim2cons(W);
    }
}

// MHD Rotor (3-D, z-invariant)
// Three-dimensional extension of the validated 2-D rotor.
// Initial condition is z-invariant (identical in every z-plane) so the 3-D result in any xy slice is directly comparable to the 2-D run.
void init_rotor_3d(Grid3D& U, int Nx, int Ny, int Nz,
                    double dx, double dy, double dz)
{
    (void)dz;
    const double pi  = 3.14159265358979323846;
    const double Bx0 = 5.0/std::sqrt(4.0*pi);
    const double p0  = 1.0, v0=2.0, r0=0.1, r1=0.115;

    for (int i=2;i<=Nx+1;++i)
    for (int j=2;j<=Ny+1;++j)
    for (int k=2;k<=Nz+1;++k){
        const double x=(i-2+0.5)*dx, y=(j-2+0.5)*dy;
        const double cx=x-0.5, cy=y-0.5;
        const double r=std::sqrt(cx*cx+cy*cy);
        double rho,vx,vy;
        if (r<=r0){
            rho=10.0; vx=-v0*cy/r0; vy=v0*cx/r0;
        } else if (r<r1){
            const double f=(r1-r)/(r1-r0);
            const double rs=std::max(r,1.0e-14);
            rho=1.0+9.0*f; vx=-f*v0*cy/rs; vy=f*v0*cx/rs;
        } else {
            rho=1.0; vx=0.0; vy=0.0;
        }
        State W;
        W[iRHO]=rho; W[iMX]=vx; W[iMY]=vy; W[iMZ]=0.0;
        W[iEN]=p0; W[iBX]=Bx0; W[iBY]=0.0; W[iBZ]=0.0; W[iPSI]=0.0;
        U(i,j,k)=prim2cons(W);
    }
}