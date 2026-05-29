/*
 mhd3d_physics.cpp; primitive/conserved conversions and physical fluxes
 CT in mhd3d_solver.cpp maintains nabla.B=0 by construction.
 psi always 0; CH_GLM defined here as 0.0 and never updated.
 EMF sign reference (for CT accumulation in sweeps):
   E = -v×B  (ideal MHD)
   x-sweep: F[iBY] = By*vx-Bx*vy = -Ez  =>  Ez = -F_x[iBY]
            F[iBZ] = Bz*vx-Bx*vz = +Ey  =>  Ey = +F_x[iBZ]
   y-sweep: G[iBX] = Bx*vy-By*vx = +Ez  =>  Ez = +G_y[iBX]
            G[iBZ] = Bz*vy-By*vz = -Ex  =>  Ex = -G_y[iBZ]
   z-sweep: H[iBX] = Bx*vz-Bz*vx = -Ey  =>  Ey = -H_z[iBX]
            H[iBY] = By*vz-Bz*vy = +Ex  =>  Ex = +H_z[iBY]
*/

#include "mhd3d.hpp"
#include <algorithm>

double GAMMA  = 5.0/3.0;
double CH_GLM = 0.0;   // CT replaces GLM; always zero

State prim2cons(const State& W)
{
    const double rho=W[iRHO], vx=W[iMX],vy=W[iMY],vz=W[iMZ], p=W[iEN];
    const double Bx=W[iBX],By=W[iBY],Bz=W[iBZ];
    const double E=p/(GAMMA-1.0)+0.5*rho*(vx*vx+vy*vy+vz*vz)+0.5*(Bx*Bx+By*By+Bz*Bz);
    return {rho, rho*vx,rho*vy,rho*vz, E, Bx,By,Bz, 0.0};
}

State cons2prim(const State& U)
{
    const double rho=std::max(U[iRHO],1.0e-12);
    const double vx=U[iMX]/rho, vy=U[iMY]/rho, vz=U[iMZ]/rho;
    const double Bx=U[iBX], By=U[iBY], Bz=U[iBZ];
    const double p=std::max((GAMMA-1.0)*(U[iEN]-0.5*rho*(vx*vx+vy*vy+vz*vz)
                                        -0.5*(Bx*Bx+By*By+Bz*Bz)), 1.0e-10);
    return {rho, vx,vy,vz, p, Bx,By,Bz, 0.0};
}

static inline void pq(const State& U,
    double& rho,double& vx,double& vy,double& vz,
    double& Bx, double& By,double& Bz,
    double& ptot,double& BdV)
{
    rho=std::max(U[iRHO],1.0e-12);
    vx=U[iMX]/rho; vy=U[iMY]/rho; vz=U[iMZ]/rho;
    Bx=U[iBX]; By=U[iBY]; Bz=U[iBZ];
    const double B2=Bx*Bx+By*By+Bz*Bz, v2=vx*vx+vy*vy+vz*vz;
    const double p=std::max((GAMMA-1.0)*(U[iEN]-0.5*rho*v2-0.5*B2),1.0e-10);
    ptot=p+0.5*B2; BdV=Bx*vx+By*vy+Bz*vz;
}

// x-flux: F[iBX]=0, F[iPSI]=0  (CT; Bx is normal, handled by face arrays)
State physFlux_x(const State& U)
{
    double rho,vx,vy,vz,Bx,By,Bz,ptot,BdV; pq(U,rho,vx,vy,vz,Bx,By,Bz,ptot,BdV);
    return {rho*vx,
            rho*vx*vx+ptot-Bx*Bx, rho*vx*vy-Bx*By, rho*vx*vz-Bx*Bz,
            (U[iEN]+ptot)*vx-Bx*BdV,
            0.0, By*vx-Bx*vy, Bz*vx-Bx*vz, 0.0};
}
// y-flux: G[iBY]=0, G[iPSI]=0
State physFlux_y(const State& U)
{
    double rho,vx,vy,vz,Bx,By,Bz,ptot,BdV; pq(U,rho,vx,vy,vz,Bx,By,Bz,ptot,BdV);
    return {rho*vy,
            rho*vy*vx-By*Bx, rho*vy*vy+ptot-By*By, rho*vy*vz-By*Bz,
            (U[iEN]+ptot)*vy-By*BdV,
            Bx*vy-By*vx, 0.0, Bz*vy-By*vz, 0.0};
}
// z-flux: H[iBZ]=0, H[iPSI]=0
State physFlux_z(const State& U)
{
    double rho,vx,vy,vz,Bx,By,Bz,ptot,BdV; pq(U,rho,vx,vy,vz,Bx,By,Bz,ptot,BdV);
    return {rho*vz,
            rho*vz*vx-Bz*Bx, rho*vz*vy-Bz*By, rho*vz*vz+ptot-Bz*Bz,
            (U[iEN]+ptot)*vz-Bz*BdV,
            Bx*vz-Bz*vx, By*vz-Bz*vy, 0.0, 0.0};
}

static double cfspd(double rho,double p,double B2,double Bx2)
{
    const double a2=GAMMA*p/rho, vA2=B2/rho, vAx2=Bx2/rho, s=a2+vA2;
    return std::sqrt(std::max(0.0,0.5*s+0.5*std::sqrt(std::max(0.0,s*s-4.0*a2*vAx2))));
}
double maxSpeed_x(const State& U)
{
    const double rho=std::max(U[iRHO],1e-12);
    const double vx=U[iMX]/rho,vy=U[iMY]/rho,vz=U[iMZ]/rho;
    const double Bx=U[iBX],By=U[iBY],Bz=U[iBZ];
    const double B2=Bx*Bx+By*By+Bz*Bz,v2=vx*vx+vy*vy+vz*vz;
    const double p=std::max((GAMMA-1.0)*(U[iEN]-0.5*rho*v2-0.5*B2),1e-10);
    return std::fabs(vx)+cfspd(rho,p,B2,Bx*Bx);
}
double maxSpeed_y(const State& U)
{
    const double rho=std::max(U[iRHO],1e-12);
    const double vx=U[iMX]/rho,vy=U[iMY]/rho,vz=U[iMZ]/rho;
    const double Bx=U[iBX],By=U[iBY],Bz=U[iBZ];
    const double B2=Bx*Bx+By*By+Bz*Bz,v2=vx*vx+vy*vy+vz*vz;
    const double p=std::max((GAMMA-1.0)*(U[iEN]-0.5*rho*v2-0.5*B2),1e-10);
    return std::fabs(vy)+cfspd(rho,p,B2,By*By);
}
double maxSpeed_z(const State& U)
{
    const double rho=std::max(U[iRHO],1e-12);
    const double vx=U[iMX]/rho,vy=U[iMY]/rho,vz=U[iMZ]/rho;
    const double Bx=U[iBX],By=U[iBY],Bz=U[iBZ];
    const double B2=Bx*Bx+By*By+Bz*Bz,v2=vx*vx+vy*vy+vz*vz;
    const double p=std::max((GAMMA-1.0)*(U[iEN]-0.5*rho*v2-0.5*B2),1e-10);
    return std::fabs(vz)+cfspd(rho,p,B2,Bz*Bz);
}