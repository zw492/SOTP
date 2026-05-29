/*
 mhd3d_hlld.cpp; HLLD Riemann solver (Miyoshi & Kusano 2005)
 GLM removed.  psi=0 throughout.  F[iBX]=0 always (CT constraint).
 Interface Bx = 0.5*(BxL+BxR).
 Direction routing: hlldFlux_y/z rotate state to x, solve, rotate back.
*/

#include "mhd3d.hpp"
#include <cmath>
#include <algorithm>

// rotate sweep direction d -> x before solve
static inline State rot_in(const State& U, int d)
{
    if(d==0) return U;
    State V=U;
    if(d==1){ std::swap(V[iMX],V[iMY]); std::swap(V[iBX],V[iBY]); }
    else    { std::swap(V[iMX],V[iMZ]); std::swap(V[iBX],V[iBZ]); }
    return V;
}
// rotate flux back
static inline State rot_out(State F, int d)
{
    if(d==0) return F;
    if(d==1){ std::swap(F[iMX],F[iMY]); std::swap(F[iBX],F[iBY]); }
    else    { std::swap(F[iMX],F[iMZ]); std::swap(F[iBX],F[iBZ]); }
    return F;
}

static State hlld_x_impl(const State& UL, const State& UR)
{
    // primitives
    auto prim=[](const State& U, double& r,double& vx,double& vy,double& vz,
                 double& Bx,double& By,double& Bz,double& p,double& pt){
        r=std::max(U[iRHO],1e-12);
        vx=U[iMX]/r; vy=U[iMY]/r; vz=U[iMZ]/r;
        Bx=U[iBX]; By=U[iBY]; Bz=U[iBZ];
        const double B2=Bx*Bx+By*By+Bz*Bz,v2=vx*vx+vy*vy+vz*vz;
        p=std::max((GAMMA-1.0)*(U[iEN]-0.5*r*v2-0.5*B2),1e-10);
        pt=p+0.5*B2;
    };
    double rL,vxL,vyL,vzL,BxL_,ByL,BzL,pL,ptL;
    double rR,vxR,vyR,vzR,BxR_,ByR,BzR,pR,ptR;
    prim(UL,rL,vxL,vyL,vzL,BxL_,ByL,BzL,pL,ptL);
    prim(UR,rR,vxR,vyR,vzR,BxR_,ByR,BzR,pR,ptR);

    const double Bx=0.5*(BxL_+BxR_);
    const double Bx2=Bx*Bx;

    // fast magnetosonic speeds
    auto cf=[&](double r,double p,double B2)->double{
        const double a2=GAMMA*p/r,vA2=B2/r,vAx2=Bx2/r,s=a2+vA2;
        return std::sqrt(std::max(0.0,0.5*s+0.5*std::sqrt(std::max(0.0,s*s-4.0*a2*vAx2))));
    };
    const double B2L=BxL_*BxL_+ByL*ByL+BzL*BzL;
    const double B2R=BxR_*BxR_+ByR*ByR+BzR*BzR;
    const double cfL=cf(rL,pL,B2L), cfR=cf(rR,pR,B2R);

    const double SL=std::min(vxL-cfL,vxR-cfR);
    const double SR=std::max(vxL+cfL,vxR+cfR);

    if(SL>=0.0){ State F=physFlux_x(UL); F[iBX]=0.0; F[iPSI]=0.0; return F; }
    if(SR<=0.0){ State F=physFlux_x(UR); F[iBX]=0.0; F[iPSI]=0.0; return F; }

    // contact speed
    const double cL=rL*(SL-vxL), cR=rR*(SR-vxR);
    const double dSM=cL-cR;
    const double SM=(ptR-ptL+cL*vxL-cR*vxR)
                   /(std::fabs(dSM)>1e-14?dSM:std::copysign(1e-14,dSM));
    const double ptS=ptL+cL*(SM-vxL);

    // outer star state
    auto ostar=[&](double rK,double vxK,double vyK,double vzK,
                   double BxK,double ByK,double BzK,double EK,
                   double SK,double ptK)->State
    {
        const double cK=rK*(SK-vxK), rKS=cK/(SK-SM);
        const double DK=cK*(SK-SM)-Bx2;
        const double eps=1e-12*(std::fabs(cK*(SK-SM))+Bx2+1.0);
        double vyKS,vzKS,ByKS,BzKS;
        if(std::fabs(DK)>eps){
            const double fc=Bx*(SM-vxK)/DK;
            vyKS=vyK-ByK*fc; vzKS=vzK-BzK*fc;
            const double bc=(cK*(SK-vxK)-Bx2)/DK;
            ByKS=ByK*bc; BzKS=BzK*bc;
        } else { vyKS=vyK; vzKS=vzK; ByKS=ByK; BzKS=BzK; }
        const double vBK=vxK*BxK+vyK*ByK+vzK*BzK;
        const double vBKS=SM*Bx+vyKS*ByKS+vzKS*BzKS;
        State US;
        US[iRHO]=rKS; US[iMX]=rKS*SM; US[iMY]=rKS*vyKS; US[iMZ]=rKS*vzKS;
        US[iBX]=Bx; US[iBY]=ByKS; US[iBZ]=BzKS; US[iPSI]=0.0;
        US[iEN]=((SK-vxK)*EK-ptK*vxK+ptS*SM+Bx*(vBK-vBKS))/(SK-SM);
        return US;
    };
    const State ULS=ostar(rL,vxL,vyL,vzL,BxL_,ByL,BzL,UL[iEN],SL,ptL);
    const State URS=ostar(rR,vxR,vyR,vzR,BxR_,ByR,BzR,UR[iEN],SR,ptR);

    // Alfven speeds
    const double sL=std::sqrt(std::max(1e-14,ULS[iRHO]));
    const double sR=std::sqrt(std::max(1e-14,URS[iRHO]));
    const double SLS=SM-std::fabs(Bx)/sL;
    const double SRS=SM+std::fabs(Bx)/sR;

    // double-star states
    const double signBx=(Bx>=0.0)?1.0:-1.0;
    const double denom=sL+sR;
    State ULSS=ULS, URSS=URS;
    if(denom>1e-14){
        const double vyLS=ULS[iMY]/ULS[iRHO],vzLS=ULS[iMZ]/ULS[iRHO];
        const double vyRS=URS[iMY]/URS[iRHO],vzRS=URS[iMZ]/URS[iRHO];
        const double ByLS=ULS[iBY],BzLS=ULS[iBZ];
        const double ByRS=URS[iBY],BzRS=URS[iBZ];
        const double vy_SS=(sL*vyLS+sR*vyRS+signBx*(ByRS-ByLS))/denom;
        const double vz_SS=(sL*vzLS+sR*vzRS+signBx*(BzRS-BzLS))/denom;
        const double By_SS=(sL*ByRS+sR*ByLS+signBx*sL*sR*(vyRS-vyLS))/denom;
        const double Bz_SS=(sL*BzRS+sR*BzLS+signBx*sL*sR*(vzRS-vzLS))/denom;
        const double vBSS=SM*Bx+vy_SS*By_SS+vz_SS*Bz_SS;

        { const double r_=ULS[iRHO];
          const double vBLS=SM*Bx+vyLS*ByLS+vzLS*BzLS;
          ULSS[iMY]=r_*vy_SS; ULSS[iMZ]=r_*vz_SS;
          ULSS[iBY]=By_SS; ULSS[iBZ]=Bz_SS; ULSS[iPSI]=0.0;
          ULSS[iEN]=ULS[iEN]-sL*signBx*(vBLS-vBSS); }

        { const double r_=URS[iRHO];
          const double vBRS=SM*Bx+vyRS*ByRS+vzRS*BzRS;
          URSS[iMY]=r_*vy_SS; URSS[iMZ]=r_*vz_SS;
          URSS[iBY]=By_SS; URSS[iBZ]=Bz_SS; URSS[iPSI]=0.0;
          URSS[iEN]=URS[iEN]+sR*signBx*(vBRS-vBSS); }
    }

    const State FL=physFlux_x(UL), FR=physFlux_x(UR);
    // HLL jump F* = FK + SK*(UK* - UK)
    auto hll=[&](const State& US,const State& UK,double SK,const State& FK)->State{
        State F; for(int v=0;v<NV3D;v++) F[v]=FK[v]+SK*(US[v]-UK[v]);
        F[iBX]=0.0; F[iPSI]=0.0; return F;
    };

    State Fout;
    if(SM>=0.0){
        if(SLS>=0.0) Fout=hll(ULS, UL, SL, FL);
        else         Fout=hll(ULSS,ULS,SLS,hll(ULS,UL,SL,FL));
    } else {
        if(SRS<=0.0) Fout=hll(URS, UR, SR, FR);
        else         Fout=hll(URSS,URS,SRS,hll(URS,UR,SR,FR));
    }
    Fout[iBX]=0.0; Fout[iPSI]=0.0;
    return Fout;
}

State hlldFlux_x(const State& UL,const State& UR){ return hlld_x_impl(UL,UR); }
State hlldFlux_y(const State& UL,const State& UR){ return rot_out(hlld_x_impl(rot_in(UL,1),rot_in(UR,1)),1); }
State hlldFlux_z(const State& UL,const State& UR){ return rot_out(hlld_x_impl(rot_in(UL,2),rot_in(UR,2)),2); }