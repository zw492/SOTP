/*
 gs_solovev.cpp; Solov'ev analytic solution for the GS equation
 For the CIRCULAR boundary case: (R-R0)2 + Z2 = r_b2
 with constant source  Delta**psi = -mu0Cp R2 - Cff:
   psi_exact(R,Z) = -mu0Cp/8 * R4  -  Cff/2 * Z2
                 + c0 + c1*R2 + c2*(R4 - 4R2Z2)
 where c0, c1, c2 are determined by psi = 0 at three boundary points:
   (R0+r_b, 0),  (R0-r_b, 0),  (R0, r_b)
 This is the standard Solov'ev equilibrium benchmark used in the plasma
 physics literature (Jardin, CMPP, CRC Press 2010, Sec. 5).
 Physical interpretation:
   p'(psi) = Cp < 0  (pressure decreasing from axis to boundary)
   FF'(psi) = Cff < 0 (toroidal current profile)
   psi > 0 inside the circle, psi = 0 on the boundary
*/

#include "gs_solver.hpp"
#include <cmath>
#include <stdexcept>

// 3x3 Gaussian elimination with partial pivoting
static void solve_3x3(double A[3][3], double b[3], double x[3])
{
    // Build augmented matrix
    double M[3][4];
    for(int i=0;i<3;i++){
        for(int j=0;j<3;j++) M[i][j]=A[i][j];
        M[i][3]=b[i];
    }
    // Forward elimination with partial pivoting
    for(int col=0; col<3; ++col){
        // Find pivot row
        int pivot = col;
        for(int row=col+1; row<3; ++row)
            if(std::fabs(M[row][col]) > std::fabs(M[pivot][col])) pivot=row;
        if(pivot != col)
            for(int k=0;k<4;k++) std::swap(M[col][k], M[pivot][k]);
        const double inv = 1.0 / M[col][col];
        for(int row=col+1; row<3; ++row){
            const double f = M[row][col] * inv;
            for(int k=col;k<4;k++) M[row][k] -= f*M[col][k];
        }
    }
    // Back substitution
    for(int i=2; i>=0; --i){
        x[i] = M[i][3];
        for(int j=i+1;j<3;j++) x[i] -= M[i][j]*x[j];
        x[i] /= M[i][i];
    }
}

// Solov'ev coefficients
SolovevCoeffs solovev_coeffs(double R0, double r_b, double Cp, double Cff)
{
    // Three boundary points on the circle (R-R0)2+Z2=r_b2
    const double Rp  = R0 + r_b;   // (R0+r_b, 0)
    const double Rm  = R0 - r_b;   // (R0-r_b, 0)
    // Third point: (R0, r_b)

    // Particular solution psi_p = -mu0Cp/8*R4 - Cff/2*Z2
    // psi = psi_p + c0*phi0 + c1*phi1 + c2*phi2
    // phi0=1, phi1=R2, phi2=R4-4R2Z2
    // Condition: psi=0 at each boundary point

    // RHS = -psi_p at each boundary point
    const double alpha = -MU0 * Cp / 8.0;  // coeff of R4 in psi_p (= +mu0|Cp|/8 > 0 if Cp<0)
    const double beta  = -Cff / 2.0;        // coeff of Z2 in psi_p (= +|Cff|/2 > 0 if Cff<0)

    // b[i] = -psi_p at boundary point i  (so that psi_exact = psi_p + homogeneous = 0 there)
    // psi_p = alpha*R^4 + beta*Z^2,  so b = -(alpha*R^4 + beta*Z^2) at each boundary pt
    double b[3];
    b[0] = -alpha * std::pow(Rp,4);                             // at (Rp,0)
    b[1] = -alpha * std::pow(Rm,4);                             // at (Rm,0)
    b[2] = -(alpha * std::pow(R0,4) + beta * r_b*r_b);          // at (R0,r_b)

    // Matrix rows: [phi0, phi1, phi2] evaluated at each boundary point
    double A[3][3];
    // Row 0: (Rp, 0)
    A[0][0]=1.0; A[0][1]=Rp*Rp; A[0][2]=std::pow(Rp,4);
    // Row 1: (Rm, 0)
    A[1][0]=1.0; A[1][1]=Rm*Rm; A[1][2]=std::pow(Rm,4);
    // Row 2: (R0, r_b)  ->  phi2=R04-4R02r_b2
    A[2][0]=1.0; A[2][1]=R0*R0; A[2][2]=R0*R0*R0*R0 - 4.0*R0*R0*r_b*r_b;

    double c[3];
    solve_3x3(A, b, c);

    // Magnetic axis: dpsi/dR|Z=0 = 0
    //   2c1*R + (4c2-mu0Cp/2)*R3 = 0
    //   R_ax2 = 2c1 / (mu0Cp/2 - 4c2)   (assuming positive value)
    // Axis: dpsi/dR = 4*(alpha+c2)*R^3 + 2*c1*R = 0  at Z=0
    // R_ax^2 = -c1 / (2*(alpha + c2))
    const double denom = 2.0*(alpha + c[2]);
    double psi_ax = 0.0;
    if(std::fabs(denom) > 1e-30){
        const double R_ax2 = -c[1] / denom;
        if(R_ax2 > 0.0){
            const double R_ax = std::sqrt(R_ax2);
            psi_ax = (alpha + c[2])*R_ax2*R_ax2
                   + c[1]*R_ax2 + c[0];  // Z=0: beta*Z^2=0, c2*(-4R^2Z^2)=0
        }
    }
    if(psi_ax <= 1e-30){
        // Fallback: sample near R0
        const double R2 = R0*R0;
        psi_ax = alpha*R2*R2 + c[0] + c[1]*R2 + c[2]*R2*R2;
    }

    return {c[0], c[1], c[2], psi_ax};
}

// Public analytic evaluation
double solovev_exact(double R, double Z,
                     double R0, double r_b,
                     double Cp, double Cff)
{
    const SolovevCoeffs cf = solovev_coeffs(R0, r_b, Cp, Cff);
    const double alpha = -MU0 * Cp / 8.0;
    const double beta  = -Cff / 2.0;
    const double R4    = R*R*R*R;
    const double R2    = R*R;
    const double Z2    = Z*Z;
    return alpha*R4 + beta*Z2
         + cf.c0 + cf.c1*R2 + cf.c2*(R4 - 4.0*R2*Z2);
}