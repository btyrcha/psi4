/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#include "sapt2p3.h"
#include "psi4/libciomr/libciomr.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libpsio/psio.hpp"
#include "psi4/libqt/qt.h"
#include "psi4/libpsi4util/PsiOutStream.h"
#include "psi4/libpsi4util/process.h"

#include <cstring>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace psi {
namespace sapt {

void SAPT2p3::exch_ind_disp30() {
    double **tAR = block_matrix(aoccA_, nvirA_);
    double **vAR = block_matrix(noccA_, nvirA_);

    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uAR Amplitudes", (char *)tAR[0], sizeof(double) * aoccA_ * nvirA_);
    psio_->read_entry(PSIF_SAPT_AMPS, "AR Exch-Ind Integrals", (char *)vAR[0], sizeof(double) * noccA_ * nvirA_);

    double ex_1 = -2.0 * C_DDOT(aoccA_ * nvirA_, tAR[0], 1, vAR[foccA_], 1);

    free_block(tAR);
    free_block(vAR);

    double **tBS = block_matrix(aoccB_, nvirB_);
    double **vBS = block_matrix(noccB_, nvirB_);

    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uBS Amplitudes", (char *)tBS[0], sizeof(double) * aoccB_ * nvirB_);
    psio_->read_entry(PSIF_SAPT_AMPS, "BS Exch-Ind Integrals", (char *)vBS[0], sizeof(double) * noccB_ * nvirB_);

    double ex_2 = -2.0 * C_DDOT(aoccB_ * nvirB_, tBS[0], 1, vBS[foccB_], 1);

    free_block(tBS);
    free_block(vBS);

    double **tARBS = block_matrix(aoccA_ * nvirA_, aoccB_ * nvirB_);
    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uARBS Amplitudes", (char *)tARBS[0],
                      sizeof(double) * aoccA_ * nvirA_ * aoccB_ * nvirB_);

    double **vARBS = block_matrix(noccA_ * nvirA_, noccB_ * nvirB_);
    psio_->read_entry(PSIF_SAPT_AMPS, "Exch-Disp V_ARBS", (char *)vARBS[0],
                      sizeof(double) * noccA_ * nvirA_ * noccB_ * nvirB_);

    double ex_3 = 0.0;

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            int aarr = (a + foccA_) * nvirA_ + r;
            ex_3 -= 2.0 * C_DDOT(aoccB_ * nvirB_, &(vARBS[aarr][foccB_ * nvirB_]), 1, tARBS[ar], 1);
        }
    }

    free_block(tARBS);
    free_block(vARBS);

    double **sAR = block_matrix(aoccA_, nvirA_);
    double **sBS = block_matrix(aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++) {
            sAR[a][r] = wBAR_[a + foccA_][r] / (evalsA_[a + foccA_] - evalsA_[r + noccA_]);
        }
    }

    for (int b = 0; b < aoccB_; b++) {
        for (int s = 0; s < nvirB_; s++) {
            sBS[b][s] = wABS_[b + foccB_][s] / (evalsB_[b + foccB_] - evalsB_[s + noccB_]);
        }
    }

    double ex_4 = exch_ind_disp30_21(sAR);
    double ex_5 = exch_ind_disp30_12(sBS);

    free_block(sAR);
    free_block(sBS);

    e_exch_ind_disp30_ = ex_1 + ex_2 + ex_3 + ex_4 + ex_5;

    if (debug_) {
        outfile->Printf("\n    Exch-Ind-Disp_1     = %18.12lf [Eh]\n", ex_1);
        outfile->Printf("    Exch-Ind-Disp_2     = %18.12lf [Eh]\n", ex_2);
        outfile->Printf("    Exch-Ind-Disp_3     = %18.12lf [Eh]\n", ex_3);
        outfile->Printf("    Exch-Ind-Disp_4     = %18.12lf [Eh]\n", ex_4);
        outfile->Printf("    Exch-Ind-Disp_5     = %18.12lf [Eh]\n", ex_5);
    }
    if (print_) {
        outfile->Printf("    Exch-Ind-Disp30     = %18.12lf [Eh]\n", e_exch_ind_disp30_);
    }
}

double SAPT2p3::exch_ind_disp30_21(double **sAR) {
    double energy = 0.0;

    double **tARBS = block_matrix(aoccA_ * nvirA_, aoccB_ * nvirB_);
    psio_->read_entry(PSIF_SAPT_AMPS, "tARBS Amplitudes", (char *)tARBS[0],
                      sizeof(double) * aoccA_ * nvirA_ * aoccB_ * nvirB_);

    double **tAS_RB = block_matrix(nvirA_, aoccB_);
    double **tRB_AS = block_matrix(aoccA_, nvirB_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            for (int b = 0, bs = 0; b < aoccB_; b++) {
                for (int s = 0; s < nvirB_; s++, bs++) {
                    tAS_RB[r][b] += tARBS[ar][bs] * sAB_[a + foccA_][s + noccB_];
                    tRB_AS[a][s] += tARBS[ar][bs] * sAB_[r + noccA_][b + foccB_];
                }
            }
        }
    }

    double **B_p_AR = get_AR_ints(1, foccA_);
    double **B_p_RB = get_RB_ints(1, foccB_);

    double **xRS = block_matrix(nvirA_, nvirB_);
    double **C_p_AS = block_matrix(aoccA_ * nvirB_, ndf_ + 3);

    C_DGEMM('T', 'N', nvirA_, nvirB_, aoccA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[foccA_][noccB_]), nmoB_, 0.0,
            &(xRS[0][0]), nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', nvirB_, (ndf_ + 3), nvirA_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_AR[a * nvirA_][0]), (ndf_ + 3),
                0.0, &(C_p_AS[a * nvirB_][0]), (ndf_ + 3));
    }

    double **xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, ndf_ + 3, 1.0, &(B_p_RB[0][0]), ndf_ + 3, &(C_p_AS[a * nvirB_][0]),
                ndf_ + 3, 0.0, &(xRBS[0][0]), nvirB_);
        energy += C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xRBS);
    free_block(C_p_AS);

    double **B_p_AB = block_matrix(aoccA_ * aoccB_, ndf_ + 3);
    double **C_p_AB = block_matrix(aoccA_ * aoccB_, ndf_ + 3);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', aoccB_, ndf_ + 3, nvirA_, 1.0, &(tAS_RB[0][0]), aoccB_, &(B_p_AR[a * nvirA_][0]), ndf_ + 3,
                0.0, &(B_p_AB[a * aoccB_][0]), ndf_ + 3);
    }

    C_DGEMM('N', 'N', aoccA_, aoccB_ * (ndf_ + 3), nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(B_p_RB[0][0]),
            aoccB_ * (ndf_ + 3), 0.0, &(C_p_AB[0][0]), aoccB_ * (ndf_ + 3));

    energy += C_DDOT(aoccA_ * aoccB_ * (ndf_ + 3), B_p_AB[0], 1, C_p_AB[0], 1);

    free_block(B_p_AB);
    free_block(C_p_AB);

    double *X = init_array((ndf_ + 3));
    double *Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, sAR[0], 1, 0.0, X, 1);

    C_DGEMV('t', nvirA_ * aoccB_, ndf_ + 3, 1.0, &(B_p_RB[0][0]), ndf_ + 3, tAS_RB[0], 1, 0.0, Y, 1);

    energy -= 2.0 * C_DDOT(ndf_ + 3, X, 1, Y, 1);

    free(X);
    free(Y);

    double **C_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('T', 'N', nvirB_, ndf_ + 3, nvirA_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_RB[b][0]), aoccB_ * (ndf_ + 3),
                0.0, &(C_p_BS[b * nvirB_][0]), ndf_ + 3);
    }

    double **T_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T BS Intermediates", (char *)T_p_BS[0],
                      sizeof(double) * aoccB_ * nvirB_ * (ndf_ + 3));

    energy -= 2.0 * C_DDOT(aoccB_ * nvirB_ * (ndf_ + 3), C_p_BS[0], 1, T_p_BS[0], 1);

    free_block(xRS);
    free_block(B_p_RB);
    free_block(C_p_BS);
    free_block(T_p_BS);

    double **B_p_BS = get_BS_ints(1);

    double **xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'N', aoccA_, aoccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAB[0][0]), aoccB_);

    C_p_AS = block_matrix(aoccA_ * nvirB_, ndf_ + 3);
    double **C_p_RB = block_matrix(aoccB_ * nvirA_, ndf_ + 3);

    for (int r = 0; r < nvirA_; r++) {
        C_DGEMM('T', 'N', aoccB_, ndf_ + 3, aoccA_, 1.0, &(xAB[0][0]), aoccB_, &(B_p_AR[r][0]), nvirA_ * (ndf_ + 3),
                0.0, &(C_p_RB[r * aoccB_][0]), ndf_ + 3);
    }

    C_DGEMM('N', 'N', aoccA_, nvirB_ * (ndf_ + 3), noccB_, 1.0, &(sAB_[foccA_][0]), nmoB_, &(B_p_BS[0][0]),
            nvirB_ * (ndf_ + 3), 0.0, &(C_p_AS[0][0]), nvirB_ * (ndf_ + 3));

    xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, ndf_ + 3, 1.0, &(C_p_RB[0][0]), ndf_ + 3, &(C_p_AS[a * nvirB_][0]),
                ndf_ + 3, 0.0, &(xRBS[0][0]), nvirB_);
        energy -= C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xAB);
    free_block(xRBS);
    free_block(C_p_AS);
    free_block(C_p_RB);

    double **xRB = block_matrix(nvirA_, noccB_);

    C_DGEMM('T', 'N', nvirA_, noccB_, aoccA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[foccA_][0]), nmoB_, 0.0, &(xRB[0][0]),
            noccB_);

    B_p_AB = block_matrix(aoccA_ * noccB_, ndf_ + 3);
    C_p_AB = block_matrix(aoccA_ * noccB_, ndf_ + 3);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', noccB_, ndf_ + 3, nvirA_, 1.0, &(xRB[0][0]), noccB_, &(B_p_AR[a * nvirA_][0]), ndf_ + 3, 0.0,
                &(B_p_AB[a * noccB_][0]), ndf_ + 3);
    }

    for (int b = 0; b < noccB_; b++) {
        C_DGEMM('N', 'N', aoccA_, ndf_ + 3, nvirB_, 1.0, &(tRB_AS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]), ndf_ + 3,
                0.0, &(C_p_AB[b][0]), noccB_ * (ndf_ + 3));
    }

    energy -= C_DDOT(aoccA_ * noccB_ * (ndf_ + 3), B_p_AB[0], 1, C_p_AB[0], 1);

    free_block(xRB);
    free_block(B_p_AB);
    free_block(C_p_AB);

    double **xAR = block_matrix(aoccA_, nvirA_);

    C_DGEMM('N', 'T', aoccA_, nvirA_, noccB_, 1.0, &(sAB_[foccA_][0]), nmoB_, &(sAB_[noccA_][0]), nmoB_, 0.0,
            &(xAR[0][0]), nvirA_);

    double **xAA = block_matrix(aoccA_, aoccA_);

    C_DGEMM('N', 'T', aoccA_, aoccA_, nvirA_, 1.0, &(xAR[0][0]), nvirA_, &(sAR[0][0]), nvirA_, 0.0, &(xAA[0][0]),
            aoccA_);

    double **xRR = block_matrix(nvirA_, nvirA_);

    C_DGEMM('T', 'N', nvirA_, nvirA_, aoccA_, 1.0, &(xAR[0][0]), nvirA_, &(sAR[0][0]), nvirA_, 0.0, &(xRR[0][0]),
            nvirA_);

    double **C_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);

    C_DGEMM('N', 'N', aoccA_, nvirA_ * (ndf_ + 3), aoccA_, 1.0, &(xAA[0][0]), aoccA_, &(B_p_AR[0][0]),
            nvirA_ * (ndf_ + 3), 0.0, &(C_p_AR[0][0]), nvirA_ * (ndf_ + 3));

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'N', nvirA_, ndf_ + 3, nvirA_, 1.0, &(xRR[0][0]), nvirA_, &(B_p_AR[a * nvirA_][0]), ndf_ + 3, 1.0,
                &(C_p_AR[a * nvirA_][0]), ndf_ + 3);
    }

    double **T_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T AR Intermediates", (char *)T_p_AR[0],
                      sizeof(double) * aoccA_ * nvirA_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccA_ * nvirA_ * (ndf_ + 3), C_p_AR[0], 1, T_p_AR[0], 1);

    free_block(xAR);
    free_block(xAA);
    free_block(xRR);
    free_block(C_p_AR);
    free_block(T_p_AR);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'N', aoccA_, aoccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAB[0][0]), aoccB_);

    double **xBB = block_matrix(aoccB_, noccB_);

    C_DGEMM('T', 'N', aoccB_, noccB_, aoccA_, 1.0, &(xAB[0][0]), aoccB_, &(sAB_[foccA_][0]), nmoB_, 0.0, &(xBB[0][0]),
            noccB_);

    T_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T BS Intermediates", (char *)T_p_BS[0],
                      sizeof(double) * aoccB_ * nvirB_ * (ndf_ + 3));

    C_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);

    C_DGEMM('N', 'N', aoccB_, nvirB_ * (ndf_ + 3), noccB_, 1.0, &(xBB[0][0]), noccB_, &(B_p_BS[0][0]),
            nvirB_ * (ndf_ + 3), 0.0, &(C_p_BS[0][0]), nvirB_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccB_ * nvirB_ * (ndf_ + 3), C_p_BS[0], 1, T_p_BS[0], 1);

    free_block(xAB);
    free_block(xBB);
    free_block(C_p_BS);
    free_block(T_p_BS);

    double **xBS = block_matrix(noccB_, nvirB_);

    C_DGEMM('T', 'N', noccB_, nvirB_, aoccA_, 1.0, &(sAB_[foccA_][0]), nmoB_, &(tRB_AS[0][0]), nvirB_, 0.0,
            &(xBS[0][0]), nvirB_);

    X = init_array((ndf_ + 3));
    Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, sAR[0], 1, 0.0, X, 1);

    C_DGEMV('t', noccB_ * nvirB_, ndf_ + 3, 1.0, &(B_p_BS[0][0]), ndf_ + 3, xBS[0], 1, 0.0, Y, 1);

    energy += 2.0 * C_DDOT((ndf_ + 3), X, 1, Y, 1);

    free(X);
    free(Y);
    free_block(xBS);
    free_block(B_p_BS);

    double **B_p_BB = get_BB_ints(1, 0, foccB_);

    xAB = block_matrix(aoccA_, noccB_);

    C_DGEMM('N', 'N', aoccA_, noccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][0]), nmoB_, 0.0, &(xAB[0][0]),
            noccB_);

    B_p_AB = block_matrix(aoccA_ * aoccB_, (ndf_ + 3));

    C_DGEMM('N', 'N', aoccA_, aoccB_ * (ndf_ + 3), noccB_, 1.0, &(xAB[0][0]), noccB_, &(B_p_BB[0][0]),
            aoccB_ * (ndf_ + 3), 0.0, &(B_p_AB[0][0]), aoccB_ * (ndf_ + 3));

    xRB = block_matrix(nvirA_, aoccB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_, aoccB_, ndf_ + 3, 1.0, &(B_p_AR[a * nvirA_][0]), ndf_ + 3, &(B_p_AB[a * aoccB_][0]),
                (ndf_ + 3), 1.0, &(xRB[0][0]), aoccB_);
    }

    energy -= C_DDOT(nvirA_ * aoccB_, xRB[0], 1, tAS_RB[0], 1);

    free_block(xAB);
    free_block(xRB);
    free_block(B_p_AB);

    xRS = block_matrix(nvirA_, nvirB_);

    C_DGEMM('T', 'N', nvirA_, nvirB_, aoccA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[foccA_][noccB_]), nmoB_, 0.0,
            &(xRS[0][0]), nvirB_);

    C_p_AS = block_matrix(aoccA_ * nvirB_, ndf_ + 3);
    C_p_RB = block_matrix(aoccB_ * nvirA_, ndf_ + 3);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', nvirB_, (ndf_ + 3), nvirA_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_AR[a * nvirA_][0]), ndf_ + 3,
                0.0, &(C_p_AS[a * nvirB_][0]), ndf_ + 3);
    }

    C_DGEMM('N', 'N', nvirA_, aoccB_ * (ndf_ + 3), noccB_, 1.0, &(sAB_[noccA_][0]), nmoB_, &(B_p_BB[0][0]),
            aoccB_ * (ndf_ + 3), 0.0, &(C_p_RB[0][0]), aoccB_ * (ndf_ + 3));

    xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, ndf_ + 3, 1.0, &(C_p_RB[0][0]), ndf_ + 3, &(C_p_AS[a * nvirB_][0]),
                ndf_ + 3, 0.0, &(xRBS[0][0]), nvirB_);
        energy -= C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xRS);
    free_block(xRBS);
    free_block(B_p_BB);
    free_block(C_p_AS);
    free_block(C_p_RB);

    B_p_BB = get_BB_ints(1, foccB_, 0);

    xAB = block_matrix(aoccA_, noccB_);

    C_DGEMM('N', 'N', aoccA_, noccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][0]), nmoB_, 0.0, &(xAB[0][0]),
            noccB_);

    xBS = block_matrix(noccB_, nvirB_);

    C_DGEMM('T', 'N', noccB_, nvirB_, aoccA_, 1.0, &(xAB[0][0]), noccB_, &(sAB_[foccA_][noccB_]), nmoB_, 0.0,
            &(xBS[0][0]), nvirB_);

    C_p_BS = block_matrix(aoccB_ * nvirB_, (ndf_ + 3));

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('T', 'N', nvirB_, ndf_ + 3, noccB_, 1.0, &(xBS[0][0]), nvirB_, &(B_p_BB[b * noccB_][0]), ndf_ + 3, 0.0,
                &(C_p_BS[b * nvirB_][0]), ndf_ + 3);
    }

    T_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T BS Intermediates", (char *)T_p_BS[0],
                      sizeof(double) * aoccB_ * nvirB_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccB_ * nvirB_ * (ndf_ + 3), C_p_BS[0], 1, T_p_BS[0], 1);

    free_block(xAB);
    free_block(xBS);
    free_block(C_p_BS);
    free_block(T_p_BS);

    X = init_array(ndf_ + 3);

    C_DGEMV('t', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, sAR[0], 1, 0.0, X, 1);

    xBB = block_matrix(aoccB_, noccB_);

    C_DGEMV('n', aoccB_ * noccB_, ndf_ + 3, 1.0, &(B_p_BB[0][0]), ndf_ + 3, X, 1, 0.0, xBB[0], 1);

    xRB = block_matrix(nvirA_, aoccB_);

    C_DGEMM('N', 'T', nvirA_, aoccB_, noccB_, 1.0, &(sAB_[noccA_][0]), nmoB_, &(xBB[0][0]), noccB_, 0.0, &(xRB[0][0]),
            aoccB_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            for (int b = 0; b < aoccB_; b++) {
                energy += 2.0 * xRB[r][b] * C_DDOT(nvirB_, &(tARBS[ar][b * nvirB_]), 1, &(sAB_[a + foccA_][noccB_]), 1);
            }
        }
    }

    free(X);
    free_block(xBB);
    free_block(xRB);
    free_block(B_p_BB);

    xAR = block_matrix(aoccA_, nvirA_);

    C_DGEMV('n', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, diagBB_, 1, 0.0, xAR[0], 1);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'N', aoccA_, aoccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAB[0][0]), aoccB_);

    xRB = block_matrix(nvirA_, aoccB_);

    C_DGEMM('T', 'N', nvirA_, aoccB_, aoccA_, 1.0, &(xAR[0][0]), nvirA_, &(xAB[0][0]), aoccB_, 0.0, &(xRB[0][0]),
            aoccB_);

    energy += 2.0 * C_DDOT(nvirA_ * aoccB_, xRB[0], 1, tAS_RB[0], 1);

    free_block(xAB);
    free_block(xRB);

    xAA = block_matrix(aoccA_, aoccA_);

    C_DGEMM('N', 'T', aoccA_, aoccA_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(xAR[0][0]), nvirA_, 0.0, &(xAA[0][0]),
            aoccA_);

    double **xAS = block_matrix(aoccA_, nvirB_);

    C_DGEMM('T', 'N', aoccA_, nvirB_, aoccA_, 1.0, &(xAA[0][0]), aoccA_, &(sAB_[foccA_][noccB_]), nmoB_, 0.0,
            &(xAS[0][0]), nvirB_);

    energy += 2.0 * C_DDOT(aoccA_ * nvirB_, xAS[0], 1, tRB_AS[0], 1);

    free_block(xAR);
    free_block(xAA);
    free_block(xAS);

    xAR = block_matrix(aoccA_, nvirA_);

    C_DGEMM('N', 'T', aoccA_, nvirA_, noccB_, 1.0, &(sAB_[foccA_][0]), nmoB_, &(sAB_[noccA_][0]), nmoB_, 0.0,
            &(xAR[0][0]), nvirA_);

    T_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T AR Intermediates", (char *)T_p_AR[0],
                      sizeof(double) * aoccA_ * nvirA_ * (ndf_ + 3));

    X = init_array((ndf_ + 3));
    Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, sAR[0], 1, 0.0, X, 1);

    C_DGEMV('t', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(T_p_AR[0][0]), ndf_ + 3, xAR[0], 1, 0.0, Y, 1);

    energy -= 4.0 * C_DDOT(ndf_ + 3, X, 1, Y, 1);

    free(X);
    free(Y);
    free_block(xAR);
    free_block(T_p_AR);

    xAR = block_matrix(aoccA_, nvirA_);

    C_DGEMV('n', aoccA_ * nvirA_, ndf_ + 3, 1.0, &(B_p_AR[0][0]), ndf_ + 3, diagBB_, 1, 0.0, xAR[0], 1);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'N', aoccA_, aoccB_, nvirA_, 1.0, &(sAR[0][0]), nvirA_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAB[0][0]), aoccB_);

    xBS = block_matrix(aoccB_, nvirB_);

    C_DGEMM('T', 'N', aoccB_, nvirB_, aoccA_, 1.0, &(xAB[0][0]), aoccB_, &(sAB_[foccA_][noccB_]), nmoB_, 0.0,
            &(xBS[0][0]), nvirB_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            energy -= 4.0 * xAR[a][r] * C_DDOT(aoccB_ * nvirB_, &(tARBS[ar][0]), 1, &(xBS[0][0]), 1);
        }
    }

    free_block(tRB_AS);
    free_block(tAS_RB);
    free_block(xAR);
    free_block(xAB);
    free_block(xBS);
    free_block(B_p_AR);
    free_block(tARBS);

    return (2.0 * energy);
}

double SAPT2p3::exch_ind_disp30_12(double **sBS) {
    double energy = 0.0;

    double **tARBS = block_matrix(aoccA_ * nvirA_, aoccB_ * nvirB_);
    psio_->read_entry(PSIF_SAPT_AMPS, "tARBS Amplitudes", (char *)tARBS[0],
                      sizeof(double) * aoccA_ * nvirA_ * aoccB_ * nvirB_);

    double **tAS_RB = block_matrix(nvirA_, aoccB_);
    double **tRB_AS = block_matrix(aoccA_, nvirB_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            for (int b = 0, bs = 0; b < aoccB_; b++) {
                for (int s = 0; s < nvirB_; s++, bs++) {
                    tAS_RB[r][b] += tARBS[ar][bs] * sAB_[a + foccA_][s + noccB_];
                    tRB_AS[a][s] += tARBS[ar][bs] * sAB_[r + noccA_][b + foccB_];
                }
            }
        }
    }

    double **B_p_BS = get_BS_ints(1, foccB_);
    double **B_p_AS = get_AS_ints(1, foccA_);

    double **xRS = block_matrix(nvirA_, nvirB_);
    double **C_p_RB = block_matrix(nvirA_ * aoccB_, ndf_ + 3);

    C_DGEMM('N', 'N', nvirA_, nvirB_, aoccB_, 1.0, &(sAB_[noccA_][foccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xRS[0][0]), nvirB_);

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'N', nvirA_, (ndf_ + 3), nvirB_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]), (ndf_ + 3),
                0.0, &(C_p_RB[b][0]), aoccB_ * (ndf_ + 3));
    }

    double **xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, (ndf_ + 3), 1.0, &(C_p_RB[0][0]), (ndf_ + 3),
                &(B_p_AS[a * nvirB_][0]), (ndf_ + 3), 0.0, &(xRBS[0][0]), nvirB_);
        energy += C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xRBS);
    free_block(C_p_RB);

    double **B_p_AB = block_matrix(aoccA_ * aoccB_, (ndf_ + 3));
    double **C_p_AB = block_matrix(aoccA_ * aoccB_, (ndf_ + 3));

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'N', aoccA_, (ndf_ + 3), nvirB_, 1.0, &(tRB_AS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]),
                (ndf_ + 3), 0.0, &(B_p_AB[b][0]), aoccB_ * (ndf_ + 3));
    }

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'N', aoccB_, (ndf_ + 3), nvirB_, 1.0, &(sBS[0][0]), nvirB_, &(B_p_AS[a * nvirB_][0]), (ndf_ + 3),
                0.0, &(C_p_AB[a * aoccB_][0]), (ndf_ + 3));
    }

    energy += C_DDOT(aoccA_ * aoccB_ * (ndf_ + 3), B_p_AB[0], 1, C_p_AB[0], 1);

    free_block(B_p_AB);
    free_block(C_p_AB);

    double *X = init_array((ndf_ + 3));
    double *Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), sBS[0], 1, 0.0, X, 1);

    C_DGEMV('t', aoccA_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_AS[0][0]), (ndf_ + 3), tRB_AS[0], 1, 0.0, Y, 1);

    energy -= 2.0 * C_DDOT((ndf_ + 3), X, 1, Y, 1);

    free(X);
    free(Y);

    double **C_p_AR = block_matrix(aoccA_ * nvirA_, (ndf_ + 3));

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'N', nvirA_, (ndf_ + 3), nvirB_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_AS[a * nvirB_][0]), (ndf_ + 3),
                0.0, &(C_p_AR[a * nvirA_][0]), (ndf_ + 3));
    }

    double **T_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T AR Intermediates", (char *)T_p_AR[0],
                      sizeof(double) * aoccA_ * nvirA_ * (ndf_ + 3));

    energy -= 2.0 * C_DDOT(aoccA_ * nvirA_ * (ndf_ + 3), C_p_AR[0], 1, T_p_AR[0], 1);

    free_block(xRS);
    free_block(B_p_AS);
    free_block(C_p_AR);
    free_block(T_p_AR);

    double **B_p_AR = get_AR_ints(1);

    double **xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'T', aoccA_, aoccB_, nvirB_, 1.0, &(sAB_[foccA_][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xAB[0][0]), aoccB_);

    double **C_p_AS = block_matrix(aoccA_ * nvirB_, (ndf_ + 3));
    C_p_RB = block_matrix(aoccB_ * nvirA_, (ndf_ + 3));

    C_DGEMM('N', 'N', aoccA_, nvirB_ * (ndf_ + 3), aoccB_, 1.0, &(xAB[0][0]), aoccB_, &(B_p_BS[0][0]),
            nvirB_ * (ndf_ + 3), 0.0, &(C_p_AS[0][0]), nvirB_ * (ndf_ + 3));

    for (int r = 0; r < nvirA_; r++) {
        C_DGEMM('T', 'N', aoccB_, (ndf_ + 3), noccA_, 1.0, &(sAB_[0][foccB_]), nmoB_, &(B_p_AR[r][0]),
                nvirA_ * (ndf_ + 3), 0.0, &(C_p_RB[r * aoccB_][0]), (ndf_ + 3));
    }

    xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, (ndf_ + 3), 1.0, &(C_p_RB[0][0]), (ndf_ + 3),
                &(C_p_AS[a * nvirB_][0]), (ndf_ + 3), 0.0, &(xRBS[0][0]), nvirB_);
        energy -= C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xAB);
    free_block(xRBS);
    free_block(C_p_AS);
    free_block(C_p_RB);

    double **xAS = block_matrix(noccA_, nvirB_);

    C_DGEMM('N', 'N', noccA_, nvirB_, aoccB_, 1.0, &(sAB_[0][foccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0, &(xAS[0][0]),
            nvirB_);

    B_p_AB = block_matrix(noccA_ * aoccB_, (ndf_ + 3));
    C_p_AB = block_matrix(noccA_ * aoccB_, (ndf_ + 3));

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'N', noccA_, (ndf_ + 3), nvirB_, 1.0, &(xAS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]), (ndf_ + 3),
                0.0, &(B_p_AB[b][0]), aoccB_ * (ndf_ + 3));
    }

    for (int a = 0; a < noccA_; a++) {
        C_DGEMM('T', 'N', aoccB_, (ndf_ + 3), nvirA_, 1.0, &(tAS_RB[0][0]), aoccB_, &(B_p_AR[a * nvirA_][0]),
                (ndf_ + 3), 0.0, &(C_p_AB[a * aoccB_][0]), (ndf_ + 3));
    }

    energy -= C_DDOT(noccA_ * aoccB_ * (ndf_ + 3), B_p_AB[0], 1, C_p_AB[0], 1);

    free_block(xAS);
    free_block(B_p_AB);
    free_block(C_p_AB);

    double **xBS = block_matrix(aoccB_, nvirB_);

    C_DGEMM('T', 'N', aoccB_, nvirB_, noccA_, 1.0, &(sAB_[0][foccB_]), nmoB_, &(sAB_[0][noccB_]), nmoB_, 0.0,
            &(xBS[0][0]), nvirB_);

    double **xBB = block_matrix(aoccB_, aoccB_);

    C_DGEMM('N', 'T', aoccB_, aoccB_, nvirB_, 1.0, &(xBS[0][0]), nvirB_, &(sBS[0][0]), nvirB_, 0.0, &(xBB[0][0]),
            aoccB_);

    double **xSS = block_matrix(nvirB_, nvirB_);

    C_DGEMM('T', 'N', nvirB_, nvirB_, aoccB_, 1.0, &(xBS[0][0]), nvirB_, &(sBS[0][0]), nvirB_, 0.0, &(xSS[0][0]),
            nvirB_);

    double **C_p_BS = block_matrix(aoccB_ * nvirB_, (ndf_ + 3));

    C_DGEMM('N', 'N', aoccB_, nvirB_ * (ndf_ + 3), aoccB_, 1.0, &(xBB[0][0]), aoccB_, &(B_p_BS[0][0]),
            nvirB_ * (ndf_ + 3), 0.0, &(C_p_BS[0][0]), nvirB_ * (ndf_ + 3));

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'N', nvirB_, (ndf_ + 3), nvirB_, 1.0, &(xSS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]), (ndf_ + 3),
                1.0, &(C_p_BS[b * nvirB_][0]), (ndf_ + 3));
    }

    double **T_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T BS Intermediates", (char *)T_p_BS[0],
                      sizeof(double) * aoccB_ * nvirB_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccB_ * nvirB_ * (ndf_ + 3), C_p_BS[0], 1, T_p_BS[0], 1);

    free_block(xBS);
    free_block(xBB);
    free_block(xSS);
    free_block(C_p_BS);
    free_block(T_p_BS);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'T', aoccA_, aoccB_, nvirB_, 1.0, &(sAB_[foccA_][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xAB[0][0]), aoccB_);

    double **xAA = block_matrix(aoccA_, noccA_);

    C_DGEMM('N', 'T', aoccA_, noccA_, aoccB_, 1.0, &(xAB[0][0]), aoccB_, &(sAB_[0][foccB_]), nmoB_, 0.0, &(xAA[0][0]),
            noccA_);

    T_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T AR Intermediates", (char *)T_p_AR[0],
                      sizeof(double) * aoccA_ * nvirA_ * (ndf_ + 3));

    C_p_AR = block_matrix(aoccA_ * nvirA_, (ndf_ + 3));

    C_DGEMM('N', 'N', aoccA_, nvirA_ * (ndf_ + 3), noccA_, 1.0, &(xAA[0][0]), noccA_, &(B_p_AR[0][0]),
            nvirA_ * (ndf_ + 3), 0.0, &(C_p_AR[0][0]), nvirA_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccA_ * nvirA_ * (ndf_ + 3), C_p_AR[0], 1, T_p_AR[0], 1);

    free_block(xAB);
    free_block(xAA);
    free_block(C_p_AR);
    free_block(T_p_AR);

    double **xAR = block_matrix(noccA_, nvirA_);

    C_DGEMM('N', 'T', noccA_, nvirA_, aoccB_, 1.0, &(sAB_[0][foccB_]), nmoB_, &(tAS_RB[0][0]), aoccB_, 0.0,
            &(xAR[0][0]), nvirA_);

    X = init_array((ndf_ + 3));
    Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), sBS[0], 1, 0.0, X, 1);

    C_DGEMV('t', noccA_ * nvirA_, (ndf_ + 3), 1.0, &(B_p_AR[0][0]), (ndf_ + 3), xAR[0], 1, 0.0, Y, 1);

    energy += 2.0 * C_DDOT((ndf_ + 3), X, 1, Y, 1);

    free(X);
    free(Y);
    free_block(xAR);
    free_block(B_p_AR);

    double **B_p_AA = get_AA_ints(1, 0, foccA_);

    xAB = block_matrix(noccA_, aoccB_);

    C_DGEMM('N', 'T', noccA_, aoccB_, nvirB_, 1.0, &(sAB_[0][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0, &(xAB[0][0]),
            aoccB_);

    double **B_p_BA = block_matrix(aoccA_ * aoccB_, (ndf_ + 3));

    C_DGEMM('T', 'N', aoccB_, aoccA_ * (ndf_ + 3), noccA_, 1.0, &(xAB[0][0]), aoccB_, &(B_p_AA[0][0]),
            aoccA_ * (ndf_ + 3), 0.0, &(B_p_BA[0][0]), aoccA_ * (ndf_ + 3));

    xAS = block_matrix(aoccA_, nvirB_);

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'T', aoccA_, nvirB_, (ndf_ + 3), 1.0, &(B_p_BA[b * aoccA_][0]), (ndf_ + 3),
                &(B_p_BS[b * nvirB_][0]), (ndf_ + 3), 1.0, &(xAS[0][0]), nvirB_);
    }

    energy -= C_DDOT(aoccA_ * nvirB_, xAS[0], 1, tRB_AS[0], 1);

    free_block(xAB);
    free_block(xAS);
    free_block(B_p_BA);
    free_block(B_p_AA);

    B_p_AA = get_AA_ints(1, foccA_, 0);

    xRS = block_matrix(nvirA_, nvirB_);

    C_DGEMM('N', 'N', nvirA_, nvirB_, aoccB_, 1.0, &(sAB_[noccA_][foccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xRS[0][0]), nvirB_);

    C_p_AS = block_matrix(aoccA_ * nvirB_, (ndf_ + 3));
    C_p_RB = block_matrix(aoccB_ * nvirA_, (ndf_ + 3));

    for (int b = 0; b < aoccB_; b++) {
        C_DGEMM('N', 'N', nvirA_, (ndf_ + 3), nvirB_, 1.0, &(xRS[0][0]), nvirB_, &(B_p_BS[b * nvirB_][0]), (ndf_ + 3),
                0.0, &(C_p_RB[b][0]), aoccB_ * (ndf_ + 3));
    }

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', nvirB_, (ndf_ + 3), noccA_, 1.0, &(sAB_[0][noccB_]), nmoB_, &(B_p_AA[a * noccA_][0]),
                (ndf_ + 3), 0.0, &(C_p_AS[a * nvirB_][0]), (ndf_ + 3));
    }

    xRBS = block_matrix(nvirA_ * aoccB_, nvirB_);

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('N', 'T', nvirA_ * aoccB_, nvirB_, (ndf_ + 3), 1.0, &(C_p_RB[0][0]), (ndf_ + 3),
                &(C_p_AS[a * nvirB_][0]), (ndf_ + 3), 0.0, &(xRBS[0][0]), nvirB_);
        energy -= C_DDOT(nvirA_ * aoccB_ * nvirB_, tARBS[a * nvirA_], 1, xRBS[0], 1);
    }

    free_block(xRS);
    free_block(xRBS);
    free_block(C_p_AS);
    free_block(C_p_RB);

    xAB = block_matrix(noccA_, aoccB_);

    C_DGEMM('N', 'T', noccA_, aoccB_, nvirB_, 1.0, &(sAB_[0][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0, &(xAB[0][0]),
            aoccB_);

    xAR = block_matrix(noccA_, nvirA_);

    C_DGEMM('N', 'T', noccA_, nvirA_, aoccB_, 1.0, &(xAB[0][0]), aoccB_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAR[0][0]), nvirA_);

    C_p_AR = block_matrix(aoccA_ * nvirA_, (ndf_ + 3));

    for (int a = 0; a < aoccA_; a++) {
        C_DGEMM('T', 'N', nvirA_, (ndf_ + 3), noccA_, 1.0, &(xAR[0][0]), nvirA_, &(B_p_AA[a * noccA_][0]), (ndf_ + 3),
                0.0, &(C_p_AR[a * nvirA_][0]), (ndf_ + 3));
    }

    T_p_AR = block_matrix(aoccA_ * nvirA_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T AR Intermediates", (char *)T_p_AR[0],
                      sizeof(double) * aoccA_ * nvirA_ * (ndf_ + 3));

    energy += 2.0 * C_DDOT(aoccA_ * nvirA_ * (ndf_ + 3), C_p_AR[0], 1, T_p_AR[0], 1);

    free_block(xAB);
    free_block(xAR);
    free_block(C_p_AR);
    free_block(T_p_AR);

    X = init_array((ndf_ + 3));

    C_DGEMV('t', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), sBS[0], 1, 0.0, X, 1);

    xAA = block_matrix(aoccA_, noccA_);

    C_DGEMV('n', aoccA_ * noccA_, (ndf_ + 3), 1.0, &(B_p_AA[0][0]), (ndf_ + 3), X, 1, 0.0, xAA[0], 1);

    xAS = block_matrix(aoccA_, nvirB_);

    C_DGEMM('N', 'N', aoccA_, nvirB_, noccA_, 1.0, &(xAA[0][0]), noccA_, &(sAB_[0][noccB_]), nmoB_, 0.0, &(xAS[0][0]),
            nvirB_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            for (int b = 0; b < aoccB_; b++) {
                energy +=
                    2.0 * sAB_[r + noccA_][b + foccB_] * C_DDOT(nvirB_, &(tARBS[ar][b * nvirB_]), 1, &(xAS[a][0]), 1);
            }
        }
    }

    free(X);
    free_block(xAA);
    free_block(xAS);

    xBS = block_matrix(aoccB_, nvirB_);

    C_DGEMV('n', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), diagAA_, 1, 0.0, xBS[0], 1);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'T', aoccA_, aoccB_, nvirB_, 1.0, &(sAB_[foccA_][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xAB[0][0]), aoccB_);

    xAS = block_matrix(aoccA_, nvirB_);

    C_DGEMM('N', 'N', aoccA_, nvirB_, aoccB_, 1.0, &(xAB[0][0]), aoccB_, &(xBS[0][0]), nvirB_, 0.0, &(xAS[0][0]),
            nvirB_);

    energy += 2.0 * C_DDOT(aoccA_ * nvirB_, xAS[0], 1, tRB_AS[0], 1);

    free_block(xAB);
    free_block(xAS);

    xBB = block_matrix(aoccB_, aoccB_);

    C_DGEMM('N', 'T', aoccB_, aoccB_, nvirB_, 1.0, &(sBS[0][0]), nvirB_, &(xBS[0][0]), nvirB_, 0.0, &(xBB[0][0]),
            aoccB_);

    double **xRB = block_matrix(nvirA_, aoccB_);

    C_DGEMM('N', 'N', nvirA_, aoccB_, aoccB_, 1.0, &(sAB_[noccA_][foccB_]), nmoB_, &(xBB[0][0]), aoccB_, 0.0,
            &(xRB[0][0]), aoccB_);

    energy += 2.0 * C_DDOT(nvirA_ * aoccB_, xRB[0], 1, tAS_RB[0], 1);

    free_block(xBS);
    free_block(xBB);
    free_block(xRB);
    free_block(B_p_AA);

    xBS = block_matrix(aoccB_, nvirB_);

    C_DGEMM('T', 'N', aoccB_, nvirB_, noccA_, 1.0, &(sAB_[0][foccB_]), nmoB_, &(sAB_[0][noccB_]), nmoB_, 0.0,
            &(xBS[0][0]), nvirB_);

    T_p_BS = block_matrix(aoccB_ * nvirB_, ndf_ + 3);
    psio_->read_entry(PSIF_SAPT_AMPS, "T BS Intermediates", (char *)T_p_BS[0],
                      sizeof(double) * aoccB_ * nvirB_ * (ndf_ + 3));

    X = init_array((ndf_ + 3));
    Y = init_array((ndf_ + 3));

    C_DGEMV('t', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), sBS[0], 1, 0.0, X, 1);

    C_DGEMV('t', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(T_p_BS[0][0]), (ndf_ + 3), xBS[0], 1, 0.0, Y, 1);

    energy -= 4.0 * C_DDOT((ndf_ + 3), X, 1, Y, 1);

    free(X);
    free(Y);
    free_block(xBS);
    free_block(T_p_BS);

    xBS = block_matrix(aoccB_, nvirB_);

    C_DGEMV('n', aoccB_ * nvirB_, (ndf_ + 3), 1.0, &(B_p_BS[0][0]), (ndf_ + 3), diagAA_, 1, 0.0, xBS[0], 1);

    xAB = block_matrix(aoccA_, aoccB_);

    C_DGEMM('N', 'T', aoccA_, aoccB_, nvirB_, 1.0, &(sAB_[foccA_][noccB_]), nmoB_, &(sBS[0][0]), nvirB_, 0.0,
            &(xAB[0][0]), aoccB_);

    xAR = block_matrix(aoccA_, nvirA_);

    C_DGEMM('N', 'T', aoccA_, nvirA_, aoccB_, 1.0, &(xAB[0][0]), aoccB_, &(sAB_[noccA_][foccB_]), nmoB_, 0.0,
            &(xAR[0][0]), nvirA_);

    for (int a = 0, ar = 0; a < aoccA_; a++) {
        for (int r = 0; r < nvirA_; r++, ar++) {
            energy -= 4.0 * xAR[a][r] * C_DDOT(aoccB_ * nvirB_, &(tARBS[ar][0]), 1, &(xBS[0][0]), 1);
        }
    }

    free_block(tRB_AS);
    free_block(tAS_RB);
    free_block(xAR);
    free_block(xAB);
    free_block(xBS);
    free_block(B_p_BS);
    free_block(tARBS);

    return (2.0 * energy);
}

namespace {

/*
 * Nonapproximated (S^inf) third-order exchange-induction-dispersion
 * B. Tyrcha, P. S. Zuchowski, and K. Patkowski, J. Chem. Phys. 164, 144107 (2026), doi:10.1063/5.0323219
 *
 * Notation: i, j run over the occupied orbitals of both monomers (O = a + b) and x, y over the virtual orbitals of both
 * monomers (X = r + s), in this order. D is the inverse of the overlap matrix of all occupied orbitals. Each occupied
 * orbital gets a dual (biorthogonal) partner, |i~) = sum_j D_ij |j), which splits into i~A (the sum over j in A) and
 * i~B (the sum over j in B). Each virtual orbital is projected out of the occupied space, |x~) = |x) - sum_i |i) T_ix.
 *
 *   T_ix     = sum_j D_ij S_jx
 *   PA_ixQ   = (i~A x~|Q),  PB_ixQ = (i~B x~|Q)
 *   omega_ix = (i~B|V_A + 2 J_A - K_A|x~) + (i~A|V_B + 2 J_B - K_B|x~)
 *
 * where J_A and K_A come from the density sum_j |j)(j~A|. The names follow FISAPT::sinf_disp() and sinf_e30ind(), but
 * omega carries no prefactor here, while FISAPT::sinf_disp() folds the 4 and 2 of Gamma below into its omega and
 * sinf_e30ind() scales it by 2.
 *
 * With v(ix,jy) = sum_Q PA_ixQ PB_jyQ + PB_ixQ PA_jyQ, the matrix element for a dispersion-like double excitation is
 *
 *   Gamma_arbs = 4 [T_ar omega_bs + omega_ar T_bs + v(ar,bs)] - 2 [T_as omega_br + omega_as T_br + v(as,br)]
 *
 * This is also the kernel of the nonapproximated Exch-Disp20 (Schaffer and Jansen, Mol. Phys. 111, 2570 (2013)). The
 * contribution of the products of first-order induction (s) and dispersion (t) amplitudes is then t_arbs dGamma_arbs,
 * where dGamma is the derivative of Gamma with respect to the rotation |i) -> |i) + sum_x s_ix |x) of the occupied
 * orbitals. The disconnected products cancel exactly.
 */
struct SinfTensors {
    std::shared_ptr<Matrix> T;      // O x X
    std::shared_ptr<Matrix> omega;  // O x X
    std::shared_ptr<Matrix> PA;     // OX x Q
    std::shared_ptr<Matrix> PB;     // OX x Q

    SinfTensors(int no, int nx, int nQ)
        : T(std::make_shared<Matrix>("T", no, nx)),
          omega(std::make_shared<Matrix>("omega", no, nx)),
          PA(std::make_shared<Matrix>("PA", no * nx, nQ)),
          PB(std::make_shared<Matrix>("PB", no * nx, nQ)) {}
};

// Add to Gamma_rs, for given a and b, the part of the kernel where the factors with a come from M and those with b
// from N. The full kernel is (M, M), and its derivative is (M, dM) + (dM, M).
void add_sinf_disp_kernel(const SinfTensors &M, const SinfTensors &N, int noccA, int nvirA, int nvirB, int nQ, int a,
                          int b, double *Gamma) {
    const int nx = nvirA + nvirB;
    const int j = noccA + b;

    double *TM = M.T->pointer()[a];
    double *omegaM = M.omega->pointer()[a];
    double **PAM = &(M.PA->pointer()[a * nx]);
    double **PBM = &(M.PB->pointer()[a * nx]);

    double *TN = N.T->pointer()[j];
    double *omegaN = N.omega->pointer()[j];
    double **PAN = &(N.PA->pointer()[j * nx]);
    double **PBN = &(N.PB->pointer()[j * nx]);

    // Direct: (ar)(bs)
    C_DGER(nvirA, nvirB, 4.0, TM, 1, &(omegaN[nvirA]), 1, Gamma, nvirB);
    C_DGER(nvirA, nvirB, 4.0, omegaM, 1, &(TN[nvirA]), 1, Gamma, nvirB);
    C_DGEMM('N', 'T', nvirA, nvirB, nQ, 4.0, PAM[0], nQ, PBN[nvirA], nQ, 1.0, Gamma, nvirB);
    C_DGEMM('N', 'T', nvirA, nvirB, nQ, 4.0, PBM[0], nQ, PAN[nvirA], nQ, 1.0, Gamma, nvirB);

    // Exchange: (as)(br)
    C_DGER(nvirA, nvirB, -2.0, omegaN, 1, &(TM[nvirA]), 1, Gamma, nvirB);
    C_DGER(nvirA, nvirB, -2.0, TN, 1, &(omegaM[nvirA]), 1, Gamma, nvirB);
    C_DGEMM('N', 'T', nvirA, nvirB, nQ, -2.0, PBN[0], nQ, PAM[nvirA], nQ, 1.0, Gamma, nvirB);
    C_DGEMM('N', 'T', nvirA, nvirB, nQ, -2.0, PAN[0], nQ, PBM[nvirA], nQ, 1.0, Gamma, nvirB);
}

}  // namespace

// The largest set of arrays (in doubles) that sinf_e30inddisp() holds at the same time
size_t SAPT2p3::sinf_e30inddisp_memory() const {
    const size_t no = noccA_ + noccB_;
    const size_t nx = nvirA_ + nvirB_;
    const size_t nQ = ndf_ + 3;
    return 4 * no * nx * nQ + 2 * no * no * nQ + 2 * aoccA_ * nvirA_ * aoccB_ * nvirB_;
}

// Compute the nonapproximated third-order exchange-induction-dispersion, in the notation above //
void SAPT2p3::sinf_e30inddisp() {
    if (print_) {
        outfile->Printf("  ==> Nonapproximated third-order induction-dispersion <==\n\n");
    }

    // => Sizing <= //

    // The last three columns of the DF integrals are only used for dressing, and are zero here
    const int na = noccA_;
    const int nb = noccB_;
    const int nr = nvirA_;
    const int ns = nvirB_;
    const int no = na + nb;
    const int nx = nr + ns;
    const int nQ = ndf_ + 3;

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = Process::environment.get_n_threads();
#endif

    // => Inverse overlap of the occupied orbitals, and T <= //

    auto D = std::make_shared<Matrix>("D", no, no);
    D->identity();
    double **Dp = D->pointer();
    for (int a = 0; a < na; a++) {
        for (int b = 0; b < nb; b++) {
            Dp[a][na + b] = Dp[na + b][a] = sAB_[a][b];
        }
    }
    D->power(-1.0, 1.0E-12);
    Dp = D->pointer();

    auto Sox = std::make_shared<Matrix>("S (occ|vir)", no, nx);
    double **Soxp = Sox->pointer();
    for (int a = 0; a < na; a++) {
        for (int s = 0; s < ns; s++) Soxp[a][nr + s] = sAB_[a][nb + s];
    }
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < nr; r++) Soxp[na + b][r] = sAB_[na + r][b];
    }

    SinfTensors I(no, nx, nQ);
    I.T->gemm(false, false, 1.0, D, Sox, 0.0);
    double **Tp = I.T->pointer();
    Sox.reset();

    // => DF integrals over the orbitals of both monomers <= //

    auto Boo = std::make_shared<Matrix>("(occ occ|Q)", no * no, nQ);
    auto Box = std::make_shared<Matrix>("(occ vir~|Q)", no * nx, nQ);
    double **Boop = Boo->pointer();
    double **Boxp = Box->pointer();
    const size_t row = sizeof(double) * nQ;

    double **B_p_AA = get_AA_ints(0);
    for (int a = 0; a < na; a++) std::memcpy(Boop[a * no], B_p_AA[a * na], na * row);
    free_block(B_p_AA);

    double **B_p_BB = get_BB_ints(0);
    for (int b = 0; b < nb; b++) std::memcpy(Boop[(na + b) * no + na], B_p_BB[b * nb], nb * row);
    free_block(B_p_BB);

    double **B_p_AB = get_AB_ints(0);
    for (int a = 0; a < na; a++) {
        for (int b = 0; b < nb; b++) {
            std::memcpy(Boop[a * no + na + b], B_p_AB[a * nb + b], row);
            std::memcpy(Boop[(na + b) * no + a], B_p_AB[a * nb + b], row);
        }
    }
    free_block(B_p_AB);

    double **B_p_AR = get_AR_ints(0);
    for (int a = 0; a < na; a++) std::memcpy(Boxp[a * nx], B_p_AR[a * nr], nr * row);
    free_block(B_p_AR);

    double **B_p_AS = get_AS_ints(0);
    for (int a = 0; a < na; a++) std::memcpy(Boxp[a * nx + nr], B_p_AS[a * ns], ns * row);
    free_block(B_p_AS);

    double **B_p_RB = get_RB_ints(0);
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < nr; r++) std::memcpy(Boxp[(na + b) * nx + r], B_p_RB[r * nb + b], row);
    }
    free_block(B_p_RB);

    double **B_p_BS = get_BS_ints(0);
    for (int b = 0; b < nb; b++) std::memcpy(Boxp[(na + b) * nx + nr], B_p_BS[b * ns], ns * row);
    free_block(B_p_BS);

    // => Dressed DF integrals PA and PB <= //

    for (int i = 0; i < no; i++) {
        C_DGEMM('T', 'N', nx, nQ, no, -1.0, Tp[0], nx, Boop[i * no], nQ, 1.0, Boxp[i * nx], nQ);
    }

    double **PAp = I.PA->pointer();
    double **PBp = I.PB->pointer();
    C_DGEMM('T', 'N', no, nx * nQ, na, 1.0, Dp[0], no, Boxp[0], nx * nQ, 0.0, PAp[0], nx * nQ);
    C_DGEMM('T', 'N', no, nx * nQ, nb, 1.0, Dp[na], no, Boxp[na * nx], nx * nQ, 0.0, PBp[0], nx * nQ);
    Box.reset();

    // => Dressed potential omega <= //

    // Rows of A feel the potential of B, and vice versa
    auto Voo = std::make_shared<Matrix>("V (occ|occ)", no, no);
    auto M = std::make_shared<Matrix>("V - K (occ|vir~)", no, nx);
    double **Voop = Voo->pointer();
    double **Mp = M->pointer();
    for (int a = 0; a < na; a++) {
        for (int a2 = 0; a2 < na; a2++) Voop[a][a2] = vBAA_[a][a2];
        for (int b = 0; b < nb; b++) Voop[a][na + b] = vBAB_[a][b];
        for (int r = 0; r < nr; r++) Mp[a][r] = vBAA_[a][na + r];
        for (int s = 0; s < ns; s++) Mp[a][nr + s] = vBAB_[a][nb + s];
    }
    for (int b = 0; b < nb; b++) {
        for (int a = 0; a < na; a++) Voop[na + b][a] = vAAB_[a][b];
        for (int b2 = 0; b2 < nb; b2++) Voop[na + b][na + b2] = vABB_[b][b2];
        for (int r = 0; r < nr; r++) Mp[na + b][r] = vAAB_[na + r][b];
        for (int s = 0; s < ns; s++) Mp[na + b][nr + s] = vABB_[b][nb + s];
    }
    M->gemm(false, false, -1.0, Voo, I.T, 1.0);
    Voo.reset();

    for (int j = 0; j < no; j++) {
        C_DGEMM('N', 'T', na, nx, nQ, -1.0, Boop[j], no * nQ, PBp[j * nx], nQ, 1.0, Mp[0], nx);
        C_DGEMM('N', 'T', nb, nx, nQ, -1.0, Boop[na * no + j], no * nQ, PAp[j * nx], nQ, 1.0, Mp[na], nx);
    }
    I.omega->gemm(false, false, 1.0, D, M, 0.0);
    M.reset();

    std::vector<double> qA(nQ), qB(nQ);
    C_DGEMV('T', na * no, nQ, 1.0, Boop[0], nQ, Dp[0], 1, 0.0, qA.data(), 1);
    C_DGEMV('T', nb * no, nQ, 1.0, Boop[na * no], nQ, Dp[na], 1, 0.0, qB.data(), 1);
    Boo.reset();

    double **omegap = I.omega->pointer();
    C_DGEMV('N', no * nx, nQ, 2.0, PBp[0], nQ, qA.data(), 1, 1.0, omegap[0], 1);
    C_DGEMV('N', no * nx, nQ, 2.0, PAp[0], nQ, qB.data(), 1, 1.0, omegap[0], 1);

    // => Derivatives of T, omega, PA and PB along the first-order induction amplitudes <= //

    // Like all other amplitudes in this term, these do not involve the frozen core
    auto sOX = std::make_shared<Matrix>("sOX", no, nx);
    double **sOXp = sOX->pointer();
    for (int a = foccA_; a < na; a++) {
        for (int r = 0; r < nr; r++) sOXp[a][r] = wBAR_[a][r] / (evalsA_[a] - evalsA_[na + r]);
    }
    for (int b = foccB_; b < nb; b++) {
        for (int s = 0; s < ns; s++) sOXp[na + b][nr + s] = wABS_[b][s] / (evalsB_[b] - evalsB_[nb + s]);
    }

    SinfTensors dI(no, nx, nQ);
    auto TsT = linalg::doublet(I.T, sOX, false, true);
    auto omegasT = linalg::doublet(I.omega, sOX, false, true);
    dI.T->gemm(false, false, -1.0, TsT, I.T, 0.0);
    dI.omega->gemm(false, false, -1.0, TsT, I.omega, 0.0);
    dI.omega->gemm(false, false, -1.0, omegasT, I.T, 1.0);
    double **domegap = dI.omega->pointer();

    // G_ijQ = sum_x P_ixQ s_jx
    auto GA = std::make_shared<Matrix>("GA", no * no, nQ);
    auto GB = std::make_shared<Matrix>("GB", no * no, nQ);
    auto half_transform = [&](std::shared_ptr<Matrix> P, std::shared_ptr<Matrix> G, std::shared_ptr<Matrix> dP) {
        double **Pp = P->pointer();
        double **Gp = G->pointer();
        double **dPp = dP->pointer();
        for (int i = 0; i < no; i++) {
            C_DGEMM('N', 'N', no, nQ, nx, 1.0, sOXp[0], nx, Pp[i * nx], nQ, 0.0, Gp[i * no], nQ);
            C_DGEMM('T', 'N', nx, nQ, no, -1.0, Tp[0], nx, Gp[i * no], nQ, 0.0, dPp[i * nx], nQ);
        }
        C_DGEMM('N', 'N', no, nx * nQ, no, -1.0, TsT->pointer()[0], no, Pp[0], nx * nQ, 1.0, dPp[0], nx * nQ);
    };
    half_transform(I.PA, GA, dI.PA);
    half_transform(I.PB, GB, dI.PB);

    // 2J - K of the first-order density
    C_DGEMV('T', no * nx, nQ, 1.0, PAp[0], nQ, sOXp[0], 1, 0.0, qA.data(), 1);
    C_DGEMV('T', no * nx, nQ, 1.0, PBp[0], nQ, sOXp[0], 1, 0.0, qB.data(), 1);
    C_DGEMV('N', no * nx, nQ, 2.0, PBp[0], nQ, qA.data(), 1, 1.0, domegap[0], 1);
    C_DGEMV('N', no * nx, nQ, 2.0, PAp[0], nQ, qB.data(), 1, 1.0, domegap[0], 1);
    for (int j = 0; j < no; j++) {
        C_DGEMM('N', 'T', no, nx, nQ, -1.0, GA->pointer()[j], no * nQ, PBp[j * nx], nQ, 1.0, domegap[0], nx);
        C_DGEMM('N', 'T', no, nx, nQ, -1.0, GB->pointer()[j], no * nQ, PAp[j * nx], nQ, 1.0, domegap[0], nx);
    }
    GA.reset();
    GB.reset();

    // => Second-order singles <= //

    auto uAR = std::make_shared<Matrix>("IndDisp30 uAR", aoccA_, nr);
    auto uBS = std::make_shared<Matrix>("IndDisp30 uBS", aoccB_, ns);
    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uAR Amplitudes", (char *)uAR->pointer()[0],
                      sizeof(double) * aoccA_ * nr);
    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uBS Amplitudes", (char *)uBS->pointer()[0],
                      sizeof(double) * aoccB_ * ns);

    // The parts are numbered as in exch_ind_disp30(). Each is computed with its polarization part, which is then
    // taken away: Ind-Disp30_1 and Ind-Disp30_2 of ind_disp30() for the singles, Ind-Disp30_3 for the doubles.
    const double ind_1 = 2.0 * C_DDOT(aoccA_ * nr, uAR->pointer()[0], 1, wBAR_[foccA_], 1);
    const double ind_2 = 2.0 * C_DDOT(aoccB_ * ns, uBS->pointer()[0], 1, wABS_[foccB_], 1);

    double ex_1 = -ind_1;
    for (int a = 0; a < aoccA_; a++) ex_1 += 2.0 * C_DDOT(nr, uAR->pointer()[a], 1, omegap[foccA_ + a], 1);
    double ex_2 = -ind_2;
    for (int b = 0; b < aoccB_; b++) ex_2 += 2.0 * C_DDOT(ns, uBS->pointer()[b], 1, &(omegap[na + foccB_ + b][nr]), 1);

    // => Second-order doubles, and products of first-order induction and dispersion <= //

    const size_t novA = aoccA_ * nvirA_;
    const size_t novB = aoccB_ * nvirB_;
    double **tARBS = block_matrix(novA, novB);
    double **uARBS = block_matrix(novA, novB);
    psio_->read_entry(PSIF_SAPT_AMPS, "tARBS Amplitudes", (char *)tARBS[0], sizeof(double) * novA * novB);
    psio_->read_entry(PSIF_SAPT_AMPS, "IndDisp30 uARBS Amplitudes", (char *)uARBS[0], sizeof(double) * novA * novB);

    std::vector<std::shared_ptr<Matrix>> Gamma_rs;
    for (int thread = 0; thread < nthreads; thread++) Gamma_rs.push_back(std::make_shared<Matrix>("Gamma_rs", nr, ns));

    // One pass over the derivative gives parts 4 and 5 together
    double ex_3 = 0.0;
    double ex_45 = 0.0;
    const long int nab = aoccA_ * aoccB_;

#pragma omp parallel for schedule(dynamic) num_threads(nthreads) reduction(+ : ex_3, ex_45)
    for (long int ab = 0; ab < nab; ab++) {
        const int a = ab / aoccB_;
        const int b = ab % aoccB_;

        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        double **Gamma_rsp = Gamma_rs[thread]->pointer();

        Gamma_rs[thread]->zero();
        add_sinf_disp_kernel(I, I, na, nr, ns, nQ, foccA_ + a, foccB_ + b, Gamma_rsp[0]);
        for (int r = 0; r < nr; r++) ex_3 += C_DDOT(ns, &(uARBS[a * nr + r][b * ns]), 1, Gamma_rsp[r], 1);

        Gamma_rs[thread]->zero();
        add_sinf_disp_kernel(I, dI, na, nr, ns, nQ, foccA_ + a, foccB_ + b, Gamma_rsp[0]);
        add_sinf_disp_kernel(dI, I, na, nr, ns, nQ, foccA_ + a, foccB_ + b, Gamma_rsp[0]);
        for (int r = 0; r < nr; r++) ex_45 += C_DDOT(ns, &(tARBS[a * nr + r][b * ns]), 1, Gamma_rsp[r], 1);
    }

    free_block(tARBS);
    free_block(uARBS);

    ex_3 -= e_ind_disp30_ - ind_1 - ind_2;

    e_exch_ind_disp30_sinf_ = ex_1 + ex_2 + ex_3 + ex_45;

    Process::environment.globals["SAPT EXCH-IND-DISP30(S^INF) ENERGY"] = e_exch_ind_disp30_sinf_;
    if (debug_) {
        outfile->Printf("    Exch-Ind-Disp_1     = %18.12lf [Eh]\n", ex_1);
        outfile->Printf("    Exch-Ind-Disp_2     = %18.12lf [Eh]\n", ex_2);
        outfile->Printf("    Exch-Ind-Disp_3     = %18.12lf [Eh]\n", ex_3);
        outfile->Printf("    Exch-Ind-Disp_4+5   = %18.12lf [Eh]\n", ex_45);
    }
    if (print_) {
        outfile->Printf("    Exch-Ind-Disp30 (S^inf) = %18.12lf [Eh]\n", e_exch_ind_disp30_sinf_);
        outfile->Printf("\n");
    }
}

}  // namespace sapt
}  // namespace psi
