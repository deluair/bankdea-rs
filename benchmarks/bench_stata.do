*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for bankdea-rs
*
* Implements the mathematical specification in docs/MATH_SPEC.md using standard
* built-in StataNow 19.5 SE commands (clear all, set more off, set seed, timer,
* set type double, import delimited, truncreg, file) and Mata (zero external
* SSC packages):
*   - Two-Phase Revised Simplex LP solver (self-basis warm start + vectorized
*     Ruiz-equilibrated Two-Phase Revised Simplex with Sherman-Morrison B^{-1}
*     updates, periodic LU refactorization, Harris two-pass ratio test, and
*     Bland anti-cycling fallback)
*   - Stage 1 radial & Stage 2 exact max-slack CCR (CRS), BCC (VRS), and NIRS DEA
*     (input & output orientations), scale efficiency & FGL returns-to-scale
*   - Banker (1993) returns-to-scale F-tests (exponential & half-normal)
*   - Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP index (Output & Input,
*     2-way EC x TC and 3-way VRS PEC x SEC x TC decompositions)
*   - Simar & Wilson (1998) smoothed homogeneous bootstrap (Silverman reflected
*     bandwidth, Hyndman-Fan Type 7 quantiles, MSE superiority diagnostic)
*   - Simar & Wilson (2007) left-truncated normal MLE via built-in Stata
*     `truncreg` (with HC1 sandwich scaling and Mata QR Newton-Raphson fallback)
*     + Robert (1995) rejection sampling for Algorithms #1 & #2.
*
* Writes clean valid JSON to benchmarks/stata_results.json matching
* benchmarks/python_results.json.

clear all
set more off
set seed 42
timer clear
set type double

* ---------------------------------------------------------------------------
* Helper Stata Program for Built-in `truncreg` (Full + HC1 Robust + Null LR)
* ---------------------------------------------------------------------------
capture program drop run_stata_truncreg
program define run_stata_truncreg
    args depvar thresh_val
    scalar _tr_rc = 0
    scalar _tr_has_vr = 0

    capture quietly truncreg `depvar' log_total_assets tier1_leverage_ratio_pct loans_to_assets ///
        if `depvar' > `thresh_val' & !missing(`depvar'), ///
        ll(1) tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12) iterate(200)
    if _rc != 0 | e(converged) == 0 {
        capture quietly truncreg `depvar' log_total_assets tier1_leverage_ratio_pct loans_to_assets ///
            if `depvar' > `thresh_val' & !missing(`depvar'), ///
            ll(1) difficult iterate(200)
    }
    if _rc != 0 {
        scalar _tr_rc = _rc
        exit
    }
    scalar _tr_n_obs = e(N)
    scalar _tr_ll    = e(ll)
    scalar _tr_sigma = e(sigma)
    scalar _tr_conv  = e(converged)
    scalar _tr_ic    = e(ic)
    matrix _tr_b     = e(b)
    matrix _tr_V     = e(V)

    capture quietly truncreg `depvar' log_total_assets tier1_leverage_ratio_pct loans_to_assets ///
        if `depvar' > `thresh_val' & !missing(`depvar'), ///
        ll(1) vce(robust) tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12) iterate(200)
    if _rc != 0 | e(converged) == 0 {
        capture quietly truncreg `depvar' log_total_assets tier1_leverage_ratio_pct loans_to_assets ///
            if `depvar' > `thresh_val' & !missing(`depvar'), ///
            ll(1) vce(robust) difficult iterate(200)
    }
    if _rc == 0 {
        scalar _tr_has_vr = 1
        matrix _tr_Vr = e(V)
    }

    capture quietly truncreg `depvar' ///
        if `depvar' > `thresh_val' & !missing(`depvar'), ///
        ll(1) tolerance(1e-12) ltolerance(1e-12) nrtolerance(1e-12) iterate(200)
    if _rc != 0 | e(converged) == 0 {
        capture quietly truncreg `depvar' ///
            if `depvar' > `thresh_val' & !missing(`depvar'), ///
            ll(1) difficult iterate(200)
    }
    if _rc == 0 {
        scalar _tr_ll_null = e(ll)
    }
    else {
        scalar _tr_ll_null = .
    }
end

* ---------------------------------------------------------------------------
* Mata Engine: JSON Helpers, Revised Simplex DEA, Malmquist, SW98 & SW07
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

/* ---- Global Non-Struct Buffers & Scalar State ---- */

_JBUF = J(4096, 1, "")
_JPOS = 0
_G_JPARITY = J(0, 1, "")
_G_JSCALE = J(0, 1, "")
_G_p_det_ms = 0.0
_G_scale_ms_med = 0.0
_G_scale_n = 0
_G_scale_note = ""

void jbuf_init()
{
    external string colvector _JBUF
    external real scalar _JPOS
    _JBUF = J(4096, 1, "")
    _JPOS = 0
}

void jadd(string scalar line)
{
    external string colvector _JBUF
    external real scalar _JPOS
    real scalar cur
    cur = rows(_JBUF)
    if (_JPOS >= cur) {
        _JBUF = _JBUF \ J(cur, 1, "")
    }
    _JPOS = _JPOS + 1
    _JBUF[_JPOS] = line
}

void jpatch_last_comma()
{
    external string colvector _JBUF
    external real scalar _JPOS
    if (_JPOS >= 1) {
        _JBUF[_JPOS] = _JBUF[_JPOS] + ","
    }
}

string scalar jescape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(9), "\t", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    return(out)
}

string scalar jquote(string scalar s)
{
    return(char(34) + jescape(s) + char(34))
}

string scalar jnum(real scalar x)
{
    string scalar s, head, tail
    real scalar epos
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    epos = strpos(s, "e")
    if (epos == 0) epos = strpos(s, "E")
    if (epos > 0) {
        head = substr(s, 1, epos - 1)
        tail = substr(s, epos, .)
        if (substr(head, strlen(head), 1) == ".") head = head + "0"
        s = head + tail
    }
    else {
        if (substr(s, strlen(s), 1) == ".") s = s + "0"
    }
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar jbool(real scalar b)
{
    if (b) return("true")
    return("false")
}

string scalar jrow_inline(real rowvector v)
{
    real scalar j, m
    string scalar out
    m = cols(v)
    out = "["
    for (j = 1; j <= m; j++) {
        out = out + jnum(v[j]) + (j < m ? ", " : "")
    }
    return(out + "]")
}

/* ---- Quantile, Statistics & RNG Helpers ---- */

real scalar quantile_type7_vec(real colvector v, real scalar p)
{
    real colvector s
    real scalar n, pos, lo, hi, frac
    n = rows(v)
    if (n <= 0) return(.)
    if (n == 1) return(v[1])
    s = sort(v, 1)
    if (p <= 0.0) return(s[1])
    if (p >= 1.0) return(s[n])
    pos = p * (n - 1) + 1.0
    lo = floor(pos)
    hi = ceil(pos)
    frac = pos - lo
    return(s[lo] + frac * (s[hi] - s[lo]))
}

real scalar median_colvec(real colvector x)
{
    real colvector sx
    real scalar n
    n = rows(x)
    if (n <= 0) return(.)
    sx = sort(x, 1)
    if (mod(n, 2) == 1) return(sx[(n + 1) / 2])
    return(0.5 * (sx[n / 2] + sx[n / 2 + 1]))
}

real scalar silverman_reflected_bw(real colvector scores)
{
    real colvector ref
    real scalar sd, q75, q25, iqr_sc, scale
    ref = scores \ (2.0 :- scores)
    sd = sqrt(variance(ref))
    q75 = quantile_type7_vec(ref, 0.75)
    q25 = quantile_type7_vec(ref, 0.25)
    iqr_sc = (q75 - q25) / 1.34
    if (iqr_sc > 0.0) {
        scale = (sd < iqr_sc ? sd : iqr_sc)
    }
    else {
        scale = sd
    }
    return(0.9 * scale * (rows(ref) ^ (-0.2)))
}

/* TINY-free Lentz modified continued fraction for start_k / (x + (start_k+1)/(x + ...)) */
real scalar laplace_tail_cf(real scalar x, real scalar start_k)
{
    real scalar eps, f, C, D, m, a_m, delta
    eps = 1e-15
    f = x
    C = x
    D = 0.0
    for (m = 1; m <= 500; m++) {
        a_m = start_k + m
        D = 1.0 / (x + a_m * D)
        C = x + a_m / C
        delta = C * D
        f = f * delta
        if (abs(delta - 1.0) <= eps) break
    }
    return(start_k / f)
}

real colvector sample_left_trunc_normal_vec(real colvector mu, real scalar sigma, real scalar c)
{
    real scalar n, i, ti, z, alpha, u1, u2, diff
    real colvector out
    n = rows(mu)
    out = J(n, 1, .)
    for (i = 1; i <= n; i++) {
        ti = (c - mu[i]) / sigma
        if (ti <= 0.0) {
            while (1) {
                z = rnormal(1, 1, 0, 1)
                if (z >= ti) {
                    out[i] = (mu[i] + sigma * z > c ? mu[i] + sigma * z : c)
                    break
                }
            }
        }
        else {
            alpha = 0.5 * (ti + sqrt(ti * ti + 4.0))
            while (1) {
                u1 = runiform(1, 1)
                u2 = runiform(1, 1)
                if (u1 >= 1.0) continue
                z = ti - ln(1.0 - u1) / alpha
                diff = z - alpha
                if (u2 <= exp(-0.5 * diff * diff)) {
                    out[i] = (mu[i] + sigma * z > c ? mu[i] + sigma * z : c)
                    break
                }
            }
        }
    }
    return(out)
}

/* ---- Revised Simplex Core (Phase II Kernel + Full Two-Phase Solver) ---- */

struct LpSol {
    real scalar ok
    real scalar obj
    real rowvector basis
    real colvector xb
    real colvector x
    real rowvector pi
    real matrix Binv
}

struct LpSol scalar lp_revised_phase2(
    real matrix A,
    real rowvector c,
    real colvector b,
    real rowvector basis_init,
    real matrix Binv_init,
    real colvector xb_init,
    real scalar max_iter
)
{
    real scalar p, q, iter, stall, use_bland, enter, i, j, r, ell
    real scalar min_ratio, ratio, theta_max, best_piv, step, piv, inv_piv
    real scalar c_scale, b_scale, feas_tol, opt_tol
    real rowvector basis, pi, rc, row_ell, in_basis, c_b
    real colvector d, xb, idx
    real matrix Binv, B, w
    struct LpSol scalar out

    p = rows(A)
    q = cols(A)
    basis = basis_init
    Binv = Binv_init
    xb = xb_init
    in_basis = J(1, q, 0)
    for (i = 1; i <= p; i++) in_basis[basis[i]] = 1

    c_scale = max(abs(c))
    if (c_scale < 1.0) c_scale = 1.0
    b_scale = max(abs(b))
    if (b_scale < 1.0) b_scale = 1.0
    opt_tol = 1e-10 * c_scale
    feas_tol = 1e-10 * b_scale

    stall = 0
    use_bland = 0

    for (iter = 1; iter <= max_iter; iter++) {
        c_b = c[1, basis]
        pi = c_b * Binv
        rc = c - pi * A

        enter = 0
        if (use_bland) {
            for (j = 1; j <= q; j++) {
                if (!in_basis[j]) {
                    if (rc[j] < -opt_tol) {
                        enter = j
                        break
                    }
                }
            }
        }
        else {
            rc[basis] = J(1, p, 0)
            idx = .
            w = .
            minindex(rc, 1, idx, w)
            if (rc[idx[1]] < -opt_tol) enter = idx[1]
        }

        if (enter == 0) {
            B = A[., basis]
            Binv = luinv(B)
            if (missing(Binv)) {
                out.ok = 0
                out.obj = .
                return(out)
            }
            xb = Binv * b
            if (min(xb) >= -1e-9 * b_scale) {
                pi = c[1, basis] * Binv
                rc = c - pi * A
                rc[basis] = J(1, p, 0)
                if (min(rc) >= -1e-9 * c_scale) {
                    out.ok = 1
                    out.obj = c[1, basis] * xb
                    out.basis = basis
                    out.xb = xb
                    out.pi = pi
                    out.Binv = Binv
                    return(out)
                }
            }
            use_bland = 1
            continue
        }

        d = Binv * A[., enter]

        if (use_bland) {
            min_ratio = .
            ell = 0
            for (r = 1; r <= p; r++) {
                if (d[r] > 1e-11) {
                    ratio = (xb[r] > 0.0 ? xb[r] : 0.0) / d[r]
                    if (ell == 0) {
                        min_ratio = ratio
                        ell = r
                    }
                    else if (ratio < min_ratio - 1e-12) {
                        min_ratio = ratio
                        ell = r
                    }
                    else if (abs(ratio - min_ratio) <= 1e-12) {
                        if (basis[r] < basis[ell]) {
                            min_ratio = ratio
                            ell = r
                        }
                    }
                }
            }
        }
        else {
            theta_max = .
            for (r = 1; r <= p; r++) {
                if (d[r] > 1e-11) {
                    ratio = ((xb[r] > 0.0 ? xb[r] : 0.0) + feas_tol) / d[r]
                    if (theta_max == .) {
                        theta_max = ratio
                    }
                    else if (ratio < theta_max) {
                        theta_max = ratio
                    }
                }
            }
            if (theta_max == .) {
                out.ok = 0
                out.obj = .
                return(out)
            }
            ell = 0
            best_piv = 0.0
            for (r = 1; r <= p; r++) {
                if (d[r] > 1e-11) {
                    ratio = (xb[r] > 0.0 ? xb[r] : 0.0) / d[r]
                    if (ratio <= theta_max) {
                        if (d[r] > best_piv) {
                            best_piv = d[r]
                            ell = r
                        }
                    }
                }
            }
        }

        if (ell == 0) {
            out.ok = 0
            out.obj = .
            return(out)
        }

        piv = d[ell]
        step = (xb[ell] > 0.0 ? xb[ell] : 0.0) / piv
        if (step <= 1e-12 * b_scale) {
            stall = stall + 1
            if (stall >= 12) use_bland = 1
        }
        else {
            stall = 0
            use_bland = 0
        }

        in_basis[basis[ell]] = 0
        basis[ell] = enter
        in_basis[enter] = 1

        if (mod(iter, 25) == 0 || abs(piv) < 1e-7) {
            B = A[., basis]
            Binv = luinv(B)
            if (missing(Binv)) {
                out.ok = 0
                out.obj = .
                return(out)
            }
            xb = Binv * b
        }
        else {
            inv_piv = 1.0 / piv
            row_ell = Binv[ell, .] * inv_piv
            Binv = Binv - d * row_ell
            Binv[ell, .] = row_ell
            xb = xb - d * step
            xb[ell] = step
        }
    }

    out.ok = 0
    out.obj = .
    return(out)
}

struct LpSol scalar solve_lp_two_phase(
    real matrix A_in,
    real colvector b_in,
    real rowvector c_in,
    real scalar do_ruiz,
    real scalar max_iter
)
{
    real scalar p, q, r, j, k, pass, n_art, piv_j, best_v, u_col, u_len, r_star
    real colvector b, dr, r_max, r_sc, keep_rows, xb, keep_b, idx_max
    real rowvector c, dc, s_max, c_sc, basis, c1, in_bas, row_k, nz_cnt, pos_cnt, unit_cols, keep_slots
    real matrix A, A1, B, Binv, A_sub, w_tmp
    struct LpSol scalar res1, res2, out

    p = rows(A_in)
    q = cols(A_in)
    A = A_in
    b = b_in
    c = c_in

    for (r = 1; r <= p; r++) {
        if (b[r] < 0.0) {
            A[r, .] = -A[r, .]
            b[r] = -b[r]
        }
    }

    dr = J(p, 1, 1.0)
    dc = J(1, q, 1.0)
    if (do_ruiz) {
        for (pass = 1; pass <= 6; pass++) {
            r_max = rowmax(abs(A))
            r_sc = (r_max :> 0.0) :/ sqrt(r_max :+ (r_max :== 0.0)) :+ (r_max :== 0.0)
            dr = dr :* r_sc
            A = A :* r_sc

            s_max = colmax(abs(A))
            c_sc = (s_max :> 0.0) :/ sqrt(s_max :+ (s_max :== 0.0)) :+ (s_max :== 0.0)
            dc = dc :* c_sc
            A = A :* c_sc

            if (max(abs(1.0 :- r_max)) < 1e-6 && max(abs(1.0 :- s_max)) < 1e-6) break
        }
        b = dr :* b
        c = c :* dc
    }

    /* Vectorized detection of positive unit columns for initial basis */
    nz_cnt = colsum(abs(A) :> 1e-12)
    pos_cnt = colsum(A :> 1e-12)
    unit_cols = selectindex((nz_cnt :== 1) :& (pos_cnt :== 1))
    basis = J(1, p, 0)
    u_len = cols(unit_cols)
    for (pass = 1; pass <= u_len; pass++) {
        u_col = unit_cols[pass]
        idx_max = .
        w_tmp = .
        maxindex(A[., u_col], 1, idx_max, w_tmp)
        r = idx_max[1]
        if (basis[r] == 0) basis[r] = u_col
    }

    n_art = 0
    for (r = 1; r <= p; r++) {
        if (basis[r] == 0) n_art = n_art + 1
    }

    if (n_art == 0) {
        B = A[., basis]
        Binv = luinv(B)
        if (missing(Binv)) {
            out.ok = 0
            out.obj = .
            return(out)
        }
        xb = Binv * b
        res2 = lp_revised_phase2(A, c, b, basis, Binv, xb, max_iter)
        if (!res2.ok) return(res2)
        out.ok = 1
        out.x = J(q, 1, 0.0)
        for (r = 1; r <= p; r++) {
            out.x[res2.basis[r]] = (res2.xb[r] > 0.0 ? res2.xb[r] : 0.0)
        }
        out.x = (dc') :* out.x
        out.obj = c_in * out.x
        out.pi = res2.pi :* (dr')
        out.basis = res2.basis
        out.xb = res2.xb
        out.Binv = res2.Binv
        return(out)
    }

    /* Phase I with artificial variables */
    A1 = A, J(p, n_art, 0.0)
    k = 0
    for (r = 1; r <= p; r++) {
        if (basis[r] == 0) {
            k = k + 1
            A1[r, q + k] = 1.0
            basis[r] = q + k
        }
    }
    c1 = J(1, q, 0.0), J(1, n_art, 1.0)
    Binv = luinv(A1[., basis])
    if (missing(Binv)) {
        out.ok = 0
        out.obj = .
        return(out)
    }
    xb = Binv * b
    res1 = lp_revised_phase2(A1, c1, b, basis, Binv, xb, max_iter)
    if (!res1.ok) {
        out.ok = 0
        out.obj = .
        return(out)
    }
    if (res1.obj > 1e-8 * (1.0 + max(abs(b)))) {
        out.ok = 0
        out.obj = .
        return(out)
    }

    basis = res1.basis
    Binv = res1.Binv
    xb = res1.xb

    /* Drive out any degenerate artificials remaining in basis */
    keep_rows = J(p, 1, 1)
    keep_slots = J(1, p, 1)
    for (r = 1; r <= p; r++) {
        if (basis[r] > q) {
            in_bas = J(1, q, 0)
            for (k = 1; k <= p; k++) {
                if (basis[k] <= q) in_bas[basis[k]] = 1
            }
            row_k = Binv[r, .] * A
            piv_j = 0
            best_v = 1e-9
            for (j = 1; j <= q; j++) {
                if (!in_bas[j]) {
                    if (abs(row_k[j]) > best_v) {
                        best_v = abs(row_k[j])
                        piv_j = j
                    }
                }
            }
            if (piv_j > 0) {
                basis[r] = piv_j
                Binv = luinv(A1[., basis])
            }
            else {
                /* Artificial column basis[r] is e_{r_star}; drop constraint row r_star and basis slot r separately */
                idx_max = .
                w_tmp = .
                maxindex(abs(A1[., basis[r]]), 1, idx_max, w_tmp)
                r_star = idx_max[1]
                keep_rows[r_star] = 0
                keep_slots[r] = 0
            }
        }
    }

    if (sum(keep_rows) < p) {
        keep_b = selectindex(keep_rows)
        A_sub = A[keep_b, .]
        b = b[keep_b]
        basis = select(basis, keep_slots)
        Binv = luinv(A_sub[., basis])
        if (missing(Binv)) {
            out.ok = 0
            out.obj = .
            return(out)
        }
        xb = Binv * b
        res2 = lp_revised_phase2(A_sub, c, b, basis, Binv, xb, max_iter)
    }
    else {
        Binv = luinv(A[., basis])
        if (missing(Binv)) {
            out.ok = 0
            out.obj = .
            return(out)
        }
        xb = Binv * b
        res2 = lp_revised_phase2(A, c, b, basis, Binv, xb, max_iter)
    }

    if (!res2.ok) {
        out.ok = 0
        out.obj = .
        return(out)
    }

    out.ok = 1
    out.x = J(q, 1, 0.0)
    for (r = 1; r <= cols(res2.basis); r++) {
        out.x[res2.basis[r]] = (res2.xb[r] > 0.0 ? res2.xb[r] : 0.0)
    }
    out.x = (dc') :* out.x
    out.obj = c_in * out.x
    out.basis = res2.basis
    out.xb = res2.xb
    out.Binv = res2.Binv
    return(out)
}

/* ---- DEA Stage 1 Batch Solver ---- */

real colvector solve_stage1_scores(
    real matrix X_eval,
    real matrix Y_eval,
    real matrix X_ref,
    real matrix Y_ref,
    string scalar orientation,
    string scalar rts,
    real scalar use_self_basis
)
{
    real scalar n_eval, n_ref, m, s, has_rts_row, has_rts_slack, p, q
    real scalar i, r, k, r0, k0, best_v, col_rad, idx_pos
    real rowvector in_scale, out_scale, c, basis
    real matrix Xs, Ys, Xe, Ye, A, Binv
    real colvector b, scores, xb
    struct LpSol scalar sol

    n_eval = rows(X_eval)
    n_ref = rows(X_ref)
    m = cols(X_ref)
    s = cols(Y_ref)

    in_scale = colmax(X_ref)
    out_scale = colmax(Y_ref)
    for (r = 1; r <= m; r++) {
        if (in_scale[r] < 1e-300) in_scale[r] = 1e-300
    }
    for (k = 1; k <= s; k++) {
        if (out_scale[k] < 1e-300) out_scale[k] = 1e-300
    }

    Xs = (X_ref :/ in_scale)'
    Ys = (Y_ref :/ out_scale)'
    Xe = (X_eval :/ in_scale)'
    Ye = (Y_eval :/ out_scale)'

    has_rts_row = (rts != "crs")
    has_rts_slack = (rts == "nirs" || rts == "ndrs")
    p = m + s + has_rts_row
    q = n_ref + 1 + m + s + has_rts_slack
    col_rad = n_ref + 1

    A = J(p, q, 0.0)
    A[1..m, 1..n_ref] = Xs
    A[(m+1)..(m+s), 1..n_ref] = Ys
    if (has_rts_row) A[p, 1..n_ref] = J(1, n_ref, 1.0)
    for (r = 1; r <= m; r++) A[r, col_rad + r] = 1.0
    for (k = 1; k <= s; k++) A[m + k, col_rad + m + k] = -1.0
    if (rts == "nirs") A[p, q] = 1.0
    else if (rts == "ndrs") A[p, q] = -1.0

    c = J(1, q, 0.0)
    c[col_rad] = (orientation == "input" ? 1.0 : -1.0)

    scores = J(n_eval, 1, .)
    b = J(p, 1, 0.0)
    if (has_rts_row) b[p] = 1.0

    for (i = 1; i <= n_eval; i++) {
        if (orientation == "input") {
            A[1..m, col_rad] = -Xe[., i]
            A[(m+1)..(m+s), col_rad] = J(s, 1, 0.0)
            b[1..m] = J(m, 1, 0.0)
            b[(m+1)..(m+s)] = Ye[., i]
        }
        else {
            A[1..m, col_rad] = J(m, 1, 0.0)
            A[(m+1)..(m+s), col_rad] = -Ye[., i]
            b[1..m] = Xe[., i]
            b[(m+1)..(m+s)] = J(s, 1, 0.0)
        }

        if (use_self_basis && n_eval == n_ref && rts != "ndrs") {
            r0 = 1
            best_v = Xe[1, i]
            for (r = 2; r <= m; r++) {
                if (Xe[r, i] > best_v) {
                    best_v = Xe[r, i]
                    r0 = r
                }
            }
            k0 = 1
            best_v = Ye[1, i]
            for (k = 2; k <= s; k++) {
                if (Ye[k, i] > best_v) {
                    best_v = Ye[k, i]
                    k0 = k
                }
            }
            basis = J(1, p, 0)
            basis[1] = col_rad
            basis[2] = i
            idx_pos = 3
            if (rts == "crs") {
                for (r = 1; r <= m; r++) {
                    if (r != r0) {
                        basis[idx_pos] = col_rad + r
                        idx_pos = idx_pos + 1
                    }
                }
                for (k = 1; k <= s; k++) {
                    if (k != k0) {
                        basis[idx_pos] = col_rad + m + k
                        idx_pos = idx_pos + 1
                    }
                }
            }
            else if (orientation == "input") {
                for (r = 1; r <= m; r++) {
                    if (r != r0) {
                        basis[idx_pos] = col_rad + r
                        idx_pos = idx_pos + 1
                    }
                }
                for (k = 1; k <= s; k++) {
                    basis[idx_pos] = col_rad + m + k
                    idx_pos = idx_pos + 1
                }
            }
            else {
                for (r = 1; r <= m; r++) {
                    basis[idx_pos] = col_rad + r
                    idx_pos = idx_pos + 1
                }
                for (k = 1; k <= s; k++) {
                    if (k != k0) {
                        basis[idx_pos] = col_rad + m + k
                        idx_pos = idx_pos + 1
                    }
                }
            }

            Binv = luinv(A[., basis])
            if (!missing(Binv)) {
                xb = Binv * b
                if (min(xb) >= -1e-10) {
                    sol = lp_revised_phase2(A, c, b, basis, Binv, xb, 600)
                    if (sol.ok) {
                        best_v = (orientation == "input" ? sol.obj : -sol.obj)
                        if (!missing(best_v) && best_v > 0.0) {
                            scores[i] = best_v
                            continue
                        }
                    }
                }
            }
        }

        sol = solve_lp_two_phase(A, b, c, 1, 800)
        if (sol.ok) {
            best_v = (orientation == "input" ? sol.obj : -sol.obj)
            if (!missing(best_v) && best_v > 0.0) {
                scores[i] = best_v
            }
        }
    }

    return(scores)
}

/* ---- Full Two-Stage DEA (Scores + Max-Slack + Scale Efficiency + FGL RTS) ---- */

struct DeaFullRes {
    string scalar orientation
    string scalar rts
    real scalar n_dmus
    real scalar mean_score
    real scalar geometric_mean_score
    real scalar n_weakly_efficient
    real scalar n_strongly_efficient
    real scalar has_rts
    string colvector dmu_ids
    real colvector scores
    real colvector shephard
    real colvector delta
    real colvector is_weakly
    real colvector is_strongly
    real colvector total_slack
    real matrix in_slacks
    real matrix out_slacks
    real colvector scale_eff
    string colvector rts_labels
}

struct DeaFullRes scalar solve_dea_full(
    real matrix X,
    real matrix Y,
    string colvector dmu_ids,
    string scalar orientation,
    string scalar rts,
    real scalar compute_slacks,
    real scalar compute_rts
)
{
    real scalar n, m, s, has_rts_row, has_rts_slack, p2, q2, i, r, k, obj_scale
    real scalar attempt_idx, ruiz_try, adj, solved
    real rowvector in_scale, out_scale, c2, eps_list
    real matrix Xs, Ys, A2, in_slacks, out_slacks
    real colvector scores, shephard, delta, b2, total_slack, scaled_slack
    real colvector weakly, strongly, crs_s, vrs_s, nirs_s, scale_eff, si, so
    string colvector rts_labels
    struct LpSol scalar sol2
    struct DeaFullRes scalar res

    n = rows(X)
    m = cols(X)
    s = cols(Y)

    scores = solve_stage1_scores(X, Y, X, Y, orientation, rts, 1)
    if (missing(scores) > 0) {
        _error(3498, "Infeasible Stage 1 DEA LP encountered")
    }
    if (orientation == "input") {
        scores = scores :- (scores :> 1.0) :* (scores :- 1.0)
    }
    else {
        scores = scores :+ (scores :< 1.0) :* (1.0 :- scores)
    }

    shephard = 1.0 :/ scores
    delta = (orientation == "input" ? shephard : scores)

    in_scale = colmax(X)
    out_scale = colmax(Y)
    for (r = 1; r <= m; r++) {
        if (in_scale[r] < 1e-300) in_scale[r] = 1e-300
    }
    for (k = 1; k <= s; k++) {
        if (out_scale[k] < 1e-300) out_scale[k] = 1e-300
    }

    in_slacks = J(n, m, 0.0)
    out_slacks = J(n, s, 0.0)
    total_slack = J(n, 1, 0.0)

    if (compute_slacks) {
        Xs = (X :/ in_scale)'
        Ys = (Y :/ out_scale)'
        obj_scale = max((max(in_scale), max(out_scale), 1.0))

        has_rts_row = (rts != "crs")
        has_rts_slack = (rts == "nirs" || rts == "ndrs")
        p2 = m + s + has_rts_row
        q2 = n + m + s + has_rts_slack

        A2 = J(p2, q2, 0.0)
        A2[1..m, 1..n] = Xs
        A2[(m+1)..(m+s), 1..n] = Ys
        if (has_rts_row) A2[p2, 1..n] = J(1, n, 1.0)
        for (r = 1; r <= m; r++) A2[r, n + r] = 1.0
        for (k = 1; k <= s; k++) A2[m + k, n + m + k] = -1.0
        if (rts == "nirs") A2[p2, q2] = 1.0
        else if (rts == "ndrs") A2[p2, q2] = -1.0

        c2 = J(1, q2, 0.0)
        for (r = 1; r <= m; r++) c2[n + r] = -in_scale[r] / obj_scale
        for (k = 1; k <= s; k++) c2[n + m + k] = -out_scale[k] / obj_scale

        b2 = J(p2, 1, 0.0)
        if (has_rts_row) b2[p2] = 1.0
        eps_list = (0.0, 1e-12, 1e-10)

        for (i = 1; i <= n; i++) {
            solved = 0
            for (attempt_idx = 1; attempt_idx <= 3; attempt_idx++) {
                adj = (orientation == "input" ? scores[i] * (1.0 + eps_list[attempt_idx]) : scores[i] * (1.0 - eps_list[attempt_idx]))
                if (orientation == "input") {
                    b2[1..m] = adj * Xs[., i]
                    b2[(m+1)..(m+s)] = Ys[., i]
                }
                else {
                    b2[1..m] = Xs[., i]
                    b2[(m+1)..(m+s)] = adj * Ys[., i]
                }
                for (ruiz_try = 0; ruiz_try <= 1; ruiz_try++) {
                    sol2 = solve_lp_two_phase(A2, b2, c2, ruiz_try, 800)
                    if (sol2.ok) {
                        si = sol2.x[(n+1)..(n+m)]
                        si = (si :* (si :> 0.0)) :* (in_scale')
                        so = sol2.x[(n+m+1)..(n+m+s)]
                        so = (so :* (so :> 0.0)) :* (out_scale')
                        in_slacks[i, .] = si'
                        out_slacks[i, .] = so'
                        total_slack[i] = sum(si) + sum(so)
                        solved = 1
                        break
                    }
                }
                if (solved) break
            }
            if (!solved) {
                _error(3498, "Stage 2 max-slack LP failed")
            }
        }
    }

    scaled_slack = rowsum(in_slacks :/ in_scale) + rowsum(out_slacks :/ out_scale)
    weakly = (abs(scores :- 1.0) :<= 1e-9)
    strongly = weakly :& (scaled_slack :<= 1e-9)

    res.has_rts = compute_rts
    if (compute_rts) {
        crs_s = (rts == "crs" ? scores : solve_stage1_scores(X, Y, X, Y, orientation, "crs", 1))
        vrs_s = (rts == "vrs" ? scores : solve_stage1_scores(X, Y, X, Y, orientation, "vrs", 1))
        nirs_s = (rts == "nirs" ? scores : solve_stage1_scores(X, Y, X, Y, orientation, "nirs", 1))
        scale_eff = (orientation == "input" ? crs_s :/ vrs_s : vrs_s :/ crs_s)
        scale_eff = scale_eff :* (scale_eff :> 0.0)
        scale_eff = scale_eff :- (scale_eff :> 1.0) :* (scale_eff :- 1.0)
        rts_labels = J(n, 1, "")
        for (i = 1; i <= n; i++) {
            if (abs(scale_eff[i] - 1.0) <= 1e-7) {
                rts_labels[i] = "Constant"
            }
            else if (abs(vrs_s[i] - nirs_s[i]) <= 1e-7) {
                rts_labels[i] = "Decreasing"
            }
            else {
                rts_labels[i] = "Increasing"
            }
        }
        res.scale_eff = scale_eff
        res.rts_labels = rts_labels
    }
    else {
        res.scale_eff = J(0, 1, .)
        res.rts_labels = J(0, 1, "")
    }

    res.orientation = (orientation == "input" ? "Input" : "Output")
    if (rts == "crs") res.rts = "Crs"
    else if (rts == "vrs") res.rts = "Vrs"
    else if (rts == "nirs") res.rts = "Nirs"
    else res.rts = "Ndrs"
    res.n_dmus = n
    res.mean_score = mean(scores)
    res.geometric_mean_score = exp(mean(ln(scores)))
    res.n_weakly_efficient = sum(weakly)
    res.n_strongly_efficient = sum(strongly)
    res.dmu_ids = dmu_ids
    res.scores = scores
    res.shephard = shephard
    res.delta = delta
    res.is_weakly = weakly
    res.is_strongly = strongly
    res.total_slack = total_slack
    res.in_slacks = in_slacks
    res.out_slacks = out_slacks
    return(res)
}

/* ---- Banker (1993) RTS F-Tests ---- */

struct BankerRtsRes {
    real scalar n_dmus
    real scalar f_exp
    real scalar p_exp
    real scalar f_hn
    real scalar p_hn
}

struct BankerRtsRes scalar banker_rts_test(real matrix X, real matrix Y)
{
    real scalar n, num_e, den_e, num_h, den_h
    real colvector crs_s, vrs_s, d_crs, d_vrs
    struct BankerRtsRes scalar out

    n = rows(X)
    crs_s = solve_stage1_scores(X, Y, X, Y, "input", "crs", 1)
    vrs_s = solve_stage1_scores(X, Y, X, Y, "input", "vrs", 1)
    d_crs = 1.0 :/ crs_s :- 1.0
    d_crs = d_crs :* (d_crs :> 0.0)
    d_vrs = 1.0 :/ vrs_s :- 1.0
    d_vrs = d_vrs :* (d_vrs :> 0.0)

    num_e = sum(d_crs)
    den_e = sum(d_vrs)
    if (den_e > 1e-15) {
        out.f_exp = (num_e / den_e > 1.0 ? num_e / den_e : 1.0)
    }
    else {
        out.f_exp = (num_e <= 1e-15 ? 1.0 : 1e15)
    }
    out.p_exp = Ftail(2 * n, 2 * n, out.f_exp)

    num_h = sum(d_crs :^ 2)
    den_h = sum(d_vrs :^ 2)
    if (den_h > 1e-15) {
        out.f_hn = (num_h / den_h > 1.0 ? num_h / den_h : 1.0)
    }
    else {
        out.f_hn = (num_h <= 1e-15 ? 1.0 : 1e15)
    }
    out.p_hn = Ftail(n, n, out.f_hn)
    out.n_dmus = n
    return(out)
}

/* ---- FGNZ (1994) Malmquist TFP Index ---- */

struct MalmquistRes {
    string scalar orientation
    string scalar from_period
    string scalar to_period
    real scalar n_dmus
    real scalar n_feasible
    real scalar n_infeasible
    real scalar geom_mean_ec
    real scalar geom_mean_tc
    real scalar geom_mean_tfp
    real scalar geom_mean_pec
    real scalar geom_mean_sec
    string colvector dmu_ids
    real colvector is_feasible
    real colvector d_t_t
    real colvector d_t1_t1
    real colvector d_t_t1
    real colvector d_t1_t
    real colvector ec
    real colvector tc
    real colvector tfp
    real colvector pec
    real colvector sec
}

struct MalmquistRes scalar solve_malmquist(
    real matrix X1,
    real matrix Y1,
    real matrix X2,
    real matrix Y2,
    string colvector dmu_ids,
    string scalar p1_label,
    string scalar p2_label,
    string scalar orientation
)
{
    real scalar n, i, vt1, vt, ecv, tcv, tfpv, pecv, secv, nf, ni
    real colvector d_tt, d_t1t1, d_tt1, d_t1t, v_t, v_t1
    real colvector is_f, ec, tc, tfp, pec, sec, idx_f
    struct MalmquistRes scalar out

    n = rows(X1)
    if (orientation == "input") {
        d_tt   = solve_stage1_scores(X1, Y1, X1, Y1, "input", "crs", 1)
        d_t1t1 = solve_stage1_scores(X2, Y2, X2, Y2, "input", "crs", 1)
        d_tt1  = solve_stage1_scores(X2, Y2, X1, Y1, "input", "crs", 0)
        d_t1t  = solve_stage1_scores(X1, Y1, X2, Y2, "input", "crs", 0)
        v_t    = solve_stage1_scores(X1, Y1, X1, Y1, "input", "vrs", 1)
        v_t1   = solve_stage1_scores(X2, Y2, X2, Y2, "input", "vrs", 1)
    }
    else {
        d_tt   = 1.0 :/ solve_stage1_scores(X1, Y1, X1, Y1, "output", "crs", 1)
        d_t1t1 = 1.0 :/ solve_stage1_scores(X2, Y2, X2, Y2, "output", "crs", 1)
        d_tt1  = 1.0 :/ solve_stage1_scores(X2, Y2, X1, Y1, "output", "crs", 0)
        d_t1t  = 1.0 :/ solve_stage1_scores(X1, Y1, X2, Y2, "output", "crs", 0)
        v_t    = 1.0 :/ solve_stage1_scores(X1, Y1, X1, Y1, "output", "vrs", 1)
        v_t1   = 1.0 :/ solve_stage1_scores(X2, Y2, X2, Y2, "output", "vrs", 1)
    }

    is_f = J(n, 1, 0)
    ec   = J(n, 1, .)
    tc   = J(n, 1, .)
    tfp  = J(n, 1, .)
    pec  = J(n, 1, .)
    sec  = J(n, 1, .)
    nf = 0
    ni = 0

    for (i = 1; i <= n; i++) {
        vt1 = d_tt1[i]
        vt  = d_t1t[i]
        if (!missing(vt1) && vt1 > 0.0 && !missing(vt) && vt > 0.0) {
            ecv  = d_t1t1[i] / d_tt[i]
            tcv  = sqrt((vt1 / d_t1t1[i]) * (d_tt[i] / vt))
            tfpv = ecv * tcv
            pecv = v_t1[i] / v_t[i]
            secv = ecv / pecv
            is_f[i] = 1
            ec[i]   = ecv
            tc[i]   = tcv
            tfp[i]  = tfpv
            pec[i]  = pecv
            sec[i]  = secv
            nf = nf + 1
        }
        else {
            ni = ni + 1
        }
    }

    idx_f = selectindex(is_f)
    out.orientation  = (orientation == "input" ? "Input" : "Output")
    out.from_period  = p1_label
    out.to_period    = p2_label
    out.n_dmus       = n
    out.n_feasible   = nf
    out.n_infeasible = ni
    out.geom_mean_ec  = exp(mean(ln(ec[idx_f])))
    out.geom_mean_tc  = exp(mean(ln(tc[idx_f])))
    out.geom_mean_tfp = exp(mean(ln(tfp[idx_f])))
    out.geom_mean_pec = exp(mean(ln(pec[idx_f])))
    out.geom_mean_sec = exp(mean(ln(sec[idx_f])))
    out.dmu_ids      = dmu_ids
    out.is_feasible  = is_f
    out.d_t_t        = d_tt
    out.d_t1_t1      = d_t1t1
    out.d_t_t1       = d_tt1
    out.d_t1_t       = d_t1t
    out.ec           = ec
    out.tc           = tc
    out.tfp          = tfp
    out.pec          = pec
    out.sec          = sec
    return(out)
}

/* ---- Simar & Wilson (1998) Smoothed Homogeneous Bootstrap ---- */

struct Sw98Res {
    real scalar bandwidth_used
    real scalar replications
    real scalar alpha
    real scalar seed
    real scalar mean_original_score
    real scalar mean_bias_corrected_score
    real scalar mean_bias
    string colvector dmu_ids
    real colvector orig
    real colvector bias
    real colvector bc
    real colvector se
    real colvector ci_lower
    real colvector ci_upper
    real colvector rec
    real colvector valid_reps
}

struct Sw98Res scalar simar_wilson_1998_bootstrap(
    real matrix X,
    real matrix Y,
    string colvector dmu_ids,
    real scalar reps,
    real scalar alpha,
    real scalar seed_val
)
{
    real scalar n, h, pop_var, rescale, b, i, p_lo, p_hi, mean_star, var_b, q_lo, q_hi
    real scalar beta_bar, att, raw_i, tilde_i, cand_i
    real colvector orig, idx, beta_star, s_star, ratio, col_b, col_v
    real colvector bias, bc, se, ci_lo, ci_hi, rec, vcnt
    real matrix all_scores, Xb
    struct Sw98Res scalar out

    n = rows(X)
    orig = solve_stage1_scores(X, Y, X, Y, "input", "vrs", 1)
    orig = orig :- (orig :> 1.0) :* (orig :- 1.0)
    h = silverman_reflected_bw(orig)
    pop_var = variance(orig) * (n - 1.0) / n
    rescale = (pop_var > 1e-24 && h > 0.0 ? sqrt(1.0 + (h * h) / pop_var) : 1.0)

    all_scores = J(reps, n, .)
    for (b = 1; b <= reps; b++) {
        idx = ceil(runiform(n, 1) * n)
        beta_star = orig[idx]
        beta_bar = mean(beta_star)
        if (pop_var <= 1e-24 || h <= 0.0) {
            s_star = beta_star
        }
        else {
            s_star = beta_star
            for (i = 1; i <= n; i++) {
                for (att = 1; att <= 1000; att++) {
                    raw_i = beta_star[i] + h * rnormal(1, 1, 0, 1)
                    tilde_i = (raw_i <= 1.0 ? raw_i : 2.0 - raw_i)
                    cand_i = beta_bar + (tilde_i - beta_bar) / rescale
                    if (cand_i > 1e-8 && cand_i <= 1.0 + 1e-12) {
                        s_star[i] = (cand_i > 1.0 ? 1.0 : cand_i)
                        break
                    }
                }
            }
        }
        ratio = orig :/ s_star
        Xb = X :* ratio
        col_b = solve_stage1_scores(X, Y, Xb, Y, "input", "vrs", 1)
        all_scores[b, .] = col_b'
    }

    p_lo = 0.5 * alpha
    p_hi = 1.0 - p_lo
    bias = J(n, 1, .)
    bc   = J(n, 1, .)
    se   = J(n, 1, .)
    ci_lo = J(n, 1, .)
    ci_hi = J(n, 1, .)
    rec  = J(n, 1, 0)
    vcnt = J(n, 1, 0)

    for (i = 1; i <= n; i++) {
        col_v = select(all_scores[., i], !missing(all_scores[., i]))
        mean_star = mean(col_v)
        bias[i] = mean_star - orig[i]
        bc[i]   = 2.0 * orig[i] - mean_star
        var_b   = variance(col_v)
        se[i]   = sqrt(var_b)
        q_lo    = quantile_type7_vec(col_v, p_lo)
        q_hi    = quantile_type7_vec(col_v, p_hi)
        ci_lo[i] = 2.0 * orig[i] - q_hi
        ci_hi[i] = 2.0 * orig[i] - q_lo
        rec[i]   = (var_b < (bias[i] * bias[i]) / 3.0)
        vcnt[i]  = rows(col_v)
    }

    out.bandwidth_used = h
    out.replications = reps
    out.alpha = alpha
    out.seed = seed_val
    out.mean_original_score = mean(orig)
    out.mean_bias_corrected_score = mean(bc)
    out.mean_bias = mean(bias)
    out.dmu_ids = dmu_ids
    out.orig = orig
    out.bias = bias
    out.bc = bc
    out.se = se
    out.ci_lower = ci_lo
    out.ci_upper = ci_hi
    out.rec = rec
    out.valid_reps = vcnt
    return(out)
}

/* ---- Left-Truncated Normal MLE (Analytical Gradient/Hessian + Thin QR) ---- */

struct TruncMleRes {
    real scalar n_obs
    real scalar dof
    real scalar converged
    real scalar iterations
    real scalar grad_norm
    real scalar grad_norm_qr
    real scalar log_likelihood
    real colvector beta
    real scalar sigma
    real scalar aic
    real scalar bic
    real scalar lr_statistic
    real scalar lr_p_value
    real colvector se_beta
    real scalar se_sigma
    real colvector z_beta
    real colvector p_beta
    real colvector rse_beta
    real scalar rse_sigma
    real colvector rz_beta
    real colvector rp_beta
}

void trunc_normal_eval_qr(
    real colvector theta,
    real colvector y,
    real matrix Q,
    real scalar c,
    real scalar nll_out,
    real colvector ng_out,
    real matrix nH_out
)
{
    real scalar m, k, eta, sigma, inv_s, inv_s2, i, zb_i, a_i, e_i
    real scalar log_phi_a, lam_i, kap_i, omk_i, ll_i, g_b_i, g_e_i, h_bb_w, h_be_i, h_ee_i
    real scalar x, d, h1, h2, h3, t_cf, half_ln_2pi, ll_sum
    real colvector zb, g_b, h_be, w, q_i

    m = rows(y)
    k = cols(Q)
    eta = theta[k + 1]
    if (eta > 50.0 || eta < -50.0) {
        nll_out = 1e30
        ng_out = J(k + 1, 1, 0.0)
        nH_out = I(k + 1)
        return
    }
    sigma = exp(eta)
    inv_s = 1.0 / sigma
    inv_s2 = inv_s * inv_s
    half_ln_2pi = 0.5 * ln(2.0 * pi())

    zb = Q * theta[1..k]
    ll_sum = 0.0
    g_b = J(k, 1, 0.0)
    g_e_i = 0.0
    h_be = J(k, 1, 0.0)
    h_ee_i = 0.0
    w = J(m, 1, 0.0)

    for (i = 1; i <= m; i++) {
        zb_i = zb[i]
        a_i = (zb_i - c) * inv_s
        if (a_i >= -5.0) {
            e_i = (y[i] - zb_i) * inv_s
            log_phi_a = lnnormal(a_i)
            lam_i = exp(lnnormalden(a_i) - log_phi_a)
            kap_i = lam_i * (a_i + lam_i)
            omk_i = (1.0 - kap_i > 0.0 ? 1.0 - kap_i : 0.0)
            ll_i  = -half_ln_2pi - eta - 0.5 * e_i * e_i - log_phi_a
            g_b_i = (e_i - lam_i) * inv_s
            g_e_i = g_e_i + (e_i * e_i - 1.0 + a_i * lam_i)
            h_bb_w = omk_i * inv_s2
            h_be_i = -(2.0 * e_i - lam_i + a_i * kap_i) * inv_s
            h_ee_i = h_ee_i + (-2.0 * e_i * e_i - a_i * lam_i + a_i * a_i * kap_i)
        }
        else {
            x = -a_i
            d = (y[i] - c) * inv_s
            h1 = laplace_tail_cf(x, 1)
            h2 = laplace_tail_cf(x, 2)
            h3 = laplace_tail_cf(x, 3)
            omk_i = (h1 * (h2 - h1) > 0.0 ? h1 * (h2 - h1) : 0.0)
            t_cf = (h1 * h2 * (h3 - h1) > 0.0 ? h1 * h2 * (h3 - h1) : 0.0)
            ll_i  = -eta - 0.5 * d * d - d * x + ln(x + h1)
            g_b_i = (d - h1) * inv_s
            g_e_i = g_e_i + (d * d + 2.0 * d * x - 1.0 - x * h1)
            h_bb_w = omk_i * inv_s2
            h_be_i = -(2.0 * d - t_cf) * inv_s
            h_ee_i = h_ee_i + (-2.0 * d * d - 4.0 * d * x + x * t_cf)
        }
        ll_sum = ll_sum + ll_i
        q_i = Q[i, .]'
        g_b = g_b + g_b_i * q_i
        h_be = h_be + h_be_i * q_i
        w[i] = h_bb_w
    }

    nll_out = -ll_sum
    ng_out = -(g_b \ g_e_i)
    nH_out = J(k + 1, k + 1, 0.0)
    nH_out[1..k, 1..k] = quadcross(Q, w, Q)
    nH_out[1..k, k + 1] = -h_be
    nH_out[k + 1, 1..k] = -h_be'
    nH_out[k + 1, k + 1] = -h_ee_i
}

real scalar trunc_normal_nll_only(
    real colvector theta,
    real colvector y,
    real matrix Q,
    real scalar c
)
{
    real scalar m, k, eta, sigma, inv_s, i, zb_i, a_i, e_i, x, d, h1, ll_i, ll_sum, half_ln_2pi
    real colvector zb
    m = rows(y)
    k = cols(Q)
    eta = theta[k + 1]
    if (eta > 50.0 || eta < -50.0) return(1e30)
    sigma = exp(eta)
    inv_s = 1.0 / sigma
    half_ln_2pi = 0.5 * ln(2.0 * pi())
    zb = Q * theta[1..k]
    ll_sum = 0.0
    for (i = 1; i <= m; i++) {
        zb_i = zb[i]
        a_i = (zb_i - c) * inv_s
        if (a_i >= -5.0) {
            e_i = (y[i] - zb_i) * inv_s
            ll_i = -half_ln_2pi - eta - 0.5 * e_i * e_i - lnnormal(a_i)
        }
        else {
            x = -a_i
            d = (y[i] - c) * inv_s
            h1 = laplace_tail_cf(x, 1)
            ll_i = -eta - 0.5 * d * d - d * x + ln(x + h1)
        }
        if (missing(ll_i)) return(1e30)
        ll_sum = ll_sum + ll_i
    }
    return(-ll_sum)
}

void trunc_normal_fit_fast(
    real colvector y,
    real matrix Q,
    real matrix R,
    real scalar c,
    real colvector init_beta,
    real scalar init_sigma,
    real colvector beta_out,
    real scalar sigma_out,
    real scalar ll_out,
    real scalar converged_out,
    real scalar grad_norm_out,
    real scalar iter_out
)
{
    real scalar m, k, sigma0, it, gn_q, mu, max_diag, lm, dir_deriv, alpha
    real scalar accepted, step_inf, nll, fn, gnorm2
    real colvector gamma0, resid, theta, ng_q, dp, cand, theta_new
    real matrix nH_q

    m = rows(y)
    k = cols(Q)
    if (rows(init_beta) == 0) {
        gamma0 = Q' * y
        resid = y - Q * gamma0
        sigma0 = sqrt(quadcross(resid, resid) / (m - k))
        if (sigma0 < 1e-3) sigma0 = 1e-3
    }
    else {
        gamma0 = R * init_beta
        sigma0 = (init_sigma > 1e-6 ? init_sigma : 1e-6)
    }

    theta = gamma0 \ ln(sigma0)
    nll = .
    ng_q = J(k + 1, 1, 0.0)
    nH_q = J(k + 1, k + 1, 0.0)
    converged_out = 0
    iter_out = 0

    for (it = 1; it <= 200; it++) {
        iter_out = it
        trunc_normal_eval_qr(theta, y, Q, c, nll, ng_q, nH_q)
        gn_q = max(abs(ng_q))
        if (gn_q <= 1e-10) {
            converged_out = 1
            break
        }

        dp = lusolve(nH_q, -ng_q)
        if (missing(dp) > 0 || (ng_q' * dp) >= 0.0) {
            max_diag = max(abs(diagonal(nH_q)))
            mu = 1e-6 * (max_diag > 1.0 ? max_diag : 1.0)
            dp = J(k + 1, 1, .)
            for (lm = 1; lm <= 24; lm++) {
                cand = lusolve(nH_q + mu * I(k + 1), -ng_q)
                if (missing(cand) == 0) {
                    if ((ng_q' * cand) < 0.0) {
                        dp = cand
                        break
                    }
                }
                mu = mu * 10.0
            }
            if (missing(dp) > 0) {
                gnorm2 = sqrt(quadcross(ng_q, ng_q))
                if (gnorm2 <= 0.0 || missing(gnorm2)) break
                dp = -ng_q / gnorm2
            }
        }

        dir_deriv = ng_q' * dp
        alpha = 1.0
        if (abs(dp[k + 1]) > 3.0) {
            alpha = (3.0 / abs(dp[k + 1]) < 1.0 ? 3.0 / abs(dp[k + 1]) : 1.0)
        }

        accepted = 0
        theta_new = theta
        for (lm = 1; lm <= 45; lm++) {
            cand = theta + alpha * dp
            if (cand[k + 1] > 20.0) cand[k + 1] = 20.0
            if (cand[k + 1] < -20.0) cand[k + 1] = -20.0
            fn = trunc_normal_nll_only(cand, y, Q, c)
            if (!missing(fn) && fn <= nll + 1e-4 * alpha * dir_deriv) {
                theta_new = cand
                accepted = 1
                break
            }
            alpha = alpha * 0.5
        }

        if (!accepted) {
            if (gn_q <= 1e-7) converged_out = 1
            break
        }

        step_inf = max(abs(theta_new - theta))
        theta = theta_new
        trunc_normal_eval_qr(theta, y, Q, c, nll, ng_q, nH_q)
        gn_q = max(abs(ng_q))
        if (gn_q <= 1e-10 && step_inf <= 1e-11) {
            converged_out = 1
            break
        }
        if (step_inf <= 1e-14 && gn_q <= 1e-7 * (1.0 + (abs(nll) < 1e3 ? abs(nll) : 1e3))) {
            converged_out = 1
            break
        }
    }

    beta_out = lusolve(R, theta[1..k])
    sigma_out = exp(theta[k + 1])
    ll_out = -nll
    grad_norm_out = gn_q
    if (gn_q <= 1e-7) converged_out = 1
}

void trunc_normal_cov_sandwich(
    real colvector y,
    real matrix Z,
    real scalar c,
    real colvector beta,
    real scalar sigma,
    real matrix cov_out,
    real matrix sand_out
)
{
    real scalar m, k, dim, inv_s, inv_s2, i, zb_i, a_i, e_i
    real scalar log_phi_a, lam_i, kap_i, omk_i, x, d, h1, h2, h3, t_cf, h_bs_i, h_ss_sum
    real colvector zb, w_bb, h_bs_vec, g_b_vec, g_s_vec
    real matrix info, scores, meat

    m = rows(y)
    k = cols(Z)
    dim = k + 1
    inv_s = 1.0 / sigma
    inv_s2 = inv_s * inv_s
    zb = Z * beta

    w_bb = J(m, 1, 0.0)
    h_bs_vec = J(m, 1, 0.0)
    g_b_vec = J(m, 1, 0.0)
    g_s_vec = J(m, 1, 0.0)
    h_ss_sum = 0.0

    for (i = 1; i <= m; i++) {
        zb_i = zb[i]
        a_i = (zb_i - c) * inv_s
        if (a_i >= -5.0) {
            e_i = (y[i] - zb_i) * inv_s
            log_phi_a = lnnormal(a_i)
            lam_i = exp(lnnormalden(a_i) - log_phi_a)
            kap_i = lam_i * (a_i + lam_i)
            omk_i = (1.0 - kap_i > 0.0 ? 1.0 - kap_i : 0.0)
            w_bb[i] = omk_i * inv_s2
            h_bs_vec[i] = (2.0 * e_i - lam_i + a_i * kap_i) * inv_s2
            h_ss_sum = h_ss_sum + (1.0 - 3.0 * e_i * e_i - 2.0 * a_i * lam_i + a_i * a_i * kap_i) * inv_s2
            g_b_vec[i] = (e_i - lam_i) * inv_s
            g_s_vec[i] = (e_i * e_i - 1.0 + a_i * lam_i) * inv_s
        }
        else {
            x = -a_i
            d = (y[i] - c) * inv_s
            h1 = laplace_tail_cf(x, 1)
            h2 = laplace_tail_cf(x, 2)
            h3 = laplace_tail_cf(x, 3)
            omk_i = (h1 * (h2 - h1) > 0.0 ? h1 * (h2 - h1) : 0.0)
            t_cf = (h1 * h2 * (h3 - h1) > 0.0 ? h1 * h2 * (h3 - h1) : 0.0)
            w_bb[i] = omk_i * inv_s2
            h_bs_vec[i] = (2.0 * d - t_cf) * inv_s2
            h_ss_sum = h_ss_sum + (1.0 - 3.0 * d * d - 6.0 * d * x + x * h1 + x * t_cf) * inv_s2
            g_b_vec[i] = (d - h1) * inv_s
            g_s_vec[i] = (d * d + 2.0 * d * x - 1.0 - x * h1) * inv_s
        }
    }

    info = J(dim, dim, 0.0)
    info[1..k, 1..k] = quadcross(Z, w_bb, Z)
    h_bs_i = 0.0
    info[1..k, dim] = Z' * h_bs_vec
    info[dim, 1..k] = info[1..k, dim]'
    info[dim, dim] = -h_ss_sum
    cov_out = luinv(info)

    scores = (Z :* g_b_vec), g_s_vec
    meat = quadcross(scores, scores)
    sand_out = (m / (m - k - 1.0)) * (cov_out * meat * cov_out)
}

/* ---- Build Full TruncMleRes from Built-in Stata `truncreg` + QR Fallback ---- */

struct TruncMleRes scalar build_trunc_mle_from_stata(
    real colvector y,
    real matrix Z,
    real scalar c
)
{
    real scalar k, dim, sigma, tr_sigma, tr_rc, has_vr, hc1, n_params, nll_z, nll_q
    real scalar ll_full, ll_null, n_obs, converged, n_iter, jac_sig, gn_q_out, it_out
    real scalar sigma_null, ll_null_fb, conv_null, gn_null, it_null
    real rowvector perm, stata_b
    real colvector beta, se_b, rse_b, theta_z, ng_z, ng_q, beta_fb, beta_null
    real matrix cov, sand, nH_z, nH_q, H_qr, tau_qr, Q, R, stata_V, stata_Vr, J_jac
    real matrix H_n, tau_n, Q_n, R_n
    struct TruncMleRes scalar out

    k = cols(Z)
    n_obs = rows(y)
    dim = k + 1

    H_qr = .
    tau_qr = .
    R = .
    hqrd(Z, H_qr, tau_qr, R)
    Q = hqrdq1(H_qr, tau_qr)

    tr_rc = st_numscalar("_tr_rc")
    has_vr = st_numscalar("_tr_has_vr")
    converged = 0
    beta = J(k, 1, .)
    sigma = .
    ll_full = .
    ll_null = .
    n_iter = 0
    cov = J(dim, dim, .)
    sand = J(dim, dim, .)

    if (tr_rc == 0) {
        stata_b = st_matrix("_tr_b")
        stata_V = st_matrix("_tr_V")
        tr_sigma = st_numscalar("_tr_sigma")
        ll_full = st_numscalar("_tr_ll")
        ll_null = st_numscalar("_tr_ll_null")
        n_iter = st_numscalar("_tr_ic")
        converged = st_numscalar("_tr_conv")

        if (cols(stata_b) == dim && !missing(tr_sigma)) {
            perm = k, (1..(k - 1))
            beta = stata_b[1, perm]'
            if (abs(stata_b[1, dim] - tr_sigma) <= 1e-6 * (1.0 + abs(tr_sigma))) {
                sigma = stata_b[1, dim]
                jac_sig = 1.0
            }
            else {
                sigma = exp(stata_b[1, dim])
                jac_sig = sigma
            }

            nll_q = 0.0
            ng_q = J(dim, 1, 0.0)
            nH_q = J(dim, dim, 0.0)
            trunc_normal_eval_qr((R * beta) \ ln(sigma), y, Q, c, nll_q, ng_q, nH_q)

            if (converged && max(abs(ng_q)) <= 1e-6 && missing(stata_V) == 0) {
                J_jac = I(dim)
                J_jac[dim, dim] = jac_sig

                cov = J(dim, dim, 0.0)
                cov[1..k, 1..k] = stata_V[perm, perm]
                cov[1..k, dim]  = stata_V[perm, dim]
                cov[dim, 1..k]  = stata_V[dim, perm]
                cov[dim, dim]   = stata_V[dim, dim]
                cov = J_jac * cov * J_jac'

                if (has_vr) {
                    stata_Vr = st_matrix("_tr_Vr")
                    hc1 = (n_obs - 1.0) / (n_obs - k - 1.0)
                    sand = J(dim, dim, 0.0)
                    sand[1..k, 1..k] = stata_Vr[perm, perm] * hc1
                    sand[1..k, dim]  = stata_Vr[perm, dim] * hc1
                    sand[dim, 1..k]  = stata_Vr[dim, perm] * hc1
                    sand[dim, dim]   = stata_Vr[dim, dim] * hc1
                    sand = J_jac * sand * J_jac'
                }
                else {
                    trunc_normal_cov_sandwich(y, Z, c, beta, sigma, cov, sand)
                }
            }
            else {
                converged = 0
            }
        }
        else {
            converged = 0
        }
    }

    if (!converged) {
        beta_fb = J(k, 1, .)
        gn_q_out = .
        it_out = 0
        trunc_normal_fit_fast(y, Q, R, c, beta, sigma, beta_fb, sigma, ll_full, converged, gn_q_out, it_out)
        beta = beta_fb
        n_iter = n_iter + it_out
        trunc_normal_cov_sandwich(y, Z, c, beta, sigma, cov, sand)
    }

    if (missing(ll_null) && k > 1) {
        H_n = .
        tau_n = .
        R_n = .
        hqrd(J(n_obs, 1, 1.0), H_n, tau_n, R_n)
        Q_n = hqrdq1(H_n, tau_n)
        beta_null = J(0, 1, .)
        sigma_null = .
        ll_null_fb = .
        conv_null = 0
        gn_null = .
        it_null = 0
        trunc_normal_fit_fast(y, Q_n, R_n, c, beta_null, ., beta_null, sigma_null, ll_null_fb, conv_null, gn_null, it_null)
        ll_null = ll_null_fb
    }

    nll_z = 0.0
    ng_z = J(dim, 1, 0.0)
    nH_z = J(dim, dim, 0.0)
    theta_z = beta \ ln(sigma)
    trunc_normal_eval_qr(theta_z, y, Z, c, nll_z, ng_z, nH_z)

    nll_q = 0.0
    ng_q = J(dim, 1, 0.0)
    nH_q = J(dim, dim, 0.0)
    trunc_normal_eval_qr((R * beta) \ ln(sigma), y, Q, c, nll_q, ng_q, nH_q)

    se_b = sqrt((diagonal(cov[1..k, 1..k]) :> 0.0) :* diagonal(cov[1..k, 1..k]))
    rse_b = sqrt((diagonal(sand[1..k, 1..k]) :> 0.0) :* diagonal(sand[1..k, 1..k]))
    n_params = k + 1

    out.n_obs = n_obs
    out.dof = n_obs - k - 1
    out.converged = (converged || max(abs(ng_q)) <= 1e-7 || max(abs(ng_z)) <= 1e-7)
    out.iterations = n_iter
    out.grad_norm = max(abs(ng_z))
    out.grad_norm_qr = max(abs(ng_q))
    out.log_likelihood = ll_full
    out.beta = beta
    out.sigma = sigma
    out.aic = -2.0 * ll_full + 2.0 * n_params
    out.bic = -2.0 * ll_full + n_params * ln(n_obs)
    out.lr_statistic = (2.0 * (ll_full - ll_null) > 0.0 ? 2.0 * (ll_full - ll_null) : 0.0)
    out.lr_p_value = chi2tail(k - 1, out.lr_statistic)
    out.se_beta = se_b
    out.se_sigma = sqrt((cov[dim, dim] > 0.0 ? cov[dim, dim] : 0.0))
    out.z_beta = beta :/ se_b
    out.p_beta = 2.0 * normal(-abs(out.z_beta))
    out.rse_beta = rse_b
    out.rse_sigma = sqrt((sand[dim, dim] > 0.0 ? sand[dim, dim] : 0.0))
    out.rz_beta = beta :/ rse_b
    out.rp_beta = 2.0 * normal(-abs(out.rz_beta))
    return(out)
}

/* ---- Simar & Wilson (2007) Parametric Bootstrap Summaries ---- */

struct ParamBootCoef {
    string scalar name
    real scalar estimate
    real scalar b_mean
    real scalar b_bias
    real scalar b_se
    real scalar ci_lower
    real scalar ci_upper
    real scalar q_lower
    real scalar q_upper
    real scalar p_val
}

struct ParamBootCoef scalar summarize_param_boot(
    string scalar name,
    real scalar est,
    real colvector draws,
    real scalar alpha
)
{
    real scalar m_mean, se_b, q_lo, q_hi, n_le, n_ge, min_t
    real colvector reflected
    struct ParamBootCoef scalar out
    m_mean = mean(draws)
    se_b = sqrt(variance(draws))
    q_lo = quantile_type7_vec(draws, 0.5 * alpha)
    q_hi = quantile_type7_vec(draws, 1.0 - 0.5 * alpha)
    reflected = 2.0 * est :- draws
    n_le = sum(reflected :<= 0.0)
    n_ge = sum(reflected :>= 0.0)
    min_t = (n_le < n_ge ? n_le : n_ge)
    out.name = name
    out.estimate = est
    out.b_mean = m_mean
    out.b_bias = m_mean - est
    out.b_se = se_b
    out.ci_lower = 2.0 * est - q_hi
    out.ci_upper = 2.0 * est - q_lo
    out.q_lower = q_lo
    out.q_upper = q_hi
    out.p_val = (2.0 * (min_t + 1.0) / (rows(draws) + 1.0) < 1.0 ? 2.0 * (min_t + 1.0) / (rows(draws) + 1.0) : 1.0)
    return(out)
}

struct ParamBootRes {
    real scalar valid_reps
    struct ParamBootCoef colvector coefs
    struct ParamBootCoef scalar sig
}

struct ParamBootRes scalar run_parametric_trunc_boot(
    real matrix Z,
    real colvector beta_hat,
    real scalar sigma_hat,
    real scalar reps,
    real scalar alpha,
    string colvector cov_names
)
{
    real scalar m, k, b, j, valid, sig_b, ll_b, conv_b, gn_b, it_b
    real colvector mu, y_star, beta_b, s_draws
    real matrix H_qr, tau_qr, Q, R, b_draws
    struct ParamBootRes scalar out

    m = rows(Z)
    k = cols(Z)
    H_qr = .
    tau_qr = .
    R = .
    hqrd(Z, H_qr, tau_qr, R)
    Q = hqrdq1(H_qr, tau_qr)

    mu = Z * beta_hat
    b_draws = J(reps, k, .)
    s_draws = J(reps, 1, .)
    valid = 0

    for (b = 1; b <= reps; b++) {
        y_star = sample_left_trunc_normal_vec(mu, sigma_hat, 1.0)
        beta_b = J(k, 1, .)
        sig_b = .
        ll_b = .
        conv_b = 0
        gn_b = .
        it_b = 0
        trunc_normal_fit_fast(y_star, Q, R, 1.0, beta_hat, sigma_hat, beta_b, sig_b, ll_b, conv_b, gn_b, it_b)
        if (conv_b && !missing(sig_b) && missing(beta_b) == 0) {
            valid = valid + 1
            b_draws[valid, .] = beta_b'
            s_draws[valid] = sig_b
        }
    }

    if (valid <= 1) {
        _error(3498, "Insufficient valid parametric bootstrap draws")
    }
    b_draws = b_draws[1..valid, .]
    s_draws = s_draws[1..valid]
    out.valid_reps = valid
    out.coefs = ParamBootCoef(k, 1)
    for (j = 1; j <= k; j++) {
        out.coefs[j] = summarize_param_boot(cov_names[j], beta_hat[j], b_draws[., j], alpha)
    }
    out.sig = summarize_param_boot("sigma", sigma_hat, s_draws, alpha)
    return(out)
}

real colvector sw07_alg2_l1_stage(
    real matrix X,
    real matrix Y,
    real matrix Z,
    real colvector orig_delta,
    real colvector beta_s1,
    real scalar sigma_s1,
    real scalar l1_reps
)
{
    real scalar n, b, i
    real colvector mu_all, d_star, sc_b, bc_delta, vals
    real matrix l1_deltas, Xb
    n = rows(X)
    mu_all = Z * beta_s1
    l1_deltas = J(l1_reps, n, .)
    for (b = 1; b <= l1_reps; b++) {
        d_star = sample_left_trunc_normal_vec(mu_all, sigma_s1, 1.0)
        Xb = X :* (d_star :/ orig_delta)
        sc_b = solve_stage1_scores(X, Y, Xb, Y, "input", "vrs", 1)
        l1_deltas[b, .] = (1.0 :/ sc_b)'
    }
    bc_delta = J(n, 1, .)
    for (i = 1; i <= n; i++) {
        vals = select(l1_deltas[., i], !missing(l1_deltas[., i]))
        bc_delta[i] = 2.0 * orig_delta[i] - mean(vals)
    }
    return(bc_delta)
}

/* ---- JSON Serialization Helpers (Compact 1-Line DMU Entries) ---- */

void emit_dea_json(string scalar ind, struct DeaFullRes scalar r)
{
    real scalar i, n
    string scalar sep, line, rts_part
    n = r.n_dmus

    jadd(ind + "{")
    jadd(ind + "  " + jquote("orientation") + ": " + jquote(r.orientation) + ",")
    jadd(ind + "  " + jquote("rts") + ": " + jquote(r.rts) + ",")
    jadd(ind + "  " + jquote("n_dmus") + ": " + jint(r.n_dmus) + ",")
    jadd(ind + "  " + jquote("mean_score") + ": " + jnum(r.mean_score) + ",")
    jadd(ind + "  " + jquote("geometric_mean_score") + ": " + jnum(r.geometric_mean_score) + ",")
    jadd(ind + "  " + jquote("n_weakly_efficient") + ": " + jint(r.n_weakly_efficient) + ",")
    jadd(ind + "  " + jquote("n_strongly_efficient") + ": " + jint(r.n_strongly_efficient) + ",")
    jadd(ind + "  " + jquote("dmus") + ": [")
    for (i = 1; i <= n; i++) {
        sep = (i < n ? "," : "")
        if (r.has_rts) {
            rts_part = jquote("scale_efficiency") + ": " + jnum(r.scale_eff[i]) + ", " +
                jquote("rts_classification") + ": " + jquote(r.rts_labels[i])
        }
        else {
            rts_part = jquote("scale_efficiency") + ": null, " +
                jquote("rts_classification") + ": null"
        }
        line = ind + "    {" +
            jquote("dmu_index") + ": " + jint(i - 1) + ", " +
            jquote("dmu_id") + ": " + jquote(r.dmu_ids[i]) + ", " +
            jquote("score") + ": " + jnum(r.scores[i]) + ", " +
            jquote("shephard_distance") + ": " + jnum(r.shephard[i]) + ", " +
            jquote("inefficiency_delta") + ": " + jnum(r.delta[i]) + ", " +
            jquote("is_weakly_efficient") + ": " + jbool(r.is_weakly[i]) + ", " +
            jquote("is_strongly_efficient") + ": " + jbool(r.is_strongly[i]) + ", " +
            jquote("total_slack") + ": " + jnum(r.total_slack[i]) + ", " +
            jquote("input_slacks") + ": " + jrow_inline(r.in_slacks[i, .]) + ", " +
            jquote("output_slacks") + ": " + jrow_inline(r.out_slacks[i, .]) + ", " +
            rts_part + "}" + sep
        jadd(line)
    }
    jadd(ind + "  ]")
    jadd(ind + "}")
}

void emit_malmquist_json(string scalar ind, struct MalmquistRes scalar r)
{
    real scalar i, n
    string scalar sep, line
    n = r.n_dmus
    jadd(ind + "{")
    jadd(ind + "  " + jquote("orientation") + ": " + jquote(r.orientation) + ",")
    jadd(ind + "  " + jquote("decompose_vrs") + ": true,")
    jadd(ind + "  " + jquote("overall_geom_mean_ec") + ": " + jnum(r.geom_mean_ec) + ",")
    jadd(ind + "  " + jquote("overall_geom_mean_tc") + ": " + jnum(r.geom_mean_tc) + ",")
    jadd(ind + "  " + jquote("overall_geom_mean_tfp") + ": " + jnum(r.geom_mean_tfp) + ",")
    jadd(ind + "  " + jquote("overall_geom_mean_pec") + ": " + jnum(r.geom_mean_pec) + ",")
    jadd(ind + "  " + jquote("overall_geom_mean_sec") + ": " + jnum(r.geom_mean_sec) + ",")
    jadd(ind + "  " + jquote("transitions") + ": [")
    jadd(ind + "    {")
    jadd(ind + "      " + jquote("from_period") + ": " + jquote(r.from_period) + ",")
    jadd(ind + "      " + jquote("to_period") + ": " + jquote(r.to_period) + ",")
    jadd(ind + "      " + jquote("n_feasible") + ": " + jint(r.n_feasible) + ",")
    jadd(ind + "      " + jquote("n_infeasible") + ": " + jint(r.n_infeasible) + ",")
    jadd(ind + "      " + jquote("geom_mean_ec") + ": " + jnum(r.geom_mean_ec) + ",")
    jadd(ind + "      " + jquote("geom_mean_tc") + ": " + jnum(r.geom_mean_tc) + ",")
    jadd(ind + "      " + jquote("geom_mean_tfp") + ": " + jnum(r.geom_mean_tfp) + ",")
    jadd(ind + "      " + jquote("geom_mean_pec") + ": " + jnum(r.geom_mean_pec) + ",")
    jadd(ind + "      " + jquote("geom_mean_sec") + ": " + jnum(r.geom_mean_sec) + ",")
    jadd(ind + "      " + jquote("dmus") + ": [")
    for (i = 1; i <= n; i++) {
        sep = (i < n ? "," : "")
        line = ind + "        {" +
            jquote("dmu_index") + ": " + jint(i - 1) + ", " +
            jquote("dmu_id") + ": " + jquote(r.dmu_ids[i]) + ", " +
            jquote("is_feasible") + ": " + jbool(r.is_feasible[i]) + ", " +
            jquote("d_t_t") + ": " + jnum(r.d_t_t[i]) + ", " +
            jquote("d_t1_t1") + ": " + jnum(r.d_t1_t1[i]) + ", " +
            jquote("d_t_t1") + ": " + jnum(r.d_t_t1[i]) + ", " +
            jquote("d_t1_t") + ": " + jnum(r.d_t1_t[i]) + ", " +
            jquote("efficiency_change") + ": " + jnum(r.ec[i]) + ", " +
            jquote("technical_change") + ": " + jnum(r.tc[i]) + ", " +
            jquote("tfp_change") + ": " + jnum(r.tfp[i]) + ", " +
            jquote("pure_efficiency_change") + ": " + jnum(r.pec[i]) + ", " +
            jquote("scale_efficiency_change") + ": " + jnum(r.sec[i]) + "}" + sep
        jadd(line)
    }
    jadd(ind + "      ]")
    jadd(ind + "    }")
    jadd(ind + "  ]")
    jadd(ind + "}")
}

void emit_num_array(string scalar ind, string scalar key, real colvector v, real scalar trailing_comma)
{
    real scalar i, n
    string scalar line
    n = rows(v)
    if (n <= 12) {
        jadd(ind + jquote(key) + ": " + jrow_inline(v') + (trailing_comma ? "," : ""))
        return
    }
    jadd(ind + jquote(key) + ": [")
    for (i = 1; i <= n; i++) {
        line = ind + "  " + jnum(v[i]) + (i < n ? "," : "")
        jadd(line)
    }
    jadd(ind + "]" + (trailing_comma ? "," : ""))
}

void emit_trunc_mle_json(string scalar ind, struct TruncMleRes scalar m)
{
    jadd(ind + "{")
    jadd(ind + "  " + jquote("n_obs") + ": " + jint(m.n_obs) + ",")
    jadd(ind + "  " + jquote("dof") + ": " + jint(m.dof) + ",")
    jadd(ind + "  " + jquote("converged") + ": " + jbool(m.converged) + ",")
    jadd(ind + "  " + jquote("iterations") + ": " + jint(m.iterations) + ",")
    jadd(ind + "  " + jquote("grad_norm") + ": " + jnum(m.grad_norm) + ",")
    jadd(ind + "  " + jquote("grad_norm_qr") + ": " + jnum(m.grad_norm_qr) + ",")
    jadd(ind + "  " + jquote("log_likelihood") + ": " + jnum(m.log_likelihood) + ",")
    emit_num_array(ind + "  ", "beta", m.beta, 1)
    jadd(ind + "  " + jquote("sigma") + ": " + jnum(m.sigma) + ",")
    jadd(ind + "  " + jquote("aic") + ": " + jnum(m.aic) + ",")
    jadd(ind + "  " + jquote("bic") + ": " + jnum(m.bic) + ",")
    jadd(ind + "  " + jquote("lr_statistic") + ": " + jnum(m.lr_statistic) + ",")
    jadd(ind + "  " + jquote("lr_p_value") + ": " + jnum(m.lr_p_value) + ",")
    emit_num_array(ind + "  ", "std_errors_beta", m.se_beta, 1)
    jadd(ind + "  " + jquote("std_error_sigma") + ": " + jnum(m.se_sigma) + ",")
    emit_num_array(ind + "  ", "z_stats_beta", m.z_beta, 1)
    emit_num_array(ind + "  ", "p_values_beta", m.p_beta, 1)
    emit_num_array(ind + "  ", "robust_std_errors_beta", m.rse_beta, 1)
    jadd(ind + "  " + jquote("robust_std_error_sigma") + ": " + jnum(m.rse_sigma) + ",")
    emit_num_array(ind + "  ", "robust_z_stats_beta", m.rz_beta, 1)
    emit_num_array(ind + "  ", "robust_p_values_beta", m.rp_beta, 0)
    jadd(ind + "}")
}

void emit_param_boot_coef(string scalar ind, struct ParamBootCoef scalar c)
{
    jadd(ind + "{")
    jadd(ind + "  " + jquote("name") + ": " + jquote(c.name) + ",")
    jadd(ind + "  " + jquote("estimate") + ": " + jnum(c.estimate) + ",")
    jadd(ind + "  " + jquote("bootstrap_mean") + ": " + jnum(c.b_mean) + ",")
    jadd(ind + "  " + jquote("bootstrap_bias") + ": " + jnum(c.b_bias) + ",")
    jadd(ind + "  " + jquote("bootstrap_std_err") + ": " + jnum(c.b_se) + ",")
    jadd(ind + "  " + jquote("ci_lower") + ": " + jnum(c.ci_lower) + ",")
    jadd(ind + "  " + jquote("ci_upper") + ": " + jnum(c.ci_upper) + ",")
    jadd(ind + "  " + jquote("quantile_lower") + ": " + jnum(c.q_lower) + ",")
    jadd(ind + "  " + jquote("quantile_upper") + ": " + jnum(c.q_upper) + ",")
    jadd(ind + "  " + jquote("p_value_two_sided") + ": " + jnum(c.p_val))
    jadd(ind + "}")
}

void emit_sw98_json(string scalar ind, struct Sw98Res scalar s)
{
    real scalar i, n
    string scalar line
    n = rows(s.orig)
    jadd(ind + "{")
    jadd(ind + "  " + jquote("orientation") + ": " + jquote("Input") + ",")
    jadd(ind + "  " + jquote("rts") + ": " + jquote("Vrs") + ",")
    jadd(ind + "  " + jquote("bandwidth_used") + ": " + jnum(s.bandwidth_used) + ",")
    jadd(ind + "  " + jquote("replications") + ": " + jint(s.replications) + ",")
    jadd(ind + "  " + jquote("alpha") + ": " + jnum(s.alpha) + ",")
    jadd(ind + "  " + jquote("seed") + ": " + jint(s.seed) + ",")
    jadd(ind + "  " + jquote("mean_original_score") + ": " + jnum(s.mean_original_score) + ",")
    jadd(ind + "  " + jquote("mean_bias_corrected_score") + ": " + jnum(s.mean_bias_corrected_score) + ",")
    jadd(ind + "  " + jquote("mean_bias") + ": " + jnum(s.mean_bias) + ",")
    jadd(ind + "  " + jquote("dmus") + ": [")
    for (i = 1; i <= n; i++) {
        line = ind + "    {" +
            jquote("dmu_index") + ": " + jint(i - 1) + ", " +
            jquote("dmu_id") + ": " + jquote(s.dmu_ids[i]) + ", " +
            jquote("original_score") + ": " + jnum(s.orig[i]) + ", " +
            jquote("bias") + ": " + jnum(s.bias[i]) + ", " +
            jquote("bias_corrected_score") + ": " + jnum(s.bc[i]) + ", " +
            jquote("bootstrap_std_err") + ": " + jnum(s.se[i]) + ", " +
            jquote("ci_lower") + ": " + jnum(s.ci_lower[i]) + ", " +
            jquote("ci_upper") + ": " + jnum(s.ci_upper[i]) + ", " +
            jquote("bias_correction_recommended") + ": " + jbool(s.rec[i]) + ", " +
            jquote("valid_replications") + ": " + jint(s.valid_reps[i]) + "}" + (i < n ? "," : "")
        jadd(line)
    }
    jadd(ind + "  ]")
    jadd(ind + "}")
}

/* ---- Compiled Suite Drivers (All Structs Strictly Function-Local) ---- */

void run_parity_suite()
{
    external string colvector _G_JPARITY
    external string colvector _JBUF
    external real scalar _JPOS
    external real scalar _G_p_det_ms
    real scalar ccr_in_ms, ccr_out_ms, bcc_in_ms, bcc_out_ms, banker_ms, malm_ms, sw98_ms, sw07_ms
    real scalar rc, j, k, total_ms
    string colvector p_per, p_ids_all, p_ids, cov_names
    real colvector p_m1, p_m2, row_idx1, int_idx, s2_idx, a2_bc_delta
    real matrix X1, Y1, X2, Y2, Z
    struct DeaFullRes scalar ccr_in, ccr_out, bcc_in, bcc_out
    struct BankerRtsRes scalar bank_rts
    struct MalmquistRes scalar malm_out, malm_in
    struct Sw98Res scalar sw98
    struct TruncMleRes scalar tr_mle, a2_s2mle
    struct ParamBootRes scalar a1, a2

    cov_names = ("intercept" \ "log_total_assets" \ "tier1_leverage_ratio_pct" \ "loans_to_assets")
    p_per = st_sdata(., "period")
    p_ids_all = st_sdata(., "dmu_id")
    p_m1 = (p_per :== "2024-12-31")
    p_m2 = (p_per :== "2025-12-31")

    p_ids = select(p_ids_all, p_m1)
    X1 = select(st_data(., ("total_deposits", "total_equity", "interest_expense")), p_m1)
    Y1 = select(st_data(., ("total_loans_net", "other_earning_assets", "interest_income")), p_m1)
    X2 = select(st_data(., ("total_deposits", "total_equity", "interest_expense")), p_m2)
    Y2 = select(st_data(., ("total_loans_net", "other_earning_assets", "interest_income")), p_m2)
    Z  = J(rows(X1), 1, 1.0), select(st_data(., ("log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets")), p_m1)

    timer_clear(11)
    timer_on(11)
    ccr_in = solve_dea_full(X1, Y1, p_ids, "input", "crs", 1, 0)
    timer_off(11)
    ccr_in_ms = timer_value(11)[1] * 1000.0

    timer_clear(12)
    timer_on(12)
    ccr_out = solve_dea_full(X1, Y1, p_ids, "output", "crs", 1, 0)
    timer_off(12)
    ccr_out_ms = timer_value(12)[1] * 1000.0

    timer_clear(13)
    timer_on(13)
    bcc_in = solve_dea_full(X1, Y1, p_ids, "input", "vrs", 1, 1)
    timer_off(13)
    bcc_in_ms = timer_value(13)[1] * 1000.0

    timer_clear(14)
    timer_on(14)
    bcc_out = solve_dea_full(X1, Y1, p_ids, "output", "vrs", 1, 1)
    timer_off(14)
    bcc_out_ms = timer_value(14)[1] * 1000.0

    timer_clear(15)
    timer_on(15)
    bank_rts = banker_rts_test(X1, Y1)
    timer_off(15)
    banker_ms = timer_value(15)[1] * 1000.0

    timer_clear(16)
    timer_on(16)
    malm_out = solve_malmquist(X1, Y1, X2, Y2, p_ids, "2024-12-31", "2025-12-31", "output")
    malm_in  = solve_malmquist(X1, Y1, X2, Y2, p_ids, "2024-12-31", "2025-12-31", "input")
    timer_off(16)
    malm_ms = timer_value(16)[1] * 1000.0

    timer_clear(17)
    timer_on(17)
    sw98 = simar_wilson_1998_bootstrap(X1, Y1, p_ids, 200, 0.05, 42)
    timer_off(17)
    sw98_ms = timer_value(17)[1] * 1000.0

    timer_clear(18)
    timer_on(18)
    row_idx1 = selectindex(p_m1)
    st_store(row_idx1, "_y_s1", bcc_in.delta)
    rc = _stata("run_stata_truncreg _y_s1 1.000000001", 1)

    int_idx = selectindex(bcc_in.delta :> (1.0 + 1e-9))
    tr_mle = build_trunc_mle_from_stata(bcc_in.delta[int_idx], Z[int_idx, .], 1.0)
    a1 = run_parametric_trunc_boot(Z[int_idx, .], tr_mle.beta, tr_mle.sigma, 200, 0.05, cov_names)

    a2_bc_delta = sw07_alg2_l1_stage(X1, Y1, Z, bcc_in.delta, tr_mle.beta, tr_mle.sigma, 50)
    st_store(row_idx1, "_y_bc", a2_bc_delta)
    rc = _stata("run_stata_truncreg _y_bc 1.000000000001", 1)

    s2_idx = selectindex(a2_bc_delta :> (1.0 + 1e-12))
    a2_s2mle = build_trunc_mle_from_stata(a2_bc_delta[s2_idx], Z[s2_idx, .], 1.0)
    a2 = run_parametric_trunc_boot(Z[s2_idx, .], a2_s2mle.beta, a2_s2mle.sigma, 200, 0.05, cov_names)
    timer_off(18)
    sw07_ms = timer_value(18)[1] * 1000.0

    _G_p_det_ms = ccr_in_ms + bcc_in_ms + banker_ms + 0.5 * malm_ms
    total_ms = ccr_in_ms + ccr_out_ms + bcc_in_ms + bcc_out_ms + banker_ms + malm_ms + sw98_ms + sw07_ms

    jbuf_init()
    k = rows(a1.coefs)
    jadd("  {")
    jadd("    " + jquote("n_dmus") + ": " + jint(ccr_in.n_dmus) + ",")
    jadd("    " + jquote("n_inputs") + ": 3,")
    jadd("    " + jquote("n_outputs") + ": 3,")
    jadd("    " + jquote("n_periods") + ": 2,")
    jadd("    " + jquote("seed") + ": 42,")
    jadd("    " + jquote("deterministic_rng") + ": false,")
    jadd("    " + jquote("elapsed_ms") + ": " + jnum(total_ms) + ",")
    jadd("    " + jquote("stage_ms") + ": {")
    jadd("      " + jquote("ccr_input_ms") + ": " + jnum(ccr_in_ms) + ",")
    jadd("      " + jquote("ccr_output_ms") + ": " + jnum(ccr_out_ms) + ",")
    jadd("      " + jquote("bcc_input_ms") + ": " + jnum(bcc_in_ms) + ",")
    jadd("      " + jquote("bcc_output_ms") + ": " + jnum(bcc_out_ms) + ",")
    jadd("      " + jquote("banker_rts_ms") + ": " + jnum(banker_ms) + ",")
    jadd("      " + jquote("malmquist_both_ms") + ": " + jnum(malm_ms) + ",")
    jadd("      " + jquote("bootstrap_sw98_ms") + ": " + jnum(sw98_ms) + ",")
    jadd("      " + jquote("truncreg_sw07_ms") + ": " + jnum(sw07_ms))
    jadd("    },")

    jadd("    " + jquote("ccr_input") + ":")
    emit_dea_json("    ", ccr_in)
    jpatch_last_comma()

    jadd("    " + jquote("ccr_output") + ":")
    emit_dea_json("    ", ccr_out)
    jpatch_last_comma()

    jadd("    " + jquote("bcc_input") + ":")
    emit_dea_json("    ", bcc_in)
    jpatch_last_comma()

    jadd("    " + jquote("bcc_output") + ":")
    emit_dea_json("    ", bcc_out)
    jpatch_last_comma()

    jadd("    " + jquote("banker_rts_test") + ": {")
    jadd("      " + jquote("n_dmus") + ": " + jint(bank_rts.n_dmus) + ",")
    jadd("      " + jquote("f_stat_exponential") + ": " + jnum(bank_rts.f_exp) + ",")
    jadd("      " + jquote("p_value_exponential") + ": " + jnum(bank_rts.p_exp) + ",")
    jadd("      " + jquote("f_stat_half_normal") + ": " + jnum(bank_rts.f_hn) + ",")
    jadd("      " + jquote("p_value_half_normal") + ": " + jnum(bank_rts.p_hn))
    jadd("    },")

    jadd("    " + jquote("malmquist_output") + ":")
    emit_malmquist_json("    ", malm_out)
    jpatch_last_comma()

    jadd("    " + jquote("malmquist_input") + ":")
    emit_malmquist_json("    ", malm_in)
    jpatch_last_comma()

    jadd("    " + jquote("bootstrap_sw98_vrs_input") + ":")
    emit_sw98_json("    ", sw98)
    jpatch_last_comma()

    jadd("    " + jquote("trunc_reg_mle") + ":")
    emit_trunc_mle_json("    ", tr_mle)
    jpatch_last_comma()

    jadd("    " + jquote("sw07_algorithm1") + ": {")
    jadd("      " + jquote("n_total") + ": " + jint(ccr_in.n_dmus) + ",")
    jadd("      " + jquote("n_interior") + ": " + jint(tr_mle.n_obs) + ",")
    jadd("      " + jquote("valid_replications") + ": " + jint(a1.valid_reps) + ",")
    jadd("      " + jquote("log_likelihood") + ": " + jnum(tr_mle.log_likelihood) + ",")
    jadd("      " + jquote("coefficients") + ": [")
    for (j = 1; j <= k; j++) {
        emit_param_boot_coef("        ", a1.coefs[j])
        if (j < k) jpatch_last_comma()
    }
    jadd("      ],")
    jadd("      " + jquote("sigma") + ":")
    emit_param_boot_coef("      ", a1.sig)
    jadd("    },")

    jadd("    " + jquote("sw07_algorithm2") + ": {")
    jadd("      " + jquote("n_total") + ": " + jint(ccr_in.n_dmus) + ",")
    jadd("      " + jquote("n_stage1_interior") + ": " + jint(tr_mle.n_obs) + ",")
    jadd("      " + jquote("n_stage2_used") + ": " + jint(rows(s2_idx)) + ",")
    jadd("      " + jquote("l1_replications") + ": 50,")
    jadd("      " + jquote("l2_valid_replications") + ": " + jint(a2.valid_reps) + ",")
    jadd("      " + jquote("stage1_log_likelihood") + ": " + jnum(tr_mle.log_likelihood) + ",")
    jadd("      " + jquote("stage2_log_likelihood") + ": " + jnum(a2_s2mle.log_likelihood) + ",")
    jadd("      " + jquote("stage2_mle") + ":")
    emit_trunc_mle_json("      ", a2_s2mle)
    jpatch_last_comma()
    emit_num_array("      ", "bias_corrected_delta", a2_bc_delta, 1)
    jadd("      " + jquote("coefficients") + ": [")
    for (j = 1; j <= k; j++) {
        emit_param_boot_coef("        ", a2.coefs[j])
        if (j < k) jpatch_last_comma()
    }
    jadd("      ],")
    jadd("      " + jquote("sigma") + ":")
    emit_param_boot_coef("      ", a2.sig)
    jadd("    }")
    jadd("  }")

    _G_JPARITY = _JBUF[1.._JPOS]
}

void run_scale_suite()
{
    external string colvector _G_JSCALE
    external string colvector _JBUF
    external real scalar _JPOS
    external real scalar _G_p_det_ms
    external real scalar _G_scale_ms_med
    external real scalar _G_scale_n
    external string scalar _G_scale_note

    real scalar n_full, scale_n, t_used, t_rem, det_100_s, max_runs, r, runs_done
    real scalar r1_s, sw98_reps, sw07_l1, sw07_l2, sw98_ran, sw07_ran, rc
    real scalar sw98_ms, sw07_ms, det_med, ccr_med, bcc_med, bnk_med, mal_med
    real scalar ms_per_rep, proj_b1000, est_rep_s, j
    string colvector s_per, s_ids_all, s_ids, cov_names
    real colvector s_m1, s_m2, row_idx1, int_idx, s2_idx, bc_delta
    real colvector det_runs, ccr_runs, bcc_runs, bnk_runs, mal_runs
    real matrix X1, Y1, X2, Y2, Z
    struct DeaFullRes scalar s_ccr, s_bcc
    struct BankerRtsRes scalar s_bnk
    struct MalmquistRes scalar s_malm
    struct Sw98Res scalar s_sw98
    struct TruncMleRes scalar s_s1mle, s_s2mle
    struct ParamBootRes scalar s_a2

    cov_names = ("intercept" \ "log_total_assets" \ "tier1_leverage_ratio_pct" \ "loans_to_assets")
    s_per = st_sdata(., "period")
    s_ids_all = st_sdata(., "dmu_id")
    s_m1 = (s_per :== "2024-12-31")
    s_m2 = (s_per :== "2025-12-31")
    s_ids = select(s_ids_all, s_m1)
    X1 = select(st_data(., ("total_deposits", "total_equity", "interest_expense")), s_m1)
    Y1 = select(st_data(., ("total_loans_net", "other_earning_assets", "interest_income")), s_m1)
    X2 = select(st_data(., ("total_deposits", "total_equity", "interest_expense")), s_m2)
    Y2 = select(st_data(., ("total_loans_net", "other_earning_assets", "interest_income")), s_m2)
    Z  = J(rows(X1), 1, 1.0), select(st_data(., ("log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets")), s_m1)
    row_idx1 = selectindex(s_m1)

    n_full = rows(X1)
    t_used = timer_value(99)[1]
    t_rem = 53.0 - t_used
    det_100_s = (_G_p_det_ms > 0.0 ? _G_p_det_ms / 1000.0 : 0.5)

    /* Cap scale rows cleanly only if 60s total budget would otherwise be exceeded */
    if (t_rem >= 12.0 && det_100_s * 50.0 <= t_rem * 0.75) {
        scale_n = n_full
    }
    else if (t_rem >= 6.0 && det_100_s * 15.0 <= t_rem * 0.75) {
        scale_n = (n_full < 500 ? n_full : 500)
    }
    else if (t_rem >= 2.5) {
        scale_n = (n_full < 250 ? n_full : 250)
    }
    else {
        scale_n = (n_full < 100 ? n_full : 100)
    }

    if (scale_n < n_full) {
        s_ids    = s_ids[1..scale_n]
        X1       = X1[1..scale_n, .]
        Y1       = Y1[1..scale_n, .]
        X2       = X2[1..scale_n, .]
        Y2       = Y2[1..scale_n, .]
        Z        = Z[1..scale_n, .]
        row_idx1 = row_idx1[1..scale_n]
    }
    _G_scale_n = scale_n

    max_runs = 3
    det_runs = J(max_runs, 1, .)
    ccr_runs = J(max_runs, 1, .)
    bcc_runs = J(max_runs, 1, .)
    bnk_runs = J(max_runs, 1, .)
    mal_runs = J(max_runs, 1, .)
    runs_done = 0
    r1_s = 0.0

    for (r = 1; r <= max_runs; r++) {
        if (r > 1) {
            if (timer_value(99)[1] + r1_s > 46.0) break
        }
        timer_clear(20)
        timer_on(20)

        timer_clear(21)
        timer_on(21)
        s_ccr = solve_dea_full(X1, Y1, s_ids, "input", "crs", 1, 0)
        timer_off(21)

        timer_clear(22)
        timer_on(22)
        s_bcc = solve_dea_full(X1, Y1, s_ids, "input", "vrs", 1, 1)
        timer_off(22)

        timer_clear(23)
        timer_on(23)
        s_bnk = banker_rts_test(X1, Y1)
        timer_off(23)

        timer_clear(24)
        timer_on(24)
        s_malm = solve_malmquist(X1, Y1, X2, Y2, s_ids, "2024-12-31", "2025-12-31", "output")
        timer_off(24)

        timer_off(20)
        runs_done = r
        det_runs[r] = timer_value(20)[1] * 1000.0
        ccr_runs[r] = timer_value(21)[1] * 1000.0
        bcc_runs[r] = timer_value(22)[1] * 1000.0
        bnk_runs[r] = timer_value(23)[1] * 1000.0
        mal_runs[r] = timer_value(24)[1] * 1000.0
        if (r == 1) r1_s = timer_value(20)[1]
    }

    det_runs = det_runs[1..runs_done]
    ccr_runs = ccr_runs[1..runs_done]
    bcc_runs = bcc_runs[1..runs_done]
    bnk_runs = bnk_runs[1..runs_done]
    mal_runs = mal_runs[1..runs_done]

    det_med = median_colvec(det_runs)
    ccr_med = median_colvec(ccr_runs)
    bcc_med = median_colvec(bcc_runs)
    bnk_med = median_colvec(bnk_runs)
    mal_med = median_colvec(mal_runs)
    _G_scale_ms_med = det_med

    est_rep_s = (bcc_med / 4.0) / 1000.0
    if (est_rep_s < 0.05) est_rep_s = 0.05

    sw98_reps = 0
    sw98_ran = 0
    sw98_ms = .
    ms_per_rep = .
    proj_b1000 = .
    if (timer_value(99)[1] + est_rep_s * 5.0 < 48.5) {
        sw98_reps = 5
    }
    else if (timer_value(99)[1] + est_rep_s * 2.0 < 48.5) {
        sw98_reps = 2
    }
    if (sw98_reps > 0) {
        timer_clear(25)
        timer_on(25)
        s_sw98 = simar_wilson_1998_bootstrap(X1, Y1, s_ids, sw98_reps, 0.05, 42)
        timer_off(25)
        sw98_ms = timer_value(25)[1] * 1000.0
        ms_per_rep = sw98_ms / sw98_reps
        proj_b1000 = ms_per_rep * 1000.0
        sw98_ran = 1
    }

    sw07_l1 = 0
    sw07_l2 = 0
    sw07_ran = 0
    sw07_ms = .
    if (timer_value(99)[1] + est_rep_s * 6.0 < 51.0) {
        sw07_l1 = 5
        sw07_l2 = 100
    }
    else if (timer_value(99)[1] + est_rep_s * 3.0 < 51.0) {
        sw07_l1 = 2
        sw07_l2 = 50
    }
    if (sw07_l1 > 0) {
        timer_clear(26)
        timer_on(26)
        st_store(row_idx1, "_y_s1", s_bcc.delta)
        rc = _stata("run_stata_truncreg _y_s1 1.000000001", 1)
        int_idx = selectindex(s_bcc.delta :> (1.0 + 1e-9))
        s_s1mle = build_trunc_mle_from_stata(s_bcc.delta[int_idx], Z[int_idx, .], 1.0)

        bc_delta = sw07_alg2_l1_stage(X1, Y1, Z, s_bcc.delta, s_s1mle.beta, s_s1mle.sigma, sw07_l1)
        st_store(row_idx1, "_y_bc", bc_delta)
        rc = _stata("run_stata_truncreg _y_bc 1.000000000001", 1)
        s2_idx = selectindex(bc_delta :> (1.0 + 1e-12))
        s_s2mle = build_trunc_mle_from_stata(bc_delta[s2_idx], Z[s2_idx, .], 1.0)
        s_a2 = run_parametric_trunc_boot(Z[s2_idx, .], s_s2mle.beta, s_s2mle.sigma, sw07_l2, 0.05, cov_names)
        timer_off(26)
        sw07_ms = timer_value(26)[1] * 1000.0
        sw07_ran = 1
    }

    if (scale_n == n_full && runs_done == 3 && sw98_reps == 5 && sw07_l1 == 5 && sw07_l2 == 100) {
        _G_scale_note = "Uncapped: full 1,000 banks x 2 periods (2,000 rows) in scale.csv (3 det+Malmquist runs, 5 SW98 reps, SW07 L1=5 / L2=100 matching bench_python.py)"
    }
    else {
        _G_scale_note = "Capped to satisfy <60s Stata SE timeout budget: scale_n=" +
            jint(scale_n) + "/" + jint(n_full) +
            ", det_runs=" + jint(runs_done) + "/3" +
            ", sw98_reps=" + jint(sw98_reps) + "/5" +
            ", sw07_l1=" + jint(sw07_l1) + "/5" +
            ", sw07_l2=" + jint(sw07_l2) + "/100"
    }

    jbuf_init()
    jadd("  {")
    jadd("    " + jquote("n_dmus") + ": " + jint(scale_n) + ",")
    jadd("    " + jquote("n_inputs") + ": 3,")
    jadd("    " + jquote("n_outputs") + ": 3,")
    jadd("    " + jquote("n_periods") + ": 2,")
    jadd("    " + jquote("runs") + ": " + jint(runs_done) + ",")
    emit_num_array("    ", "deterministic_runs_ms", det_runs, 1)
    jadd("    " + jquote("deterministic_median_ms") + ": " + jnum(det_med) + ",")
    jadd("    " + jquote("stage_median_ms") + ": {")
    jadd("      " + jquote("ccr_ms") + ": " + jnum(ccr_med) + ",")
    jadd("      " + jquote("bcc_ms") + ": " + jnum(bcc_med) + ",")
    jadd("      " + jquote("banker_rts_ms") + ": " + jnum(bnk_med) + ",")
    jadd("      " + jquote("malmquist_ms") + ": " + jnum(mal_med) + ",")
    jadd("      " + jquote("bootstrap_sw98_ms") + ": " + jnum(sw98_ms) + ",")
    jadd("      " + jquote("truncreg_sw07_ms") + ": " + jnum(sw07_ms))
    jadd("    },")
    jadd("    " + jquote("bootstrap_reps_measured") + ": " + jint(sw98_reps) + ",")
    if (sw98_ran) {
        jadd("    " + jquote("bootstrap_runs_ms") + ": [" + jnum(sw98_ms) + "],")
    }
    else {
        jadd("    " + jquote("bootstrap_runs_ms") + ": [],")
    }
    jadd("    " + jquote("bootstrap_ms_per_rep") + ": " + jnum(ms_per_rep) + ",")
    jadd("    " + jquote("bootstrap_projected_b1000_ms") + ": " + jnum(proj_b1000) + ",")
    jadd("    " + jquote("sw07_l1_measured") + ": " + jint(sw07_l1) + ",")
    jadd("    " + jquote("sw07_l2_measured") + ": " + jint(sw07_l2) + ",")
    jadd("    " + jquote("estimates") + ": {")
    jadd("      " + jquote("ccr_mean_score") + ": " + jnum(s_ccr.mean_score) + ",")
    jadd("      " + jquote("ccr_n_strongly_efficient") + ": " + jint(s_ccr.n_strongly_efficient) + ",")
    jadd("      " + jquote("bcc_mean_score") + ": " + jnum(s_bcc.mean_score) + ",")
    jadd("      " + jquote("bcc_n_strongly_efficient") + ": " + jint(s_bcc.n_strongly_efficient) + ",")
    jadd("      " + jquote("malmquist_geom_mean_tfp") + ": " + jnum(s_malm.geom_mean_tfp) + ",")
    jadd("      " + jquote("malmquist_geom_mean_ec") + ": " + jnum(s_malm.geom_mean_ec) + ",")
    jadd("      " + jquote("malmquist_geom_mean_tc") + ": " + jnum(s_malm.geom_mean_tc) + ",")
    if (sw98_ran) {
        jadd("      " + jquote("sw98_bandwidth") + ": " + jnum(s_sw98.bandwidth_used) + ",")
        jadd("      " + jquote("sw98_mean_bias_corrected_score") + ": " + jnum(s_sw98.mean_bias_corrected_score) + ",")
        jadd("      " + jquote("sw98_mean_bias") + ": " + jnum(s_sw98.mean_bias) + ",")
    }
    else {
        jadd("      " + jquote("sw98_bandwidth") + ": null,")
        jadd("      " + jquote("sw98_mean_bias_corrected_score") + ": null,")
        jadd("      " + jquote("sw98_mean_bias") + ": null,")
    }
    if (sw07_ran) {
        jadd("      " + jquote("sw07_stage2_log_likelihood") + ": " + jnum(s_s2mle.log_likelihood) + ",")
        jadd("      " + jquote("sw07_coefficients") + ": [")
        for (j = 1; j <= 4; j++) {
            emit_param_boot_coef("        ", s_a2.coefs[j])
            if (j < 4) jpatch_last_comma()
        }
        jadd("      ]")
    }
    else {
        jadd("      " + jquote("sw07_stage2_log_likelihood") + ": null,")
        jadd("      " + jquote("sw07_coefficients") + ": null")
    }
    jadd("    }")
    jadd("  }")

    _G_JSCALE = _JBUF[1.._JPOS]
    st_numscalar("_G_scale_ms_med_sc", _G_scale_ms_med)
    st_numscalar("_G_scale_n_sc", _G_scale_n)
}

void flush_json_to_locals()
{
    external string colvector _G_JPARITY
    external string colvector _G_JSCALE
    external string colvector _JBUF
    external real scalar _JPOS
    external real scalar _G_scale_ms_med
    external real scalar _G_scale_n
    external string scalar _G_scale_note

    real scalar parity_ms, scale_elapsed_ms, i, n_p, n_s
    parity_ms = st_numscalar("_G_parity_ms_sc")
    scale_elapsed_ms = st_numscalar("_G_scale_elapsed_ms_sc")

    jbuf_init()
    jadd("{")
    jadd("  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
    jadd("  " + jquote("stata_version") + ": " + jquote(strtrim(strofreal(c("stata_version"), "%10.2f")) + " SE") + ",")
    jadd("  " + jquote("solver") + ": " + jquote("StataNow 19.5 SE (Mata Two-Phase Revised Simplex + built-in truncreg / Mata QR Newton-Raphson)") + ",")
    jadd("  " + jquote("parity_ms") + ": " + jnum(parity_ms) + ",")
    jadd("  " + jquote("scale_ms_median") + ": " + jnum(_G_scale_ms_med) + ",")
    jadd("  " + jquote("scale_elapsed_ms") + ": " + jnum(scale_elapsed_ms) + ",")
    jadd("  " + jquote("scale_n") + ": " + jint(_G_scale_n) + ",")
    jadd("  " + jquote("scale_note") + ": " + jquote(_G_scale_note) + ",")

    jadd("  " + jquote("parity_metrics") + ":")
    n_p = rows(_G_JPARITY)
    for (i = 1; i <= n_p; i++) {
        jadd(_G_JPARITY[i])
    }
    jpatch_last_comma()

    jadd("  " + jquote("scale") + ":")
    n_s = rows(_G_JSCALE)
    for (i = 1; i <= n_s; i++) {
        jadd(_G_JSCALE[i])
    }
    jadd("}")

    for (i = 1; i <= _JPOS; i++) {
        st_local("jl_" + strofreal(i), _JBUF[i])
    }
    st_numscalar("json_n_lines", _JPOS)
}
end

* ---------------------------------------------------------------------------
* Execution: Start Global Budget Timer, Run Parity & Scale, Write JSON
* ---------------------------------------------------------------------------
mata: timer_clear(99); timer_on(99)

import delimited using "benchmarks/data/parity.csv", clear
capture confirm string variable dmu_id
if _rc {
    tostring dmu_id, replace format(%20.0f)
    replace dmu_id = strtrim(dmu_id)
}
gen double _y_s1 = .
gen double _y_bc = .

timer on 1
mata: run_parity_suite()
timer off 1
quietly timer list 1
scalar _G_parity_ms_sc = r(t1) * 1000.0

import delimited using "benchmarks/data/scale.csv", clear
capture confirm string variable dmu_id
if _rc {
    tostring dmu_id, replace format(%20.0f)
    replace dmu_id = strtrim(dmu_id)
}
gen double _y_s1 = .
gen double _y_bc = .

timer on 2
mata: run_scale_suite()
timer off 2
quietly timer list 2
scalar _G_scale_elapsed_ms_sc = r(t2) * 1000.0

mata: flush_json_to_locals()

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
local n_lines = scalar(json_n_lines)
quietly forvalues i = 1/`n_lines' {
    file write fh `"`macval(jl_`i')'"' _n
}
file close fh

display as text "StataNow 19.5 SE benchmark complete:"
display as text "  parity_ms        = " %12.3f scalar(_G_parity_ms_sc)
display as text "  scale_ms_median  = " %12.3f scalar(_G_scale_ms_med_sc)
display as text "  scale_elapsed_ms = " %12.3f scalar(_G_scale_elapsed_ms_sc)
display as text "  scale_n          = " %12.0f scalar(_G_scale_n_sc)
display as text "  json_lines       = " %12.0f `n_lines'

exit, clear
