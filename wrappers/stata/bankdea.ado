*! version 0.1.0  29dec2026  bankdea -- Zero-dependency Stata wrapper for bankdea-rs
*!
*! Wraps the compiled pure-Rust `bankdea` CLI binary via temporary CSV + `shell`,
*! parses JSON output in built-in Mata (zero external SSC packages), and stores
*! estimation results in both `e()` and `r()` scalars (plus `e(b)`, `e(V)`,
*! `e(table)` / `e(transitions)` matrices and optional `generate()` variables).
*!
*! Syntax:
*!   bankdea [if] [in], inputs(varlist) outputs(varlist) ///
*!       [ covariates(varlist) id(varname) period(varname) ///
*!         model(dea|malmquist|bootstrap|truncreg|estimate) ///
*!         orientation(input|output) rts(crs|vrs|nirs|ndrs) ///
*!         algorithm(1|2) reps(#) l1(#) l2(#) bandwidth(str) ///
*!         alpha(#) seed(#) threads(#) ///
*!         noslacks scalerts novrsdecomp nointercept ///
*!         generate(name) replace binary(str) ]

program define bankdea, eclass
    version 14.0

    syntax [if] [in],                           ///
        INPuts(varlist numeric)                 ///
        OUTputs(varlist numeric)                ///
        [ COVariates(varlist numeric)           ///
          ID(varname)                           ///
          PERiod(varname)                       ///
          MODel(string)                         ///
          ORIentation(string)                   ///
          RTS(string)                           ///
          ALGorithm(integer 2)                  ///
          REPs(integer 1000)                    ///
          L1(integer 100)                       ///
          L2(integer 1000)                      ///
          BANDwidth(string)                     ///
          ALPHa(real 0.05)                      ///
          SEED(integer 20260101)                ///
          THReads(integer 0)                    ///
          NOSLacks                              ///
          SCALerts                              ///
          NOVrsdecomp                           ///
          NOIntercept                           ///
          GENerate(name)                        ///
          REPlace                               ///
          BINary(string) ]

    * ---- Normalize and validate options ----
    if "`model'" == "" {
        local model "dea"
    }
    local model = lower(trim("`model'"))
    if !inlist("`model'", "dea", "malmquist", "bootstrap", "truncreg", "estimate") {
        di as error "bankdea: model() must be dea, malmquist, bootstrap, truncreg, or estimate"
        exit 198
    }

    if "`orientation'" == "" {
        if "`model'" == "malmquist" {
            local orientation "output"
        }
        else {
            local orientation "input"
        }
    }
    local orientation = lower(trim("`orientation'"))
    if !inlist("`orientation'", "input", "output") {
        di as error "bankdea: orientation() must be input or output"
        exit 198
    }

    if "`rts'" == "" {
        local rts "vrs"
    }
    local rts = lower(trim("`rts'"))
    if !inlist("`rts'", "crs", "vrs", "nirs", "ndrs") {
        di as error "bankdea: rts() must be crs, vrs, nirs, or ndrs"
        exit 198
    }

    if "`bandwidth'" == "" {
        local bandwidth "ref"
    }

    if "`model'" == "malmquist" & "`period'" == "" {
        di as error "bankdea: model(malmquist) requires period(varname)"
        exit 198
    }
    if "`model'" == "truncreg" & "`covariates'" == "" {
        di as error "bankdea: model(truncreg) requires covariates(varlist)"
        exit 198
    }
    if !inlist(`algorithm', 1, 2) {
        di as error "bankdea: algorithm() must be 1 or 2"
        exit 198
    }

    * ---- Validate generate() target names before executing ----
    if "`generate'" != "" {
        if "`model'" == "dea" {
            local gen_vars "`generate' `generate'_slack"
            if "`scalerts'" != "" {
                local gen_vars "`gen_vars' `generate'_se `generate'_rts"
            }
        }
        else if "`model'" == "bootstrap" {
            local gen_vars "`generate'"
        }
        else if "`model'" == "estimate" {
            local gen_vars "`generate'_ccr `generate'_bcc"
        }
        else {
            local gen_vars ""
        }
        foreach gv of local gen_vars {
            if "`replace'" == "" {
                confirm new variable `gv'
            }
        }
    }

    * ---- Resolve compiled `bankdea` binary ----
    _bankdea_find_bin, binary(`"`binary'"')
    local bin_path `"`r(bin_path)'"'

    * ---- Mark estimation sample ----
    marksample touse
    markout `touse' `inputs' `outputs' `covariates'
    if "`id'" != "" {
        markout `touse' `id', strok
    }
    if "`period'" != "" {
        markout `touse' `period', strok
    }

    quietly count if `touse'
    local N_sample = r(N)
    if `N_sample' == 0 {
        error 2000
    }

    local n_in  : word count `inputs'
    local n_out : word count `outputs'
    local n_cov : word count `covariates'

    * ---- Export temporary CSV with full double precision ----
    tempfile incsv outjson errlog
    local x_cols ""
    local y_cols ""
    local z_cols ""

    preserve
        quietly keep if `touse'

        if "`id'" == "" {
            quietly gen str24 __dmu_id = "DMU_" + string(_n)
        }
        else {
            capture confirm string variable `id'
            if _rc == 0 {
                quietly gen strL __dmu_id = strtrim(`id')
            }
            else {
                quietly gen str48 __dmu_id = strtrim(string(`id', "%20.0g"))
            }
        }

        local export_vars "__dmu_id"
        if "`period'" != "" {
            capture confirm string variable `period'
            if _rc == 0 {
                quietly gen strL __period = strtrim(`period')
            }
            else {
                quietly gen str48 __period = strtrim(string(`period', "%20.0g"))
            }
            local export_vars "`export_vars' __period"
        }

        local j = 0
        foreach v of varlist `inputs' {
            local ++j
            quietly gen double __x_`j' = `v'
            quietly format %23.16e __x_`j'
            local export_vars "`export_vars' __x_`j'"
            if `j' == 1 local x_cols "__x_1"
            else        local x_cols "`x_cols',__x_`j'"
        }

        local j = 0
        foreach v of varlist `outputs' {
            local ++j
            quietly gen double __y_`j' = `v'
            quietly format %23.16e __y_`j'
            local export_vars "`export_vars' __y_`j'"
            if `j' == 1 local y_cols "__y_1"
            else        local y_cols "`y_cols',__y_`j'"
        }

        local j = 0
        if "`covariates'" != "" {
            foreach v of varlist `covariates' {
                local ++j
                quietly gen double __z_`j' = `v'
                quietly format %23.16e __z_`j'
                local export_vars "`export_vars' __z_`j'"
                if `j' == 1 local z_cols "__z_1"
                else        local z_cols "`z_cols',__z_`j'"
            }
        }

        quietly keep `export_vars'
        quietly order `export_vars'
        quietly export delimited using `"`incsv'"', replace
    restore

    * ---- Construct CLI invocation ----
    local cli_args `"`model' --input "`incsv'" --id-col __dmu_id --inputs "`x_cols'" --outputs "`y_cols'" --orientation `orientation' --threads `threads'"'
    if "`period'" != "" & inlist("`model'", "malmquist", "estimate") {
        local cli_args `"`cli_args' --period-col __period"'
    }
    if "`z_cols'" != "" & inlist("`model'", "truncreg", "estimate") {
        local cli_args `"`cli_args' --covariates "`z_cols'""'
    }
    if inlist("`model'", "dea", "bootstrap", "truncreg") {
        local cli_args `"`cli_args' --rts `rts'"'
    }
    if "`noslacks'" != "" & inlist("`model'", "dea", "estimate") {
        local cli_args `"`cli_args' --no-slacks"'
    }
    if "`scalerts'" != "" & "`model'" == "dea" {
        local cli_args `"`cli_args' --scale-rts"'
    }
    if "`novrsdecomp'" != "" & inlist("`model'", "malmquist", "estimate") {
        local cli_args `"`cli_args' --no-vrs-decomp"'
    }
    if "`nointercept'" != "" & inlist("`model'", "truncreg", "estimate") {
        local cli_args `"`cli_args' --no-intercept"'
    }
    if inlist("`model'", "bootstrap", "estimate") {
        local cli_args `"`cli_args' --reps `reps' --bandwidth `bandwidth' --alpha `alpha' --seed `seed'"'
    }
    if "`model'" == "truncreg" {
        local cli_args `"`cli_args' --algorithm `algorithm' --alpha `alpha' --seed `seed'"'
        if `algorithm' == 1 {
            local cli_args `"`cli_args' --reps `reps'"'
        }
        else {
            local cli_args `"`cli_args' --l1 `l1' --l2 `l2'"'
        }
    }
    if "`model'" == "estimate" {
        local cli_args `"`cli_args' --l1 `l1' --l2 `l2'"'
    }

    * ---- Run Rust binary via `shell` ----
    if "`c(os)'" == "Windows" {
        quietly shell ""`bin_path'" `cli_args' --output "`outjson'" > nul 2> "`errlog'""
    }
    else {
        quietly shell "`bin_path'" `cli_args' --output "`outjson'" > /dev/null 2> "`errlog'"
    }

    capture confirm file `"`outjson'"'
    if _rc != 0 {
        di as error `"bankdea: failed to execute `bin_path' (no JSON output produced)"'
        capture confirm file `"`errlog'"'
        if _rc == 0 {
            type `"`errlog'"'
        }
        exit 601
    }

    * ---- Parse JSON in Mata and populate Stata scalars / matrices / vars ----
    tempname __b __V __tbl __trans
    local has_scalerts = ("`scalerts'" != "")
    local has_gen      = ("`generate'" != "")

    if `has_gen' {
        foreach gv of local gen_vars {
            if "`replace'" != "" {
                capture drop `gv'
            }
        }
        if "`model'" == "dea" {
            quietly gen double `generate' = .
            quietly gen double `generate'_slack = .
            if `has_scalerts' {
                quietly gen double `generate'_se = .
                quietly gen str16 `generate'_rts = ""
            }
        }
        else if "`model'" == "bootstrap" {
            quietly gen double `generate' = .
        }
        else if "`model'" == "estimate" {
            quietly gen double `generate'_ccr = .
            quietly gen double `generate'_bcc = .
        }
    }

    mata: _bankdea_parse_and_load( ///
        `"`outjson'"',             ///
        "`model'",                 ///
        "`touse'",                 ///
        "`covariates'",            ///
        "`generate'",              ///
        `has_scalerts',            ///
        "`__b'",                   ///
        "`__V'",                   ///
        "`__tbl'",                 ///
        "`__trans'"                ///
    )

    * ---- Post estimation results into `e()` ----
    if "`model'" == "truncreg" {
        local n_tot = scalar(_bdea_n_total)
        ereturn post `__b' `__V', obs(`n_tot') esample(`touse')
        ereturn matrix table = `__tbl'
        ereturn scalar algorithm   = scalar(_bdea_algorithm)
        ereturn scalar n_interior  = scalar(_bdea_n_interior)
        ereturn scalar valid_reps  = scalar(_bdea_valid_reps)
        ereturn scalar ll          = scalar(_bdea_ll)
        ereturn scalar sigma       = scalar(_bdea_sigma)
        ereturn scalar sigma_se    = scalar(_bdea_sigma_se)
        ereturn scalar sigma_ci_lo = scalar(_bdea_sigma_ci_lo)
        ereturn scalar sigma_ci_hi = scalar(_bdea_sigma_ci_hi)
        ereturn scalar sigma_p     = scalar(_bdea_sigma_p)
        ereturn scalar alpha       = `alpha'
        ereturn scalar seed        = `seed'
        if scalar(_bdea_algorithm) == 2 {
            ereturn scalar n_stage2_used = scalar(_bdea_n_stage2_used)
            ereturn scalar l1_reps       = scalar(_bdea_l1_reps)
        }
    }
    else {
        ereturn clear
        ereturn post, esample(`touse')
        if "`model'" == "dea" {
            ereturn scalar N               = `N_sample'
            ereturn scalar n_inputs        = `n_in'
            ereturn scalar n_outputs       = `n_out'
            ereturn scalar mean_score      = scalar(_bdea_mean_score)
            ereturn scalar geom_mean_score = scalar(_bdea_geom_mean_score)
            ereturn scalar n_weakly_eff    = scalar(_bdea_n_weakly_eff)
            ereturn scalar n_strongly_eff  = scalar(_bdea_n_strongly_eff)
            if !missing(scalar(_bdea_mean_scale_eff)) {
                ereturn scalar mean_scale_eff = scalar(_bdea_mean_scale_eff)
            }
        }
        else if "`model'" == "malmquist" {
            ereturn scalar N             = `N_sample'
            ereturn scalar n_transitions = scalar(_bdea_n_transitions)
            ereturn scalar ec            = scalar(_bdea_ec)
            ereturn scalar tc            = scalar(_bdea_tc)
            ereturn scalar tfp           = scalar(_bdea_tfp)
            if !missing(scalar(_bdea_pec)) {
                ereturn scalar pec = scalar(_bdea_pec)
                ereturn scalar sec = scalar(_bdea_sec)
            }
            ereturn matrix transitions = `__trans'
        }
        else if "`model'" == "bootstrap" {
            ereturn scalar N               = `N_sample'
            ereturn scalar reps            = scalar(_bdea_reps)
            ereturn scalar alpha           = scalar(_bdea_alpha)
            ereturn scalar seed            = scalar(_bdea_seed)
            ereturn scalar bandwidth       = scalar(_bdea_bandwidth)
            ereturn scalar mean_orig_score = scalar(_bdea_mean_orig_score)
            ereturn scalar mean_bc_score   = scalar(_bdea_mean_bc_score)
            ereturn scalar mean_bias       = scalar(_bdea_mean_bias)
        }
        else if "`model'" == "estimate" {
            ereturn scalar N               = scalar(_bdea_n_dmus)
            ereturn scalar n_inputs        = scalar(_bdea_n_inputs)
            ereturn scalar n_outputs       = scalar(_bdea_n_outputs)
            ereturn scalar n_periods       = scalar(_bdea_n_periods)
            ereturn scalar n_covariates    = scalar(_bdea_n_covariates)
            ereturn scalar threads_used    = scalar(_bdea_threads_used)
            ereturn scalar elapsed_ms      = scalar(_bdea_elapsed_ms)
            ereturn scalar ccr_mean_score  = scalar(_bdea_ccr_mean)
            ereturn scalar ccr_geom_mean   = scalar(_bdea_ccr_geom)
            ereturn scalar ccr_n_strong    = scalar(_bdea_ccr_strong)
            ereturn scalar bcc_mean_score  = scalar(_bdea_bcc_mean)
            ereturn scalar bcc_geom_mean   = scalar(_bdea_bcc_geom)
            ereturn scalar bcc_n_strong    = scalar(_bdea_bcc_strong)
            ereturn scalar banker_f_exp    = scalar(_bdea_banker_f_exp)
            ereturn scalar banker_p_exp    = scalar(_bdea_banker_p_exp)
            ereturn scalar banker_f_hn     = scalar(_bdea_banker_f_hn)
            ereturn scalar banker_p_hn     = scalar(_bdea_banker_p_hn)
            if !missing(scalar(_bdea_mean_scale_eff)) {
                ereturn scalar mean_scale_eff = scalar(_bdea_mean_scale_eff)
            }
            if !missing(scalar(_bdea_tfp)) {
                ereturn scalar ec  = scalar(_bdea_ec)
                ereturn scalar tc  = scalar(_bdea_tc)
                ereturn scalar tfp = scalar(_bdea_tfp)
                if !missing(scalar(_bdea_pec)) {
                    ereturn scalar pec = scalar(_bdea_pec)
                    ereturn scalar sec = scalar(_bdea_sec)
                }
            }
            if !missing(scalar(_bdea_mean_bc_score)) {
                ereturn scalar bandwidth     = scalar(_bdea_bandwidth)
                ereturn scalar mean_bc_score = scalar(_bdea_mean_bc_score)
                ereturn scalar mean_bias     = scalar(_bdea_mean_bias)
            }
            if !missing(scalar(_bdea_ll)) {
                ereturn scalar ll       = scalar(_bdea_ll)
                ereturn scalar sigma    = scalar(_bdea_sigma)
                ereturn scalar sigma_se = scalar(_bdea_sigma_se)
                ereturn matrix sw07_table = `__tbl'
            }
        }
    }

    ereturn local cmd         "bankdea"
    ereturn local model       "`model'"
    ereturn local orientation "`orientation'"
    ereturn local rts         "`rts'"
    ereturn local inputs      "`inputs'"
    ereturn local outputs     "`outputs'"
    if "`covariates'" != "" {
        ereturn local covariates "`covariates'"
    }
    ereturn local binary      `"`bin_path'"'

    * ---- Display concise formatted output ----
    di as text _newline "{hline 72}"
    di as text " bankdea-rs (`model')" _col(48) as text "Orientation: " as result "`orientation'"
    di as text "{hline 72}"
    if "`model'" == "dea" {
        di as text " Technology (RTS)    : " as result upper("`rts'") ///
            _col(44) as text "DMUs (N)          : " as result %9.0fc e(N)
        di as text " Mean score          : " as result %10.6f e(mean_score) ///
            _col(44) as text "Geom mean score   : " as result %10.6f e(geom_mean_score)
        di as text " Weakly efficient    : " as result %10.0fc e(n_weakly_eff) ///
            _col(44) as text "Strongly efficient: " as result %10.0fc e(n_strongly_eff)
        if !missing(e(mean_scale_eff)) {
            di as text " Mean scale eff (SE) : " as result %10.6f e(mean_scale_eff)
        }
    }
    else if "`model'" == "malmquist" {
        di as text " Overall Malmquist TFP : " as result %10.6f e(tfp) ///
            _col(44) as text "Transitions       : " as result %6.0fc e(n_transitions)
        di as text " Efficiency Change (EC): " as result %10.6f e(ec) ///
            _col(44) as text "Tech Change (TC)  : " as result %10.6f e(tc)
        if !missing(e(pec)) {
            di as text " Pure Eff Change (PEC) : " as result %10.6f e(pec) ///
                _col(44) as text "Scale Eff (SEC)   : " as result %10.6f e(sec)
        }
    }
    else if "`model'" == "bootstrap" {
        di as text " SW98 Replications (B) : " as result %10.0fc e(reps) ///
            _col(44) as text "Bandwidth (h)     : " as result %10.6f e(bandwidth)
        di as text " Original mean score   : " as result %10.6f e(mean_orig_score) ///
            _col(44) as text "Bias-corr mean    : " as result %10.6f e(mean_bc_score)
        di as text " Mean bootstrap bias   : " as result %10.6f e(mean_bias)
    }
    else if "`model'" == "truncreg" {
        di as text " SW07 Algorithm        : " as result %10.0f e(algorithm) ///
            _col(44) as text "Log-likelihood    : " as result %10.4f e(ll)
        di as text " Total DMUs (N)        : " as result %10.0fc e(N) ///
            _col(44) as text "Interior obs      : " as result %10.0fc e(n_interior)
        di as text " Valid bootstrap reps  : " as result %10.0fc e(valid_reps) ///
            _col(44) as text "Sigma (boot SE)   : " as result %6.4f e(sigma) ///
            as text " (" as result %6.4f e(sigma_se) as text ")"
        di as text "{hline 72}"
        ereturn display
    }
    else if "`model'" == "estimate" {
        di as text " CCR mean / strong     : " as result %9.6f e(ccr_mean_score) ///
            as text " (" as result %4.0f e(ccr_n_strong) as text "/" as result %4.0f e(N) as text ")" ///
            _col(49) as text "Elapsed (ms): " as result %8.2f e(elapsed_ms)
        di as text " BCC mean / strong     : " as result %9.6f e(bcc_mean_score) ///
            as text " (" as result %4.0f e(bcc_n_strong) as text "/" as result %4.0f e(N) as text ")"
        di as text " Banker RTS F (exp/hn) : " as result %7.4f e(banker_f_exp) ///
            as text " (p=" as result %6.4f e(banker_p_exp) as text ") / " ///
            as result %7.4f e(banker_f_hn) as text " (p=" as result %6.4f e(banker_p_hn) as text ")"
        if !missing(e(tfp)) {
            di as text " Malmquist TFP (EC*TC) : " as result %9.6f e(tfp) ///
                as text " (" as result %8.6f e(ec) as text " * " as result %8.6f e(tc) as text ")"
        }
        if !missing(e(mean_bc_score)) {
            di as text " SW98 BC mean (h)      : " as result %9.6f e(mean_bc_score) ///
                as text " (h=" as result %8.6f e(bandwidth) as text ")"
        }
        if !missing(e(ll)) {
            di as text " SW07 Stage-2 LL       : " as result %9.4f e(ll) ///
                as text " (sigma=" as result %7.5f e(sigma) as text ")"
        }
    }
    di as text "{hline 72}"

    * ---- Mirror key numeric scalars into r() while preserving e() ----
    _bankdea_set_r, model("`model'")

    * ---- Clean up temporary global scalars ----
    foreach sc in n_total algorithm n_interior n_stage2_used l1_reps valid_reps ///
        ll sigma sigma_se sigma_ci_lo sigma_ci_hi sigma_p mean_score ///
        geom_mean_score n_weakly_eff n_strongly_eff mean_scale_eff ///
        n_transitions ec tc tfp pec sec reps alpha seed bandwidth ///
        mean_orig_score mean_bc_score mean_bias n_dmus n_inputs n_outputs ///
        n_periods n_covariates threads_used elapsed_ms ccr_mean ccr_geom ///
        ccr_strong bcc_mean bcc_geom bcc_strong banker_f_exp banker_p_exp ///
        banker_f_hn banker_p_hn {
        capture scalar drop _bdea_`sc'
    }
end

* ---------------------------------------------------------------------------
* Helper: resolve compiled `bankdea` executable path
* ---------------------------------------------------------------------------
program define _bankdea_find_bin, rclass
    version 14.0
    syntax [, BINary(string)]

    local sep "/"
    local exes "bankdea bankdea-cli"
    if "`c(os)'" == "Windows" {
        local sep "\"
        local exes "bankdea.exe bankdea-cli.exe bankdea bankdea-cli"
    }

    if `"`binary'"' != "" {
        return local bin_path `"`binary'"'
        exit
    }

    local env_bin : environment BANKDEA_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin_path `"`env_bin'"'
            exit
        }
    }

    local cargo_tgt : environment CARGO_TARGET_DIR
    if `"`cargo_tgt'"' != "" {
        foreach prof in release debug {
            foreach exe of local exes {
                local cand `"`cargo_tgt'`sep'`prof'`sep'`exe'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin_path `"`cand'"'
                    exit
                }
            }
        }
    }

    * Search relative to the installed bankdea.ado directory first.
    capture findfile bankdea.ado
    if _rc == 0 {
        local ado_fn `"`r(fn)'"'
        local ado_dir = regexr(`"`ado_fn'"', "[/\\][^/\\]+$", "")
        foreach up in "..`sep'.." "..`sep'..`sep'..`sep'.." {
            foreach prof in release debug {
                foreach exe of local exes {
                    local cand `"`ado_dir'`sep'`up'`sep'target`sep'`prof'`sep'`exe'"'
                    capture confirm file `"`cand'"'
                    if _rc == 0 {
                        return local bin_path `"`cand'"'
                        exit
                    }
                }
            }
        }
    }

    local pwd_dir `"`c(pwd)'"'
    foreach up in "" "..`sep'.." {
        foreach prof in release debug {
            foreach exe of local exes {
                if "`up'" == "" {
                    local cand `"`pwd_dir'`sep'target`sep'`prof'`sep'`exe'"'
                }
                else {
                    local cand `"`pwd_dir'`sep'`up'`sep'target`sep'`prof'`sep'`exe'"'
                }
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin_path `"`cand'"'
                    exit
                }
            }
        }
    }

    * Fall back to PATH lookup (`bankdea`).
    local default_exe : word 1 of `exes'
    return local bin_path `"`default_exe'"'
end

* ---------------------------------------------------------------------------
* Helper: mirror active e() scalars into r() without disturbing e()
* ---------------------------------------------------------------------------
program define _bankdea_set_r, rclass
    version 14.0
    syntax, MODel(string)

    local escs : e(scalars)
    foreach s of local escs {
        return scalar `s' = e(`s')
    }
    return local cmd         "`e(cmd)'"
    return local model       "`model'"
    return local orientation "`e(orientation)'"
    return local rts         "`e(rts)'"
    return local binary      `"`e(binary)'"'
end

* ---------------------------------------------------------------------------
* Built-in Mata RFC-8259 JSON cursor & Stata result loader
* ---------------------------------------------------------------------------
mata:

real scalar _bankdea_ws(real rowvector B, real scalar pos)
{
    real scalar n, p, c
    n = cols(B)
    if (pos < 1 | pos > n) {
        return(pos < 1 ? 0 : n + 1)
    }
    p = pos
    while (p <= n) {
        c = B[p]
        if (c == 32 | c == 9 | c == 10 | c == 13) {
            p = p + 1
        }
        else {
            break
        }
    }
    return(p)
}

real scalar _bankdea_skip_string(real rowvector B, real scalar pos)
{
    real scalar n, p
    n = cols(B)
    p = pos
    if (p < 1 | p > n | B[p] != 34) {
        return(p)
    }
    p = p + 1
    while (p <= n) {
        if (B[p] == 92) {
            p = p + 2
        }
        else if (B[p] == 34) {
            return(p + 1)
        }
        else {
            p = p + 1
        }
    }
    return(n + 1)
}

string scalar _bankdea_read_string(string scalar s, real rowvector B, real scalar pos)
{
    real scalar start_p, end_p, i, len, ch, nxt
    string scalar raw, out
    if (pos < 1 | pos > cols(B) | B[pos] != 34) {
        return("")
    }
    start_p = pos + 1
    end_p = _bankdea_skip_string(B, pos)
    if (end_p - 2 < start_p) {
        return("")
    }
    raw = substr(s, start_p, (end_p - 1) - start_p)
    if (strpos(raw, char(92)) == 0) {
        return(raw)
    }
    out = ""
    len = end_p - 1
    i = start_p
    while (i < len) {
        ch = B[i]
        if (ch == 92 & i + 1 < len) {
            nxt = B[i + 1]
            if (nxt == 34)       out = out + char(34)
            else if (nxt == 92)  out = out + char(92)
            else if (nxt == 47)  out = out + "/"
            else if (nxt == 110) out = out + char(10)
            else if (nxt == 114) out = out + char(13)
            else if (nxt == 116) out = out + char(9)
            else                 out = out + char(nxt)
            i = i + 2
        }
        else {
            out = out + char(ch)
            i = i + 1
        }
    }
    return(out)
}

real scalar _bankdea_skip_value(real rowvector B, real scalar pos)
{
    real scalar n, p, c, depth
    n = cols(B)
    p = _bankdea_ws(B, pos)
    if (p < 1 | p > n) {
        return(p)
    }
    c = B[p]
    if (c == 34) {
        return(_bankdea_skip_string(B, p))
    }
    if (c == 123 | c == 91) {
        depth = 0
        while (p <= n) {
            c = B[p]
            if (c == 34) {
                p = _bankdea_skip_string(B, p)
            }
            else if (c == 123 | c == 91) {
                depth = depth + 1
                p = p + 1
            }
            else if (c == 125 | c == 93) {
                depth = depth - 1
                p = p + 1
                if (depth == 0) {
                    return(p)
                }
            }
            else {
                p = p + 1
            }
        }
        return(n + 1)
    }
    while (p <= n) {
        c = B[p]
        if (c == 44 | c == 125 | c == 93 | c == 32 | c == 9 | c == 10 | c == 13) {
            break
        }
        p = p + 1
    }
    return(p)
}

real scalar _bankdea_find_key(string scalar s, real rowvector B, real scalar obj_pos, string scalar target)
{
    real scalar n, p
    string scalar k
    n = cols(B)
    if (obj_pos < 1 | obj_pos > n) {
        return(0)
    }
    p = _bankdea_ws(B, obj_pos)
    if (p < 1 | p > n | B[p] != 123) {
        return(0)
    }
    p = _bankdea_ws(B, p + 1)
    if (p <= n & B[p] == 125) {
        return(0)
    }
    while (p <= n) {
        p = _bankdea_ws(B, p)
        if (p > n | B[p] != 34) {
            return(0)
        }
        k = _bankdea_read_string(s, B, p)
        p = _bankdea_skip_string(B, p)
        p = _bankdea_ws(B, p)
        if (p > n | B[p] != 58) {
            return(0)
        }
        p = _bankdea_ws(B, p + 1)
        if (k == target) {
            return(p)
        }
        p = _bankdea_skip_value(B, p)
        p = _bankdea_ws(B, p)
        if (p <= n & B[p] == 44) {
            p = p + 1
        }
        else {
            return(0)
        }
    }
    return(0)
}

real scalar _bankdea_parse_num_at(string scalar s, real rowvector B, real scalar pos)
{
    real scalar p, end_p
    string scalar tok
    if (pos <= 0 | pos > cols(B)) {
        return(.)
    }
    p = _bankdea_ws(B, pos)
    end_p = _bankdea_skip_value(B, p)
    tok = strtrim(substr(s, p, end_p - p))
    if (tok == "null" | tok == "") {
        return(.)
    }
    return(strtoreal(tok))
}

real scalar _bankdea_get_num(string scalar s, real rowvector B, real scalar obj_pos, string scalar key)
{
    real scalar vp
    vp = _bankdea_find_key(s, B, obj_pos, key)
    if (vp == 0) {
        return(.)
    }
    return(_bankdea_parse_num_at(s, B, vp))
}

string scalar _bankdea_get_str(string scalar s, real rowvector B, real scalar obj_pos, string scalar key)
{
    real scalar vp
    vp = _bankdea_find_key(s, B, obj_pos, key)
    if (vp == 0 | vp > cols(B)) {
        return("")
    }
    vp = _bankdea_ws(B, vp)
    if (B[vp] != 34) {
        return("")
    }
    return(_bankdea_read_string(s, B, vp))
}

real colvector _bankdea_get_num_array(string scalar s, real rowvector B, real scalar arr_pos)
{
    real scalar n, pos, cap, k, end_p
    real colvector out
    string scalar tok
    n = cols(B)
    if (arr_pos < 1 | arr_pos > n) {
        return(J(0, 1, .))
    }
    pos = _bankdea_ws(B, arr_pos)
    if (pos < 1 | pos > n | B[pos] != 91) {
        return(J(0, 1, .))
    }
    pos = _bankdea_ws(B, pos + 1)
    if (pos <= n & B[pos] == 93) {
        return(J(0, 1, .))
    }
    cap = 64
    out = J(cap, 1, .)
    k = 0
    while (pos <= n) {
        pos = _bankdea_ws(B, pos)
        end_p = _bankdea_skip_value(B, pos)
        tok = strtrim(substr(s, pos, end_p - pos))
        k = k + 1
        if (k > cap) {
            out = out \ J(cap, 1, .)
            cap = cap * 2
        }
        out[k] = (tok == "null" ? . : strtoreal(tok))
        pos = _bankdea_ws(B, end_p)
        if (pos <= n & B[pos] == 44) {
            pos = pos + 1
        }
        else {
            break
        }
    }
    return(out[1..k])
}

real colvector _bankdea_get_obj_starts(real rowvector B, real scalar arr_pos)
{
    real scalar n, pos, cap, k
    real colvector out
    n = cols(B)
    if (arr_pos < 1 | arr_pos > n) {
        return(J(0, 1, .))
    }
    pos = _bankdea_ws(B, arr_pos)
    if (pos < 1 | pos > n | B[pos] != 91) {
        return(J(0, 1, .))
    }
    pos = _bankdea_ws(B, pos + 1)
    if (pos <= n & B[pos] == 93) {
        return(J(0, 1, .))
    }
    cap = 64
    out = J(cap, 1, .)
    k = 0
    while (pos <= n) {
        pos = _bankdea_ws(B, pos)
        if (pos > n | B[pos] != 123) {
            break
        }
        k = k + 1
        if (k > cap) {
            out = out \ J(cap, 1, .)
            cap = cap * 2
        }
        out[k] = pos
        pos = _bankdea_skip_value(B, pos)
        pos = _bankdea_ws(B, pos)
        if (pos <= n & B[pos] == 44) {
            pos = pos + 1
        }
        else {
            break
        }
    }
    if (k == 0) {
        return(J(0, 1, .))
    }
    return(out[1..k])
}

void _bankdea_fill_sw07_matrices(
    string scalar s,
    real rowvector B,
    real scalar sw_pos,
    string scalar cov_list,
    string scalar b_name,
    string scalar V_name,
    string scalar tbl_name,
    real scalar post_bv
)
{
    real scalar coefs_pos, sig_pos, k, i, idx
    real colvector cstarts
    real rowvector b_vec
    real matrix V_mat, tbl
    string rowvector cov_tokens, b_names
    string colvector r_names
    string matrix stripe, rstripe, cstripe
    string scalar raw_nm, mapped_nm

    cov_tokens = tokens(cov_list)
    coefs_pos = _bankdea_find_key(s, B, sw_pos, "coefficients")
    sig_pos   = _bankdea_find_key(s, B, sw_pos, "sigma")
    cstarts   = _bankdea_get_obj_starts(B, coefs_pos)
    k = rows(cstarts)

    b_vec   = J(1, k, .)
    V_mat   = J(k, k, 0)
    tbl     = J(k + 1, 7, .)
    b_names = J(1, k, "")
    r_names = J(k + 1, 1, "")

    for (i = 1; i <= k; i++) {
        raw_nm = _bankdea_get_str(s, B, cstarts[i], "name")
        if (raw_nm == "intercept") {
            mapped_nm = "_cons"
        }
        else if (substr(raw_nm, 1, 4) == "__z_") {
            idx = strtoreal(substr(raw_nm, 5, .))
            if (idx >= 1 & idx <= cols(cov_tokens)) {
                mapped_nm = cov_tokens[idx]
            }
            else {
                mapped_nm = raw_nm
            }
        }
        else {
            mapped_nm = raw_nm
        }
        b_names[i] = mapped_nm
        r_names[i] = mapped_nm

        tbl[i, 1] = _bankdea_get_num(s, B, cstarts[i], "estimate")
        tbl[i, 2] = _bankdea_get_num(s, B, cstarts[i], "bootstrap_mean")
        tbl[i, 3] = _bankdea_get_num(s, B, cstarts[i], "bootstrap_bias")
        tbl[i, 4] = _bankdea_get_num(s, B, cstarts[i], "bootstrap_std_err")
        tbl[i, 5] = _bankdea_get_num(s, B, cstarts[i], "ci_lower")
        tbl[i, 6] = _bankdea_get_num(s, B, cstarts[i], "ci_upper")
        tbl[i, 7] = _bankdea_get_num(s, B, cstarts[i], "p_value_two_sided")

        b_vec[i]    = tbl[i, 1]
        V_mat[i, i] = tbl[i, 4]^2
    }

    r_names[k + 1] = "sigma"
    if (sig_pos > 0) {
        tbl[k + 1, 1] = _bankdea_get_num(s, B, sig_pos, "estimate")
        tbl[k + 1, 2] = _bankdea_get_num(s, B, sig_pos, "bootstrap_mean")
        tbl[k + 1, 3] = _bankdea_get_num(s, B, sig_pos, "bootstrap_bias")
        tbl[k + 1, 4] = _bankdea_get_num(s, B, sig_pos, "bootstrap_std_err")
        tbl[k + 1, 5] = _bankdea_get_num(s, B, sig_pos, "ci_lower")
        tbl[k + 1, 6] = _bankdea_get_num(s, B, sig_pos, "ci_upper")
        tbl[k + 1, 7] = _bankdea_get_num(s, B, sig_pos, "p_value_two_sided")
    }

    st_numscalar("_bdea_sigma",       tbl[k + 1, 1])
    st_numscalar("_bdea_sigma_se",    tbl[k + 1, 4])
    st_numscalar("_bdea_sigma_ci_lo", tbl[k + 1, 5])
    st_numscalar("_bdea_sigma_ci_hi", tbl[k + 1, 6])
    st_numscalar("_bdea_sigma_p",     tbl[k + 1, 7])

    cstripe = (J(7, 1, ""), ("estimate" \ "boot_mean" \ "boot_bias" \ "boot_se" \ "ci_lower" \ "ci_upper" \ "p_value"))
    rstripe = (J(k + 1, 1, ""), r_names)
    st_matrix(tbl_name, tbl)
    st_matrixrowstripe(tbl_name, rstripe)
    st_matrixcolstripe(tbl_name, cstripe)

    if (post_bv & k > 0) {
        stripe = (J(k, 1, ""), b_names')
        st_matrix(b_name, b_vec)
        st_matrixcolstripe(b_name, stripe)
        st_matrix(V_name, V_mat)
        st_matrixrowstripe(V_name, stripe)
        st_matrixcolstripe(V_name, stripe)
    }
}

void _bankdea_parse_and_load(
    string scalar json_path,
    string scalar model,
    string scalar touse_var,
    string scalar cov_list,
    string scalar gen_prefix,
    real scalar has_scalerts,
    string scalar b_name,
    string scalar V_name,
    string scalar tbl_name,
    string scalar trans_name
)
{
    string colvector lines, rts_vec, tr_labels
    string scalar s, p_from, p_to
    real rowvector B
    real scalar root, pos, i, n_items, alg, ccr_p, bcc_p, bk_p, malm_p, boot_p, sw_p, n_touse
    real colvector starts, scores, slacks, se_vec, bc_vec, ccr_sc, bcc_sc
    real matrix tr_mat
    string matrix rstripe, cstripe

    lines = cat(json_path)
    s = invtokens(lines', " ")
    B = ascii(s)
    root = _bankdea_ws(B, 1)
    n_touse = sum(st_data(., touse_var) :!= 0)

    if (model == "dea") {
        st_numscalar("_bdea_mean_score",      _bankdea_get_num(s, B, root, "mean_score"))
        st_numscalar("_bdea_geom_mean_score", _bankdea_get_num(s, B, root, "geometric_mean_score"))
        st_numscalar("_bdea_n_weakly_eff",    _bankdea_get_num(s, B, root, "n_weakly_efficient"))
        st_numscalar("_bdea_n_strongly_eff",  _bankdea_get_num(s, B, root, "n_strongly_efficient"))

        pos = _bankdea_find_key(s, B, root, "dmus")
        starts = _bankdea_get_obj_starts(B, pos)
        n_items = rows(starts)
        scores  = J(n_items, 1, .)
        slacks  = J(n_items, 1, .)
        se_vec  = J(n_items, 1, .)
        rts_vec = J(n_items, 1, "")
        for (i = 1; i <= n_items; i++) {
            scores[i]  = _bankdea_get_num(s, B, starts[i], "score")
            slacks[i]  = _bankdea_get_num(s, B, starts[i], "total_slack")
            se_vec[i]  = _bankdea_get_num(s, B, starts[i], "scale_efficiency")
            rts_vec[i] = _bankdea_get_str(s, B, starts[i], "rts_classification")
        }
        st_numscalar("_bdea_mean_scale_eff", (has_scalerts ? mean(se_vec) : .))
        if (gen_prefix != "" & n_items == n_touse) {
            st_store(., gen_prefix, touse_var, scores)
            st_store(., gen_prefix + "_slack", touse_var, slacks)
            if (has_scalerts) {
                st_store(., gen_prefix + "_se", touse_var, se_vec)
                st_sstore(., gen_prefix + "_rts", touse_var, rts_vec)
            }
        }
    }
    else if (model == "malmquist") {
        st_numscalar("_bdea_ec",  _bankdea_get_num(s, B, root, "overall_geom_mean_ec"))
        st_numscalar("_bdea_tc",  _bankdea_get_num(s, B, root, "overall_geom_mean_tc"))
        st_numscalar("_bdea_tfp", _bankdea_get_num(s, B, root, "overall_geom_mean_tfp"))
        st_numscalar("_bdea_pec", _bankdea_get_num(s, B, root, "overall_geom_mean_pec"))
        st_numscalar("_bdea_sec", _bankdea_get_num(s, B, root, "overall_geom_mean_sec"))

        pos = _bankdea_find_key(s, B, root, "transitions")
        starts = _bankdea_get_obj_starts(B, pos)
        n_items = rows(starts)
        st_numscalar("_bdea_n_transitions", n_items)
        tr_mat = J(n_items, 7, .)
        tr_labels = J(n_items, 1, "")
        for (i = 1; i <= n_items; i++) {
            p_from = _bankdea_get_str(s, B, starts[i], "from_period")
            p_to   = _bankdea_get_str(s, B, starts[i], "to_period")
            tr_labels[i] = substr("p_" + subinstr(subinstr(p_from + "_" + p_to, "-", "_", .), " ", "_", .), 1, 32)
            tr_mat[i, 1] = _bankdea_get_num(s, B, starts[i], "n_feasible")
            tr_mat[i, 2] = _bankdea_get_num(s, B, starts[i], "n_infeasible")
            tr_mat[i, 3] = _bankdea_get_num(s, B, starts[i], "geom_mean_ec")
            tr_mat[i, 4] = _bankdea_get_num(s, B, starts[i], "geom_mean_tc")
            tr_mat[i, 5] = _bankdea_get_num(s, B, starts[i], "geom_mean_tfp")
            tr_mat[i, 6] = _bankdea_get_num(s, B, starts[i], "geom_mean_pec")
            tr_mat[i, 7] = _bankdea_get_num(s, B, starts[i], "geom_mean_sec")
        }
        if (n_items > 0) {
            cstripe = (J(7, 1, ""), ("n_feasible" \ "n_infeasible" \ "ec" \ "tc" \ "tfp" \ "pec" \ "sec"))
            rstripe = (J(n_items, 1, ""), tr_labels)
            st_matrix(trans_name, tr_mat)
            st_matrixrowstripe(trans_name, rstripe)
            st_matrixcolstripe(trans_name, cstripe)
        }
    }
    else if (model == "bootstrap") {
        st_numscalar("_bdea_reps",            _bankdea_get_num(s, B, root, "replications"))
        st_numscalar("_bdea_alpha",           _bankdea_get_num(s, B, root, "alpha"))
        st_numscalar("_bdea_seed",            _bankdea_get_num(s, B, root, "seed"))
        st_numscalar("_bdea_bandwidth",       _bankdea_get_num(s, B, root, "bandwidth_used"))
        st_numscalar("_bdea_mean_orig_score", _bankdea_get_num(s, B, root, "mean_original_score"))
        st_numscalar("_bdea_mean_bc_score",   _bankdea_get_num(s, B, root, "mean_bias_corrected_score"))
        st_numscalar("_bdea_mean_bias",       _bankdea_get_num(s, B, root, "mean_bias"))

        pos = _bankdea_find_key(s, B, root, "bias_corrected_scores")
        bc_vec = _bankdea_get_num_array(s, B, pos)
        if (gen_prefix != "" & rows(bc_vec) == n_touse) {
            st_store(., gen_prefix, touse_var, bc_vec)
        }
    }
    else if (model == "truncreg") {
        alg = _bankdea_get_num(s, B, root, "algorithm")
        st_numscalar("_bdea_algorithm", alg)
        st_numscalar("_bdea_n_total",   _bankdea_get_num(s, B, root, "n_total"))
        if (alg == 1) {
            st_numscalar("_bdea_n_interior", _bankdea_get_num(s, B, root, "n_interior"))
            st_numscalar("_bdea_valid_reps", _bankdea_get_num(s, B, root, "valid_replications"))
            st_numscalar("_bdea_ll",         _bankdea_get_num(s, B, root, "log_likelihood"))
        }
        else {
            st_numscalar("_bdea_n_interior",    _bankdea_get_num(s, B, root, "n_stage1_interior"))
            st_numscalar("_bdea_n_stage2_used", _bankdea_get_num(s, B, root, "n_stage2_used"))
            st_numscalar("_bdea_l1_reps",       _bankdea_get_num(s, B, root, "l1_replications"))
            st_numscalar("_bdea_valid_reps",    _bankdea_get_num(s, B, root, "l2_valid_replications"))
            st_numscalar("_bdea_ll",            _bankdea_get_num(s, B, root, "stage2_log_likelihood"))
        }
        _bankdea_fill_sw07_matrices(s, B, root, cov_list, b_name, V_name, tbl_name, 1)
    }
    else if (model == "estimate") {
        st_numscalar("_bdea_n_dmus",       _bankdea_get_num(s, B, root, "n_dmus"))
        st_numscalar("_bdea_n_inputs",     _bankdea_get_num(s, B, root, "n_inputs"))
        st_numscalar("_bdea_n_outputs",    _bankdea_get_num(s, B, root, "n_outputs"))
        st_numscalar("_bdea_n_periods",    _bankdea_get_num(s, B, root, "n_periods"))
        st_numscalar("_bdea_n_covariates", _bankdea_get_num(s, B, root, "n_covariates"))
        st_numscalar("_bdea_threads_used", _bankdea_get_num(s, B, root, "threads_used"))
        st_numscalar("_bdea_elapsed_ms",   _bankdea_get_num(s, B, root, "elapsed_ms"))

        ccr_p = _bankdea_find_key(s, B, root, "ccr")
        bcc_p = _bankdea_find_key(s, B, root, "bcc")
        bk_p  = _bankdea_find_key(s, B, root, "banker_rts_test")

        st_numscalar("_bdea_ccr_mean",       _bankdea_get_num(s, B, ccr_p, "mean_score"))
        st_numscalar("_bdea_ccr_geom",       _bankdea_get_num(s, B, ccr_p, "geometric_mean_score"))
        st_numscalar("_bdea_ccr_strong",     _bankdea_get_num(s, B, ccr_p, "n_strongly_efficient"))
        st_numscalar("_bdea_bcc_mean",       _bankdea_get_num(s, B, bcc_p, "mean_score"))
        st_numscalar("_bdea_bcc_geom",       _bankdea_get_num(s, B, bcc_p, "geometric_mean_score"))
        st_numscalar("_bdea_bcc_strong",     _bankdea_get_num(s, B, bcc_p, "n_strongly_efficient"))
        st_numscalar("_bdea_mean_scale_eff", _bankdea_get_num(s, B, bcc_p, "mean_scale_efficiency"))
        st_numscalar("_bdea_banker_f_exp",   _bankdea_get_num(s, B, bk_p, "f_stat_exponential"))
        st_numscalar("_bdea_banker_p_exp",   _bankdea_get_num(s, B, bk_p, "p_value_exponential"))
        st_numscalar("_bdea_banker_f_hn",    _bankdea_get_num(s, B, bk_p, "f_stat_half_normal"))
        st_numscalar("_bdea_banker_p_hn",    _bankdea_get_num(s, B, bk_p, "p_value_half_normal"))

        if (gen_prefix != "") {
            ccr_sc = _bankdea_get_num_array(s, B, _bankdea_find_key(s, B, ccr_p, "scores"))
            bcc_sc = _bankdea_get_num_array(s, B, _bankdea_find_key(s, B, bcc_p, "scores"))
            if (rows(ccr_sc) == n_touse & rows(bcc_sc) == n_touse) {
                st_store(., gen_prefix + "_ccr", touse_var, ccr_sc)
                st_store(., gen_prefix + "_bcc", touse_var, bcc_sc)
            }
            else {
                printf("{txt}note: generate(%s_ccr/%s_bcc) skipped because estimate returns %g cross-sectional DMU scores for %g sample rows.\n", gen_prefix, gen_prefix, rows(ccr_sc), n_touse)
            }
        }

        malm_p = _bankdea_find_key(s, B, root, "malmquist")
        if (malm_p >= 1 & malm_p <= cols(B)) {
            if (B[malm_p] == 123) {
                st_numscalar("_bdea_ec",  _bankdea_get_num(s, B, malm_p, "overall_geom_mean_ec"))
                st_numscalar("_bdea_tc",  _bankdea_get_num(s, B, malm_p, "overall_geom_mean_tc"))
                st_numscalar("_bdea_tfp", _bankdea_get_num(s, B, malm_p, "overall_geom_mean_tfp"))
                st_numscalar("_bdea_pec", _bankdea_get_num(s, B, malm_p, "overall_geom_mean_pec"))
                st_numscalar("_bdea_sec", _bankdea_get_num(s, B, malm_p, "overall_geom_mean_sec"))
            }
            else {
                st_numscalar("_bdea_tfp", .)
            }
        }
        else {
            st_numscalar("_bdea_tfp", .)
        }

        boot_p = _bankdea_find_key(s, B, root, "bootstrap_sw98")
        if (boot_p >= 1 & boot_p <= cols(B)) {
            if (B[boot_p] == 123) {
                st_numscalar("_bdea_bandwidth",     _bankdea_get_num(s, B, boot_p, "bandwidth_used"))
                st_numscalar("_bdea_mean_bc_score", _bankdea_get_num(s, B, boot_p, "mean_bias_corrected_score"))
                st_numscalar("_bdea_mean_bias",     _bankdea_get_num(s, B, boot_p, "mean_bias"))
            }
            else {
                st_numscalar("_bdea_mean_bc_score", .)
            }
        }
        else {
            st_numscalar("_bdea_mean_bc_score", .)
        }

        sw_p = _bankdea_find_key(s, B, root, "truncreg_sw07")
        if (sw_p >= 1 & sw_p <= cols(B)) {
            if (B[sw_p] == 123) {
                st_numscalar("_bdea_ll", _bankdea_get_num(s, B, sw_p, "stage2_log_likelihood"))
                _bankdea_fill_sw07_matrices(s, B, sw_p, cov_list, b_name, V_name, tbl_name, 0)
            }
            else {
                st_numscalar("_bdea_ll", .)
            }
        }
        else {
            st_numscalar("_bdea_ll", .)
        }
    }
}

end
