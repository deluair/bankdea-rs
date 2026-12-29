#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle & benchmark for bankdea-rs.
#
# Uses ONLY pre-installed packages: base, stats, utils, data.table.
# Zero install.packages() calls. Zero lpSolve/Benchmarking/rDEA/jsonlite deps.
#
# Implements:
#   - Exact two-phase Revised Simplex LP solver (Ruiz equilibration, Sherman-Morrison
#     basis inverse update with periodic exact solve() refactorization, Harris
#     two-pass ratio test, Bland's anti-cycling rule)
#   - Two-stage exact max-slack CCR (CRS), BCC (VRS), NIRS & NDRS DEA
#   - Fare-Grosskopf-Lovell (1985) returns-to-scale & scale efficiency
#   - Banker (1993) asymptotic RTS F-tests (exponential & half-normal)
#   - Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP (2-way & 3-way VRS)
#   - Simar & Wilson (1998) smoothed homogeneous bootstrap (reflected Silverman BW)
#   - Tail-stable left-truncated normal MLE (Laplace CF + QR damped Newton + HC1)
#   - Robert (1995) exact left-truncated normal sampler
#   - Simar & Wilson (2007) Algorithms #1 & #2
#   - Pure base-R RFC 8259 JSON serializer (no jsonlite)
#
# Outputs structured JSON to benchmarks/r_results.json (or --output).

options(scipen = 0L, digits = 17L)

INPUT_COLS <- c("total_deposits", "total_equity", "interest_expense")
OUTPUT_COLS <- c("total_loans_net", "other_earning_assets", "interest_income")
COV_COLS <- c("log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets")

# ---------------------------------------------------------------------------
# Path & CLI argument helpers
# ---------------------------------------------------------------------------

get_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    script_dir <- dirname(script_path)
    if (basename(script_dir) == "benchmarks") {
      return(dirname(script_dir))
    }
    return(script_dir)
  }
  if (file.exists("benchmarks/data/parity.csv")) {
    return(normalizePath(".", mustWork = TRUE))
  }
  if (file.exists("data/parity.csv")) {
    return(normalizePath("..", mustWork = TRUE))
  }
  normalizePath(".", mustWork = TRUE)
}

parse_cli_args <- function(repo_root) {
  cfg <- list(
    parity_csv = file.path(repo_root, "benchmarks", "data", "parity.csv"),
    scale_csv = file.path(repo_root, "benchmarks", "data", "scale.csv"),
    output = file.path(repo_root, "benchmarks", "r_results.json"),
    parity_reps = 200L,
    parity_l1 = 50L,
    parity_l2 = 200L,
    scale_reps = 5L,
    scale_l1 = 5L,
    scale_l2 = 100L,
    scale_runs = 3L,
    seed = 20260101L,
    max_total_s = 55.0,
    run_scale = TRUE
  )
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1L
  n_args <- length(args)
  while (i <= n_args) {
    a <- args[i]
    if (a == "--no-scale") {
      cfg$run_scale <- FALSE
      i <- i + 1L
      next
    }
    if (i < n_args) {
      val <- args[i + 1L]
      if (a == "--parity-csv") { cfg$parity_csv <- val; i <- i + 2L; next }
      if (a == "--scale-csv") { cfg$scale_csv <- val; i <- i + 2L; next }
      if (a == "--output") { cfg$output <- val; i <- i + 2L; next }
      if (a == "--parity-reps") { cfg$parity_reps <- as.integer(val); i <- i + 2L; next }
      if (a == "--parity-l1") { cfg$parity_l1 <- as.integer(val); i <- i + 2L; next }
      if (a == "--parity-l2") { cfg$parity_l2 <- as.integer(val); i <- i + 2L; next }
      if (a == "--scale-reps") { cfg$scale_reps <- as.integer(val); i <- i + 2L; next }
      if (a == "--scale-l1") { cfg$scale_l1 <- as.integer(val); i <- i + 2L; next }
      if (a == "--scale-l2") { cfg$scale_l2 <- as.integer(val); i <- i + 2L; next }
      if (a == "--scale-runs") { cfg$scale_runs <- as.integer(val); i <- i + 2L; next }
      if (a == "--seed") { cfg$seed <- as.integer(val); i <- i + 2L; next }
      if (a == "--max-total-s") { cfg$max_total_s <- as.numeric(val); i <- i + 2L; next }
    }
    stop(sprintf("Unknown or incomplete CLI argument: %s", a))
  }
  cfg
}

elapsed_ms_since <- function(t0) {
  (proc.time()[["elapsed"]] - t0) * 1000.0
}

elapsed_s_since <- function(t0) {
  proc.time()[["elapsed"]] - t0
}

# ---------------------------------------------------------------------------
# Pure base-R JSON serializer (RFC 8259 compliant, no jsonlite required)
# ---------------------------------------------------------------------------

json_array <- function(x) {
  structure(x, class = "json_array")
}

json_escape_string <- function(s) {
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_scalar_num <- function(x) {
  if (is.na(x) || !is.finite(x)) {
    return("null")
  }
  if (is.integer(x)) {
    return(as.character(x))
  }
  if (x == 0.0) {
    return("0")
  }
  sprintf("%.17g", x)
}

json_vec_num <- function(x) {
  n <- length(x)
  if (n == 0L) {
    return("[]")
  }
  out <- character(n)
  bad <- is.na(x) | !is.finite(x)
  if (any(bad)) {
    out[bad] <- "null"
  }
  good <- !bad
  if (any(good)) {
    if (is.integer(x)) {
      out[good] <- as.character(x[good])
    } else {
      vals <- x[good]
      s <- sprintf("%.17g", vals)
      s[vals == 0.0] <- "0"
      out[good] <- s
    }
  }
  paste0("[", paste(out, collapse = ","), "]")
}

to_json <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "json_array")) {
    raw_x <- unclass(x)
    if (is.list(raw_x)) {
      if (length(raw_x) == 0L) return("[]")
      elems <- vapply(raw_x, to_json, character(1L), USE.NAMES = FALSE)
      return(paste0("[", paste(elems, collapse = ","), "]"))
    }
    if (is.numeric(raw_x) || is.integer(raw_x)) {
      return(json_vec_num(raw_x))
    }
    if (is.logical(raw_x)) {
      if (length(raw_x) == 0L) return("[]")
      elems <- ifelse(is.na(raw_x), "null", ifelse(raw_x, "true", "false"))
      return(paste0("[", paste(elems, collapse = ","), "]"))
    }
    if (is.character(raw_x)) {
      if (length(raw_x) == 0L) return("[]")
      elems <- ifelse(is.na(raw_x), "null", vapply(raw_x, json_escape_string, character(1L), USE.NAMES = FALSE))
      return(paste0("[", paste(elems, collapse = ","), "]"))
    }
    stop("Unsupported json_array element type")
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms)) {
      if (length(x) == 0L) return("{}")
      pairs <- character(length(x))
      for (i in seq_along(x)) {
        pairs[i] <- paste0(json_escape_string(nms[i]), ":", to_json(x[[i]]))
      }
      return(paste0("{", paste(pairs, collapse = ","), "}"))
    }
    if (length(x) == 0L) return("[]")
    elems <- vapply(x, to_json, character(1L), USE.NAMES = FALSE)
    return(paste0("[", paste(elems, collapse = ","), "]"))
  }
  if (is.logical(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(if (x) "true" else "false")
    }
    return(to_json(json_array(x)))
  }
  if (is.integer(x) || is.numeric(x)) {
    if (length(x) == 1L) {
      return(json_scalar_num(x))
    }
    return(json_vec_num(x))
  }
  if (is.character(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(json_escape_string(x))
    }
    return(to_json(json_array(x)))
  }
  stop(sprintf("Unsupported object class for JSON serialization: %s", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# Data loading (data.table::fread with base read.csv fallback)
# ---------------------------------------------------------------------------

load_panel_csv <- function(csv_path) {
  if (!file.exists(csv_path)) {
    stop(sprintf("CSV file not found: %s", csv_path))
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(csv_path, data.table = FALSE, showProgress = FALSE)
  } else {
    df <- utils::read.csv(csv_path, stringsAsFactors = FALSE)
  }
  df$period <- as.character(df$period)
  df$dmu_id <- as.character(df$dmu_id)

  periods <- sort(unique(df$period))
  grouped <- vector("list", length(periods))
  names(grouped) <- periods
  for (p in periods) {
    grouped[[p]] <- df[df$period == p, , drop = FALSE]
  }

  cs <- grouped[[periods[1L]]]
  x_cs <- as.matrix(cs[, INPUT_COLS, drop = FALSE])
  y_cs <- as.matrix(cs[, OUTPUT_COLS, drop = FALSE])
  z_raw <- as.matrix(cs[, COV_COLS, drop = FALSE])
  storage.mode(x_cs) <- "double"
  storage.mode(y_cs) <- "double"
  storage.mode(z_raw) <- "double"
  z_cs <- cbind(1.0, z_raw)
  colnames(z_cs) <- c("intercept", COV_COLS)

  panel <- NULL
  if (length(periods) >= 2L) {
    common_ids <- grouped[[periods[1L]]]$dmu_id
    for (idx_p in 2L:length(periods)) {
      common_ids <- common_ids[common_ids %in% grouped[[periods[idx_p]]]$dmu_id]
    }
    panel <- vector("list", length(periods))
    for (idx_p in seq_along(periods)) {
      sub <- grouped[[periods[idx_p]]]
      ord <- match(common_ids, sub$dmu_id)
      sub <- sub[ord, , drop = FALSE]
      xp <- as.matrix(sub[, INPUT_COLS, drop = FALSE])
      yp <- as.matrix(sub[, OUTPUT_COLS, drop = FALSE])
      storage.mode(xp) <- "double"
      storage.mode(yp) <- "double"
      panel[[idx_p]] <- list(x = xp, y = yp, ids = common_ids)
    }
  }

  list(
    periods = periods,
    ids = cs$dmu_id,
    x = x_cs,
    y = y_cs,
    z = z_cs,
    cov_names = c("intercept", COV_COLS),
    panel = panel
  )
}

# ---------------------------------------------------------------------------
# Exact Two-Phase Revised Simplex LP Solver (pure R base/stats)
#   min c'z   s.t.  A z = b,  z >= 0
#   A: (p x q) double matrix, b: length-p double, c: length-q double
# ---------------------------------------------------------------------------

safe_inv <- function(B) {
  inv <- tryCatch(solve(B), error = function(e) NULL)
  if (is.null(inv) || any(!is.finite(inv))) {
    return(NULL)
  }
  inv
}

ruiz_equilibrate <- function(A, b, c_vec, max_ruiz = 6L) {
  p <- nrow(A)
  q <- ncol(A)
  dr <- rep(1.0, p)
  dc <- rep(1.0, q)
  if (max_ruiz <= 0L) {
    return(list(A = A, b = b, c = c_vec, dr = dr, dc = dc))
  }
  for (iter in seq_len(max_ruiz)) {
    changed <- FALSE
    # Row scaling (p is small: 6-7 in banking DEA)
    for (r in seq_len(p)) {
      rmax <- max(abs(A[r, ]))
      if (rmax > 0.0) {
        if (abs(1.0 - rmax) > 1e-6) changed <- TRUE
        al <- rmax^(-0.5)
        dr[r] <- dr[r] * al
        A[r, ] <- A[r, ] * al
      }
    }
    # Column scaling via pmax across the p rows (pure C, avoids apply())
    cmax <- abs(A[1L, ])
    if (p >= 2L) {
      for (r in 2L:p) {
        cmax <- pmax(cmax, abs(A[r, ]))
      }
    }
    nz <- cmax > 0.0
    if (any(nz)) {
      if (any(abs(1.0 - cmax[nz]) > 1e-6)) changed <- TRUE
      bt <- rep(1.0, q)
      bt[nz] <- cmax[nz]^(-0.5)
      dc <- dc * bt
      # Multiply each row of A by bt cleanly via sweep-free recycling of t()
      for (r in seq_len(p)) {
        A[r, ] <- A[r, ] * bt
      }
    }
    if (!changed) break
  }
  list(A = A, b = b * dr, c = c_vec * dc, dr = dr, dc = dc)
}

revised_simplex_phase <- function(A, b, c_vec, basis, B_inv, z_B,
                                  feas_tol = 1e-10, opt_tol = 1e-10,
                                  piv_tol = 1e-11, refac_every = 20L,
                                  max_iter = 2500L) {
  p <- nrow(A)
  b_scale <- 1.0 + max(abs(b))
  c_scale <- 1.0 + max(abs(c_vec))
  ft <- feas_tol * b_scale
  ot <- opt_tol * c_scale

  stall <- 0L
  piv_since <- 0L
  total_piv <- 0L

  for (it in seq_len(max_iter)) {
    if (is.null(B_inv) || piv_since >= refac_every) {
      B_inv <- safe_inv(A[, basis, drop = FALSE])
      if (is.null(B_inv)) {
        return(list(ok = FALSE, status = "singular", basis = basis, B_inv = NULL, z_B = z_B, pivots = total_piv))
      }
      z_B <- as.vector(B_inv %*% b)
      piv_since <- 0L
    }

    pi_vec <- as.vector(crossprod(B_inv, c_vec[basis]))
    rc <- c_vec - as.vector(crossprod(A, pi_vec))
    rc[basis] <- Inf

    bland <- (stall >= 12L)
    if (bland) {
      neg_idx <- which(rc < -ot)
      if (length(neg_idx) == 0L) {
        enter <- 0L
      } else {
        enter <- neg_idx[1L]
      }
    } else {
      min_idx <- which.min(rc)
      if (length(min_idx) == 0L || rc[min_idx] >= -ot) {
        enter <- 0L
      } else {
        enter <- min_idx
      }
    }

    if (enter == 0L) {
      if (piv_since > 0L) {
        B_inv <- safe_inv(A[, basis, drop = FALSE])
        if (is.null(B_inv)) {
          return(list(ok = FALSE, status = "singular", basis = basis, B_inv = NULL, z_B = z_B, pivots = total_piv))
        }
        z_B <- as.vector(B_inv %*% b)
        piv_since <- 0L
        next
      }
      return(list(ok = TRUE, status = "optimal", basis = basis, B_inv = B_inv, z_B = z_B, pivots = total_piv))
    }

    d <- as.vector(B_inv %*% A[, enter])
    cand <- which(d > piv_tol)
    if (length(cand) == 0L) {
      if (piv_since > 0L) {
        B_inv <- safe_inv(A[, basis, drop = FALSE])
        if (is.null(B_inv)) {
          return(list(ok = FALSE, status = "singular", basis = basis, B_inv = NULL, z_B = z_B, pivots = total_piv))
        }
        z_B <- as.vector(B_inv %*% b)
        piv_since <- 0L
        next
      }
      return(list(ok = FALSE, status = "unbounded", basis = basis, B_inv = B_inv, z_B = z_B, pivots = total_piv))
    }

    z_cand <- pmax(z_B[cand], 0.0)
    ratios <- z_cand / d[cand]
    if (bland) {
      best_r <- min(ratios)
      tied <- cand[ratios <= best_r + ft]
      if (length(tied) == 0L) tied <- cand[which.min(ratios)]
      leave <- tied[which.min(basis[tied])]
    } else {
      theta_max <- min((z_cand + ft) / d[cand])
      pass2 <- cand[ratios <= theta_max + 1e-15]
      if (length(pass2) == 0L) pass2 <- cand[which.min(ratios)]
      leave <- pass2[which.max(d[pass2])]
    }

    pv <- d[leave]
    step <- max(z_B[leave], 0.0) / pv
    if (step <= ft) {
      stall <- stall + 1L
    } else {
      stall <- 0L
    }

    # Sherman-Morrison rank-1 update: B_new^{-1} = (I + eta e_leave') B_old^{-1}
    eta <- -d / pv
    eta[leave] <- (1.0 / pv) - 1.0
    row_l <- B_inv[leave, ]
    B_inv <- B_inv + tcrossprod(eta, row_l)

    z_B <- z_B - step * d
    tiny_neg <- (z_B < 0.0) & (z_B > -1e-12)
    if (any(tiny_neg)) z_B[tiny_neg] <- 0.0
    z_B[leave] <- step

    basis[leave] <- enter
    piv_since <- piv_since + 1L
    total_piv <- total_piv + 1L
  }

  list(ok = FALSE, status = "iter_limit", basis = basis, B_inv = B_inv, z_B = z_B, pivots = total_piv)
}

solve_lp_once <- function(A, b, c_vec, max_ruiz = 6L,
                          feas_tol = 1e-10, opt_tol = 1e-10,
                          piv_tol = 1e-11, max_iter = 2500L) {
  p <- nrow(A)
  q <- ncol(A)

  # Ensure b >= 0 before equilibration
  neg_b <- b < 0.0
  if (any(neg_b)) {
    b[neg_b] <- -b[neg_b]
    A[neg_b, ] <- -A[neg_b, , drop = FALSE]
  }

  eq <- ruiz_equilibrate(A, b, c_vec, max_ruiz = max_ruiz)
  A_s <- eq$A
  b_s <- eq$b
  c_s <- eq$c
  dc <- eq$dc

  # Detect existing positive unit columns for initial Phase I basis
  basis <- rep(0L, p)
  for (j in seq_len(q)) {
    col_j <- A_s[, j]
    nz <- which(abs(col_j) > 1e-14)
    if (length(nz) == 1L) {
      r <- nz[1L]
      if (basis[r] == 0L && col_j[r] > 0.0 && abs(col_j[r] - 1.0) <= 1e-12) {
        basis[r] <- j
      }
    }
  }

  need_art <- which(basis == 0L)
  n_art <- length(need_art)
  if (n_art > 0L) {
    art_mat <- matrix(0.0, nrow = p, ncol = n_art)
    for (k in seq_len(n_art)) {
      r <- need_art[k]
      art_mat[r, k] <- 1.0
      basis[r] <- q + k
    }
    A_p1 <- cbind(A_s, art_mat)
    c_p1 <- c(rep(0.0, q), rep(1.0, n_art))
    B_inv <- safe_inv(A_p1[, basis, drop = FALSE])
    if (is.null(B_inv)) {
      return(list(status = "singular", obj = NA_real_, z = NULL))
    }
    z_B <- as.vector(B_inv %*% b_s)
    res1 <- revised_simplex_phase(
      A_p1, b_s, c_p1, basis, B_inv, z_B,
      feas_tol = feas_tol, opt_tol = opt_tol, piv_tol = piv_tol,
      max_iter = max_iter
    )
    if (!res1$ok) {
      return(list(status = res1$status, obj = NA_real_, z = NULL))
    }
    basis <- res1$basis
    B_inv <- res1$B_inv
    z_B <- res1$z_B

    art_pos <- which(basis > q)
    w_val <- if (length(art_pos) > 0L) sum(pmax(z_B[art_pos], 0.0)) else 0.0
    if (w_val > feas_tol * (1.0 + max(abs(b_s)))) {
      return(list(status = "infeasible", obj = NA_real_, z = NULL))
    }

    # Drive degenerate basic artificial variables out of the basis (or drop redundant rows)
    if (length(art_pos) > 0L) {
      drop_rows <- integer(0L)
      drop_slots <- integer(0L)
      for (k in art_pos) {
        row_vals <- as.vector(B_inv[k, , drop = FALSE] %*% A_s)
        orig_in_basis <- basis[basis <= q]
        if (length(orig_in_basis) > 0L) {
          row_vals[orig_in_basis] <- 0.0
        }
        best_j <- which.max(abs(row_vals))
        if (length(best_j) == 1L && abs(row_vals[best_j]) > piv_tol) {
          basis[k] <- best_j
          B_inv <- safe_inv(A_p1[, basis, drop = FALSE])
          if (is.null(B_inv)) {
            return(list(status = "singular", obj = NA_real_, z = NULL))
          }
          z_B <- as.vector(B_inv %*% b_s)
        } else {
          # Artificial column basis[k] is a unit vector e_{r_star}; drop row r_star and basis slot k separately.
          art_col <- A_p1[, basis[k]]
          r_star <- which.max(abs(art_col))
          drop_rows <- c(drop_rows, r_star)
          drop_slots <- c(drop_slots, k)
        }
      }
      if (length(drop_rows) > 0L) {
        keep_rows <- setdiff(seq_len(p), drop_rows)
        keep_slots <- setdiff(seq_len(p), drop_slots)
        if (length(keep_rows) == 0L) {
          return(list(status = "optimal", obj = 0.0, z = rep(0.0, q)))
        }
        A_s <- A_s[keep_rows, , drop = FALSE]
        b_s <- b_s[keep_rows]
        basis <- basis[keep_slots]
        p <- nrow(A_s)
        B_inv <- safe_inv(A_s[, basis, drop = FALSE])
        if (is.null(B_inv)) {
          return(list(status = "singular", obj = NA_real_, z = NULL))
        }
        z_B <- as.vector(B_inv %*% b_s)
      }
    }
  } else {
    B_inv <- safe_inv(A_s[, basis, drop = FALSE])
    if (is.null(B_inv)) {
      return(list(status = "singular", obj = NA_real_, z = NULL))
    }
    z_B <- as.vector(B_inv %*% b_s)
  }

  # Phase II on original columns only
  res2 <- revised_simplex_phase(
    A_s, b_s, c_s, basis, B_inv, z_B,
    feas_tol = feas_tol, opt_tol = opt_tol, piv_tol = piv_tol,
    max_iter = max_iter
  )
  if (!res2$ok) {
    return(list(status = res2$status, obj = NA_real_, z = NULL))
  }

  basis2 <- res2$basis
  z_B2 <- pmax(res2$z_B, 0.0)
  resid <- max(abs(as.vector(A_s[, basis2, drop = FALSE] %*% z_B2) - b_s))
  if (!is.finite(resid) || resid > 1e-6 * (1.0 + max(abs(b_s)))) {
    return(list(status = "numerical_error", obj = NA_real_, z = NULL))
  }

  z_full <- rep(0.0, q)
  z_full[basis2] <- z_B2 * dc[basis2]
  obj_val <- sum(c_vec[basis2] * z_full[basis2])
  if (!is.finite(obj_val)) {
    return(list(status = "numerical_error", obj = NA_real_, z = NULL))
  }
  list(status = "optimal", obj = obj_val, z = z_full)
}

solve_lp_revised <- function(A, b, c_vec) {
  # Feature max-scaling is already applied by DEA Stage 1/2 builders, so
  # skipping Ruiz on the fast path halves per-LP overhead with identical accuracy.
  res <- solve_lp_once(
    A, b, c_vec,
    max_ruiz = 0L, feas_tol = 1e-10, opt_tol = 1e-10, piv_tol = 1e-11, max_iter = 2500L
  )
  if (res$status == "optimal" || res$status == "infeasible") {
    return(res)
  }
  # Fallback retry with full Ruiz equilibration and slightly wider iteration cap
  solve_lp_once(
    A, b, c_vec,
    max_ruiz = 12L, feas_tol = 1e-9, opt_tol = 1e-9, piv_tol = 1e-10, max_iter = 5000L
  )
}

# ---------------------------------------------------------------------------
# DEA Stage 1, Stage 2 (exact max-slack), FGL RTS & Banker (1993) RTS F-tests
# ---------------------------------------------------------------------------

col_max_pos <- function(M) {
  k <- ncol(M)
  out <- numeric(k)
  for (j in seq_len(k)) {
    out[j] <- max(max(M[, j]), 1e-300)
  }
  out
}

scale_cols <- function(M, sc) {
  out <- M
  for (j in seq_len(ncol(M))) {
    out[, j] <- M[, j] / sc[j]
  }
  out
}

solve_stage1_scores <- function(X_eval, Y_eval, X_ref, Y_ref, orientation, rts,
                                clamp_self = FALSE) {
  n_eval <- nrow(X_eval)
  n_ref <- nrow(X_ref)
  m <- ncol(X_ref)
  s <- ncol(Y_ref)

  in_scale <- col_max_pos(X_ref)
  out_scale <- col_max_pos(Y_ref)
  Xr <- t(scale_cols(X_ref, in_scale)) # (m x n_ref)
  Yr <- t(scale_cols(Y_ref, out_scale)) # (s x n_ref)
  Xe <- scale_cols(X_eval, in_scale)   # (n_eval x m)
  Ye <- scale_cols(Y_eval, out_scale)  # (n_eval x s)

  has_rts_row <- (rts != "crs")
  has_rts_slack <- (rts == "nirs" || rts == "ndrs")
  p <- m + s + (if (has_rts_row) 1L else 0L)
  q <- n_ref + 1L + m + s + (if (has_rts_slack) 1L else 0L)
  idx_rad <- n_ref + 1L

  A <- matrix(0.0, nrow = p, ncol = q)
  A[seq_len(m), seq_len(n_ref)] <- Xr
  A[(m + 1L):(m + s), seq_len(n_ref)] <- Yr
  # Input slacks +s^- = I_m
  for (r in seq_len(m)) {
    A[r, idx_rad + r] <- 1.0
  }
  # Output slacks -s^+ = -I_s
  for (k in seq_len(s)) {
    A[m + k, idx_rad + m + k] <- -1.0
  }
  if (has_rts_row) {
    A[m + s + 1L, seq_len(n_ref)] <- 1.0
    if (rts == "nirs") {
      A[m + s + 1L, q] <- 1.0
    } else if (rts == "ndrs") {
      A[m + s + 1L, q] <- -1.0
    }
  }

  c_vec <- rep(0.0, q)
  c_vec[idx_rad] <- if (orientation == "input") 1.0 else -1.0

  b <- rep(0.0, p)
  if (has_rts_row) b[m + s + 1L] <- 1.0

  scores <- rep(NA_real_, n_eval)
  for (i in seq_len(n_eval)) {
    if (orientation == "input") {
      A[seq_len(m), idx_rad] <- -Xe[i, ]
      b[seq_len(m)] <- 0.0
      b[(m + 1L):(m + s)] <- Ye[i, ]
    } else {
      A[(m + 1L):(m + s), idx_rad] <- -Ye[i, ]
      b[seq_len(m)] <- Xe[i, ]
      b[(m + 1L):(m + s)] <- 0.0
    }

    res <- solve_lp_revised(A, b, c_vec)
    if (res$status == "optimal" && is.finite(res$obj)) {
      val <- if (orientation == "input") res$obj else -res$obj
      if (val > 0.0) {
        scores[i] <- val
      }
    }
  }

  if (clamp_self) {
    ok <- is.finite(scores)
    if (orientation == "input") {
      scores[ok] <- pmin(scores[ok], 1.0)
    } else {
      scores[ok] <- pmax(scores[ok], 1.0)
    }
  }
  scores
}

capitalize_first <- function(s) {
  paste0(toupper(substr(s, 1L, 1L)), substr(s, 2L, nchar(s)))
}

solve_dea_full <- function(X, Y, dmu_ids, orientation, rts,
                           compute_slacks = TRUE, compute_rts = FALSE,
                           eff_tol = 1e-9, slack_tol = 1e-9, rts_tol = 1e-7) {
  n <- nrow(X)
  m <- ncol(X)
  s <- ncol(Y)

  scores <- solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self = TRUE)
  if (any(!is.finite(scores))) {
    stop(sprintf("Infeasible Stage 1 DEA LP encountered (%s, %s)", orientation, rts))
  }

  if (orientation == "input") {
    shephard <- 1.0 / scores
    delta <- shephard
  } else {
    shephard <- 1.0 / scores
    delta <- scores
  }

  in_scale <- col_max_pos(X)
  out_scale <- col_max_pos(Y)
  in_slacks <- matrix(0.0, nrow = n, ncol = m)
  out_slacks <- matrix(0.0, nrow = n, ncol = s)
  total_slacks <- rep(0.0, n)

  if (compute_slacks) {
    Xs <- scale_cols(X, in_scale)
    Ys <- scale_cols(Y, out_scale)
    obj_scale <- max(max(in_scale), max(out_scale), 1.0)

    has_rts_row <- (rts != "crs")
    has_rts_slack <- (rts == "nirs" || rts == "ndrs")
    p2 <- m + s + (if (has_rts_row) 1L else 0L)
    q2 <- n + m + s + (if (has_rts_slack) 1L else 0L)

    A2 <- matrix(0.0, nrow = p2, ncol = q2)
    A2[seq_len(m), seq_len(n)] <- t(Xs)
    A2[(m + 1L):(m + s), seq_len(n)] <- t(Ys)
    for (r in seq_len(m)) A2[r, n + r] <- 1.0
    for (k in seq_len(s)) A2[m + k, n + m + k] <- -1.0
    if (has_rts_row) {
      A2[m + s + 1L, seq_len(n)] <- 1.0
      if (rts == "nirs") A2[m + s + 1L, q2] <- 1.0
      if (rts == "ndrs") A2[m + s + 1L, q2] <- -1.0
    }

    c2 <- rep(0.0, q2)
    c2[(n + 1L):(n + m)] <- -in_scale / obj_scale
    c2[(n + m + 1L):(n + m + s)] <- -out_scale / obj_scale

    b2 <- rep(0.0, p2)
    if (has_rts_row) b2[m + s + 1L] <- 1.0

    for (i in seq_len(n)) {
      solved <- FALSE
      for (rel_eps in c(0.0, 1e-12, 1e-10)) {
        adj <- if (orientation == "input") scores[i] * (1.0 + rel_eps) else scores[i] * (1.0 - rel_eps)
        if (orientation == "input") {
          b2[seq_len(m)] <- adj * Xs[i, ]
          b2[(m + 1L):(m + s)] <- Ys[i, ]
        } else {
          b2[seq_len(m)] <- Xs[i, ]
          b2[(m + 1L):(m + s)] <- adj * Ys[i, ]
        }
        r2 <- solve_lp_revised(A2, b2, c2)
        if (r2$status == "optimal" && !is.null(r2$z)) {
          si <- pmax(r2$z[(n + 1L):(n + m)], 0.0) * in_scale
          so <- pmax(r2$z[(n + m + 1L):(n + m + s)], 0.0) * out_scale
          in_slacks[i, ] <- si
          out_slacks[i, ] <- so
          total_slacks[i] <- sum(si) + sum(so)
          solved <- TRUE
          break
        }
      }
      if (!solved) {
        stop(sprintf("Stage 2 max-slack LP failed at DMU %d (%s, %s)", i, orientation, rts))
      }
    }
  }

  scaled_slacks <- rowSums(scale_cols(in_slacks, in_scale)) + rowSums(scale_cols(out_slacks, out_scale))
  weakly <- abs(scores - 1.0) <= eff_tol
  strongly <- weakly & (scaled_slacks <= slack_tol)

  scale_eff <- NULL
  rts_labels <- NULL
  if (compute_rts) {
    crs_s <- if (rts == "crs") scores else solve_stage1_scores(X, Y, X, Y, orientation, "crs", clamp_self = TRUE)
    vrs_s <- if (rts == "vrs") scores else solve_stage1_scores(X, Y, X, Y, orientation, "vrs", clamp_self = TRUE)
    nirs_s <- if (rts == "nirs") scores else solve_stage1_scores(X, Y, X, Y, orientation, "nirs", clamp_self = TRUE)
    raw_se <- if (orientation == "input") crs_s / vrs_s else vrs_s / crs_s
    scale_eff <- pmin(pmax(raw_se, 0.0), 1.0)
    rts_labels <- character(n)
    for (i in seq_len(n)) {
      if (abs(scale_eff[i] - 1.0) <= rts_tol) {
        rts_labels[i] <- "Constant"
      } else if (abs(vrs_s[i] - nirs_s[i]) <= rts_tol) {
        rts_labels[i] <- "Decreasing"
      } else {
        rts_labels[i] <- "Increasing"
      }
    }
  }

  dmus_out <- vector("list", n)
  for (i in seq_len(n)) {
    dmus_out[[i]] <- list(
      dmu_index = as.integer(i - 1L),
      dmu_id = dmu_ids[i],
      score = scores[i],
      shephard_distance = shephard[i],
      inefficiency_delta = delta[i],
      is_weakly_efficient = as.logical(weakly[i]),
      is_strongly_efficient = as.logical(strongly[i]),
      total_slack = total_slacks[i],
      input_slacks = json_array(as.numeric(in_slacks[i, ])),
      output_slacks = json_array(as.numeric(out_slacks[i, ])),
      scale_efficiency = if (!is.null(scale_eff)) scale_eff[i] else NULL,
      rts_classification = if (!is.null(rts_labels)) rts_labels[i] else NULL
    )
  }

  list(
    orientation = capitalize_first(orientation),
    rts = capitalize_first(rts),
    n_dmus = as.integer(n),
    mean_score = mean(scores),
    geometric_mean_score = exp(mean(log(scores))),
    n_weakly_efficient = as.integer(sum(weakly)),
    n_strongly_efficient = as.integer(sum(strongly)),
    dmus = json_array(dmus_out)
  )
}

banker_rts_test <- function(X, Y, orientation = "input") {
  n <- nrow(X)
  crs_s <- solve_stage1_scores(X, Y, X, Y, orientation, "crs", clamp_self = TRUE)
  vrs_s <- solve_stage1_scores(X, Y, X, Y, orientation, "vrs", clamp_self = TRUE)
  if (orientation == "input") {
    d_crs <- pmax(1.0 / crs_s - 1.0, 0.0)
    d_vrs <- pmax(1.0 / vrs_s - 1.0, 0.0)
  } else {
    d_crs <- pmax(crs_s - 1.0, 0.0)
    d_vrs <- pmax(vrs_s - 1.0, 0.0)
  }
  num_e <- sum(d_crs)
  den_e <- sum(d_vrs)
  f_exp <- if (den_e > 1e-15) max(num_e / den_e, 1.0) else (if (num_e <= 1e-15) 1.0 else 1e15)
  p_exp <- stats::pf(f_exp, df1 = 2.0 * n, df2 = 2.0 * n, lower.tail = FALSE)

  num_h <- sum(d_crs * d_crs)
  den_h <- sum(d_vrs * d_vrs)
  f_hn <- if (den_h > 1e-15) max(num_h / den_h, 1.0) else (if (num_h <= 1e-15) 1.0 else 1e15)
  p_hn <- stats::pf(f_hn, df1 = n, df2 = n, lower.tail = FALSE)

  list(
    n_dmus = as.integer(n),
    f_stat_exponential = f_exp,
    p_value_exponential = p_exp,
    f_stat_half_normal = f_hn,
    p_value_half_normal = p_hn
  )
}

# ---------------------------------------------------------------------------
# FGNZ (1994) Malmquist TFP Index (2-way & 3-way VRS decomposition)
# ---------------------------------------------------------------------------

solve_malmquist <- function(panel, periods, orientation = "output", decompose_vrs = TRUE) {
  t_count <- length(panel)
  to_bench <- function(sc) {
    if (orientation == "input") sc else (1.0 / sc)
  }

  crs_within <- vector("list", t_count)
  vrs_within <- if (decompose_vrs) vector("list", t_count) else NULL
  for (t in seq_len(t_count)) {
    Xt <- panel[[t]]$x
    Yt <- panel[[t]]$y
    crs_within[[t]] <- to_bench(solve_stage1_scores(Xt, Yt, Xt, Yt, orientation, "crs", clamp_self = TRUE))
    if (decompose_vrs) {
      vrs_within[[t]] <- to_bench(solve_stage1_scores(Xt, Yt, Xt, Yt, orientation, "vrs", clamp_self = TRUE))
    }
  }

  transitions <- vector("list", t_count - 1L)
  all_ec <- numeric(0L)
  all_tc <- numeric(0L)
  all_tfp <- numeric(0L)
  all_pec <- numeric(0L)
  all_sec <- numeric(0L)

  for (t in seq_len(t_count - 1L)) {
    Xt <- panel[[t]]$x
    Yt <- panel[[t]]$y
    ids <- panel[[t]]$ids
    Xt1 <- panel[[t + 1L]]$x
    Yt1 <- panel[[t + 1L]]$y

    d_t_t <- crs_within[[t]]
    d_t1_t1 <- crs_within[[t + 1L]]
    d_t_t1 <- to_bench(solve_stage1_scores(Xt1, Yt1, Xt, Yt, orientation, "crs", clamp_self = FALSE))
    d_t1_t <- to_bench(solve_stage1_scores(Xt, Yt, Xt1, Yt1, orientation, "crs", clamp_self = FALSE))

    n_d <- length(ids)
    dmus_out <- vector("list", n_d)
    p_ec <- numeric(0L)
    p_tc <- numeric(0L)
    p_tfp <- numeric(0L)
    p_pec <- numeric(0L)
    p_sec <- numeric(0L)
    n_feas <- 0L
    n_infeas <- 0L

    for (i in seq_len(n_d)) {
      vt1 <- d_t_t1[i]
      vt <- d_t1_t[i]
      if (is.finite(vt1) && vt1 > 0.0 && is.finite(vt) && vt > 0.0) {
        ec <- d_t1_t1[i] / d_t_t[i]
        tc <- sqrt((vt1 / d_t1_t1[i]) * (d_t_t[i] / vt))
        tfp <- ec * tc
        if (decompose_vrs) {
          pec <- vrs_within[[t + 1L]][i] / vrs_within[[t]][i]
          sec <- ec / pec
          p_pec <- c(p_pec, pec)
          p_sec <- c(p_sec, sec)
          all_pec <- c(all_pec, pec)
          all_sec <- c(all_sec, sec)
        } else {
          pec <- NULL
          sec <- NULL
        }
        p_ec <- c(p_ec, ec)
        p_tc <- c(p_tc, tc)
        p_tfp <- c(p_tfp, tfp)
        all_ec <- c(all_ec, ec)
        all_tc <- c(all_tc, tc)
        all_tfp <- c(all_tfp, tfp)
        n_feas <- n_feas + 1L
        dmus_out[[i]] <- list(
          dmu_index = as.integer(i - 1L),
          dmu_id = ids[i],
          is_feasible = TRUE,
          d_t_t = d_t_t[i],
          d_t1_t1 = d_t1_t1[i],
          d_t_t1 = vt1,
          d_t1_t = vt,
          efficiency_change = ec,
          technical_change = tc,
          tfp_change = tfp,
          pure_efficiency_change = pec,
          scale_efficiency_change = sec
        )
      } else {
        n_infeas <- n_infeas + 1L
        dmus_out[[i]] <- list(
          dmu_index = as.integer(i - 1L),
          dmu_id = ids[i],
          is_feasible = FALSE,
          d_t_t = d_t_t[i],
          d_t1_t1 = d_t1_t1[i],
          d_t_t1 = if (is.finite(vt1)) vt1 else NULL,
          d_t1_t = if (is.finite(vt)) vt else NULL,
          efficiency_change = NULL,
          technical_change = NULL,
          tfp_change = NULL,
          pure_efficiency_change = NULL,
          scale_efficiency_change = NULL
        )
      }
    }

    transitions[[t]] <- list(
      from_period = periods[t],
      to_period = periods[t + 1L],
      n_feasible = as.integer(n_feas),
      n_infeasible = as.integer(n_infeas),
      geom_mean_ec = exp(mean(log(p_ec))),
      geom_mean_tc = exp(mean(log(p_tc))),
      geom_mean_tfp = exp(mean(log(p_tfp))),
      geom_mean_pec = if (decompose_vrs) exp(mean(log(p_pec))) else NULL,
      geom_mean_sec = if (decompose_vrs) exp(mean(log(p_sec))) else NULL,
      dmus = json_array(dmus_out)
    )
  }

  list(
    orientation = capitalize_first(orientation),
    decompose_vrs = as.logical(decompose_vrs),
    overall_geom_mean_ec = exp(mean(log(all_ec))),
    overall_geom_mean_tc = exp(mean(log(all_tc))),
    overall_geom_mean_tfp = exp(mean(log(all_tfp))),
    overall_geom_mean_pec = if (decompose_vrs) exp(mean(log(all_pec))) else NULL,
    overall_geom_mean_sec = if (decompose_vrs) exp(mean(log(all_sec))) else NULL,
    transitions = json_array(transitions)
  )
}

# ---------------------------------------------------------------------------
# Simar & Wilson (1998) Smoothed Homogeneous Bootstrap
# ---------------------------------------------------------------------------

silverman_reflected_bandwidth <- function(scores) {
  reflected <- c(scores, 2.0 - scores)
  sd_val <- stats::sd(reflected)
  qs <- stats::quantile(reflected, probs = c(0.75, 0.25), type = 7, names = FALSE)
  iqr_scaled <- max(qs[1L] - qs[2L], 0.0) / 1.34
  sc <- if (iqr_scaled > 0.0) min(sd_val, iqr_scaled) else sd_val
  0.9 * sc * (length(reflected)^(-0.2))
}

simar_wilson_1998_bootstrap <- function(X, Y, dmu_ids, reps, seed,
                                        alpha = 0.05, orientation = "input",
                                        rts = "vrs") {
  n <- nrow(X)
  orig <- solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self = TRUE)
  h <- silverman_reflected_bandwidth(orig)
  mu_o <- mean(orig)
  pop_var <- mean((orig - mu_o)^2)
  rescale <- if (pop_var > 1e-24 && h > 0.0) sqrt(1.0 + (h * h) / pop_var) else 1.0

  set.seed(seed)
  all_scores <- matrix(NA_real_, nrow = reps, ncol = n)
  for (b in seq_len(reps)) {
    beta_star <- sample(orig, size = n, replace = TRUE)
    beta_bar <- mean(beta_star)
    if (pop_var <= 1e-24 || h <= 0.0) {
      s_star <- beta_star
    } else {
      s_star <- beta_star
      for (j in seq_len(n)) {
        accepted <- beta_star[j]
        for (attempt in seq_len(1000L)) {
          raw <- beta_star[j] + h * stats::rnorm(1L)
          if (orientation == "input") {
            tilde <- if (raw <= 1.0) raw else (2.0 - raw)
            cand <- beta_bar + (tilde - beta_bar) / rescale
            if (cand > 1e-8 && cand <= 1.0 + 1e-12) {
              accepted <- min(cand, 1.0)
              break
            }
          } else {
            tilde <- if (raw >= 1.0) raw else (2.0 - raw)
            cand <- beta_bar + (tilde - beta_bar) / rescale
            if (cand >= 1.0 - 1e-12 && is.finite(cand)) {
              accepted <- max(cand, 1.0)
              break
            }
          }
        }
        s_star[j] <- accepted
      }
    }
    ratio <- orig / s_star
    if (orientation == "input") {
      Xb <- X * ratio
      Yb <- Y
    } else {
      Xb <- X
      Yb <- Y * ratio
    }
    all_scores[b, ] <- solve_stage1_scores(X, Y, Xb, Yb, orientation, rts, clamp_self = FALSE)
  }

  p_lo <- 0.5 * alpha
  p_hi <- 1.0 - p_lo
  dmus_out <- vector("list", n)
  bc_arr <- numeric(n)
  bias_arr <- numeric(n)
  for (i in seq_len(n)) {
    col <- all_scores[, i]
    col <- col[is.finite(col)]
    o <- orig[i]
    mean_star <- mean(col)
    bias <- mean_star - o
    bc <- 2.0 * o - mean_star
    var_b <- stats::var(col)
    se_b <- sqrt(var_b)
    qs <- stats::quantile(col, probs = c(p_lo, p_hi), type = 7, names = FALSE)
    bc_arr[i] <- bc
    bias_arr[i] <- bias
    dmus_out[[i]] <- list(
      dmu_index = as.integer(i - 1L),
      dmu_id = dmu_ids[i],
      original_score = o,
      bias = bias,
      bias_corrected_score = bc,
      bootstrap_std_err = se_b,
      ci_lower = 2.0 * o - qs[2L],
      ci_upper = 2.0 * o - qs[1L],
      bias_correction_recommended = isTRUE(var_b < (bias * bias) / 3.0),
      valid_replications = as.integer(length(col))
    )
  }

  list(
    orientation = capitalize_first(orientation),
    rts = capitalize_first(rts),
    bandwidth_used = h,
    replications = as.integer(reps),
    alpha = alpha,
    seed = as.integer(seed),
    mean_original_score = mean(orig),
    mean_bias_corrected_score = mean(bc_arr),
    mean_bias = mean(bias_arr),
    dmus = json_array(dmus_out)
  )
}

# ---------------------------------------------------------------------------
# Tail-Stable Left-Truncated Normal MLE (Laplace CF + QR Damped Newton + HC1)
# ---------------------------------------------------------------------------

laplace_tail_cf_r <- function(x, start_k) {
  f <- x
  c_val <- x
  d_val <- 0.0
  for (m in seq_len(500L)) {
    a_m <- as.numeric(start_k + m)
    d_val <- 1.0 / (x + a_m * d_val)
    c_val <- x + a_m / c_val
    delta <- c_val * d_val
    f <- f * delta
    if (abs(delta - 1.0) <= 1e-15) break
  }
  as.numeric(start_k) / f
}

trunc_normal_obj_grad_hess <- function(theta, y, Z, c_val = 1.0) {
  k <- ncol(Z)
  m <- nrow(Z)
  beta <- theta[seq_len(k)]
  eta <- theta[k + 1L]
  if (!is.finite(eta) || eta > 50.0 || eta < -50.0) {
    return(list(nll = 1e30, ng = rep(0.0, k + 1L), nH = diag(k + 1L)))
  }
  sigma <- exp(eta)
  inv_s <- 1.0 / sigma
  inv_s2 <- inv_s * inv_s
  half_ln_2pi <- 0.5 * log(2.0 * pi)

  zb <- as.vector(Z %*% beta)
  a <- (zb - c_val) * inv_s
  e <- (y - zb) * inv_s

  ll_vec <- numeric(m)
  g_b_coef <- numeric(m)
  g_e_vec <- numeric(m)
  h_bb_w <- numeric(m)
  h_be_coef <- numeric(m)
  h_ee_vec <- numeric(m)

  hi <- a >= -5.0
  if (any(hi)) {
    ah <- a[hi]
    eh <- e[hi]
    lp <- stats::pnorm(ah, log.p = TRUE)
    lpdf <- -half_ln_2pi - 0.5 * ah * ah
    lam <- exp(lpdf - lp)
    kap <- lam * (ah + lam)
    omk <- pmax(1.0 - kap, 0.0)
    ll_vec[hi] <- -half_ln_2pi - eta - 0.5 * eh * eh - lp
    g_b_coef[hi] <- (eh - lam) * inv_s
    g_e_vec[hi] <- eh * eh - 1.0 + ah * lam
    h_bb_w[hi] <- omk * inv_s2
    h_be_coef[hi] <- -(2.0 * eh - lam + ah * kap) * inv_s
    h_ee_vec[hi] <- -2.0 * eh * eh - ah * lam + ah * ah * kap
  }

  for (idx in which(!hi)) {
    x <- -a[idx]
    d <- (y[idx] - c_val) * inv_s
    h1 <- laplace_tail_cf_r(x, 1L)
    h2 <- laplace_tail_cf_r(x, 2L)
    h3 <- laplace_tail_cf_r(x, 3L)
    omk <- max(h1 * (h2 - h1), 0.0)
    t_cf <- max(h1 * h2 * (h3 - h1), 0.0)
    ll_vec[idx] <- -eta - 0.5 * d * d - d * x + log(x + h1)
    g_b_coef[idx] <- (d - h1) * inv_s
    g_e_vec[idx] <- d * d + 2.0 * d * x - 1.0 - x * h1
    h_bb_w[idx] <- omk * inv_s2
    h_be_coef[idx] <- -(2.0 * d - t_cf) * inv_s
    h_ee_vec[idx] <- -2.0 * d * d - 4.0 * d * x + x * t_cf
  }

  ll <- sum(ll_vec)
  g_b <- as.vector(crossprod(Z, g_b_coef))
  g_e <- sum(g_e_vec)
  grad <- c(g_b, g_e)

  H <- matrix(0.0, nrow = k + 1L, ncol = k + 1L)
  H[seq_len(k), seq_len(k)] <- -crossprod(Z, Z * h_bb_w)
  h_be <- as.vector(crossprod(Z, h_be_coef))
  H[seq_len(k), k + 1L] <- h_be
  H[k + 1L, seq_len(k)] <- h_be
  H[k + 1L, k + 1L] <- sum(h_ee_vec)

  list(nll = -ll, ng = -grad, nH = -H)
}

fit_left_truncated_normal_mle <- function(y, Z, c_val = 1.0,
                                          init_beta = NULL, init_sigma = NULL,
                                          compute_inference = TRUE) {
  m <- nrow(Z)
  k <- ncol(Z)
  qr_z <- qr(Z)
  Q <- qr.Q(qr_z)
  R_mat <- qr.R(qr_z)

  if (is.null(init_beta) || is.null(init_sigma)) {
    gamma0 <- as.vector(crossprod(Q, y))
    resid <- y - as.vector(Q %*% gamma0)
    sigma0 <- max(sqrt(sum(resid * resid) / as.numeric(m - k)), 1e-3)
  } else {
    gamma0 <- as.vector(R_mat %*% as.numeric(init_beta))
    sigma0 <- max(as.numeric(init_sigma), 1e-6)
  }

  theta <- c(gamma0, log(sigma0))
  grad_tol <- 1e-10
  step_tol <- 1e-11
  nll <- Inf
  nit <- 0L
  converged_q <- FALSE

  for (it in seq_len(200L)) {
    nit <- it
    og <- trunc_normal_obj_grad_hess(theta, y, Q, c_val)
    nll <- og$nll
    ng_q <- og$ng
    nH_q <- og$nH
    gn_q <- max(abs(ng_q))
    if (gn_q <= grad_tol) {
      converged_q <- TRUE
      break
    }

    dp <- tryCatch(-solve(nH_q, ng_q), error = function(e) NULL)
    if (is.null(dp) || any(!is.finite(dp)) || sum(ng_q * dp) >= 0.0) {
      max_diag <- max(abs(diag(nH_q)))
      mu <- 1e-6 * max(max_diag, 1.0)
      dp <- NULL
      for (lm_it in seq_len(24L)) {
        cand_dp <- tryCatch(-solve(nH_q + mu * diag(k + 1L), ng_q), error = function(e) NULL)
        if (!is.null(cand_dp) && all(is.finite(cand_dp)) && sum(ng_q * cand_dp) < 0.0) {
          dp <- cand_dp
          break
        }
        mu <- mu * 10.0
      }
      if (is.null(dp)) {
        gnorm2 <- sqrt(sum(ng_q * ng_q))
        if (gnorm2 <= 0.0 || !is.finite(gnorm2)) break
        dp <- -ng_q / gnorm2
      }
    }

    dir_deriv <- sum(ng_q * dp)
    alpha <- 1.0
    if (abs(dp[k + 1L]) > 3.0) {
      alpha <- min(1.0, 3.0 / abs(dp[k + 1L]))
    }

    accepted <- FALSE
    theta_new <- theta
    for (ls_it in seq_len(45L)) {
      cand <- theta + alpha * dp
      cand[k + 1L] <- min(max(cand[k + 1L], -20.0), 20.0)
      og_c <- trunc_normal_obj_grad_hess(cand, y, Q, c_val)
      if (is.finite(og_c$nll) && og_c$nll <= nll + 1e-4 * alpha * dir_deriv) {
        theta_new <- cand
        accepted <- TRUE
        break
      }
      if (abs(alpha - 1.0) < 1e-15 && is.finite(og_c$nll) &&
          og_c$nll <= nll + 1e-12 * (1.0 + abs(nll)) &&
          max(abs(og_c$ng)) < gn_q) {
        theta_new <- cand
        accepted <- TRUE
        break
      }
      alpha <- alpha * 0.5
    }

    if (!accepted) {
      if (gn_q <= grad_tol * 1e3) converged_q <- TRUE
      break
    }

    step_inf <- max(abs(theta_new - theta))
    theta <- theta_new
    og_n <- trunc_normal_obj_grad_hess(theta, y, Q, c_val)
    nll <- og_n$nll
    gn_q <- max(abs(og_n$ng))
    if (gn_q <= grad_tol && step_inf <= step_tol) {
      converged_q <- TRUE
      break
    }
    if (step_inf <= 1e-14 && gn_q <= 1e-7 * (1.0 + min(abs(nll), 1e3))) {
      converged_q <- TRUE
      break
    }
  }

  # Fallback to stats::optim(BFGS) only if damped Newton did not converge
  if (!converged_q) {
    opt <- stats::optim(
      par = theta,
      fn = function(th) trunc_normal_obj_grad_hess(th, y, Q, c_val)$nll,
      gr = function(th) trunc_normal_obj_grad_hess(th, y, Q, c_val)$ng,
      method = "BFGS",
      control = list(reltol = 1e-14, maxit = 300L)
    )
    if (is.finite(opt$value) && opt$value < nll && all(is.finite(opt$par))) {
      theta <- opt$par
      nit <- nit + as.integer(opt$counts[["function"]])
    }
  }

  gamma_hat <- theta[seq_len(k)]
  beta_hat <- as.vector(solve(R_mat, gamma_hat))
  sigma_hat <- exp(theta[k + 1L])
  og_z <- trunc_normal_obj_grad_hess(c(beta_hat, theta[k + 1L]), y, Z, c_val)
  ll <- -og_z$nll
  grad_norm_z <- max(abs(og_z$ng))
  grad_norm_q <- max(abs(trunc_normal_obj_grad_hess(theta, y, Q, c_val)$ng))

  out <- list(
    n_obs = as.integer(m),
    dof = as.integer(m - k - 1L),
    converged = isTRUE(converged_q || grad_norm_q <= 1e-7 || grad_norm_z <= 1e-7),
    iterations = as.integer(nit),
    grad_norm = grad_norm_z,
    grad_norm_qr = grad_norm_q,
    log_likelihood = ll,
    beta = json_array(as.numeric(beta_hat)),
    sigma = sigma_hat
  )
  if (!compute_inference) {
    return(out)
  }

  # Observed information & HC1 sandwich in well-conditioned Q-coordinates mapped via T^{-1} C_Q T^{-T}
  inv_s <- 1.0 / sigma_hat
  inv_s2 <- inv_s * inv_s
  og_q <- trunc_normal_obj_grad_hess(theta, y, Q, c_val)
  info_q <- matrix(0.0, nrow = k + 1L, ncol = k + 1L)
  info_q[seq_len(k), seq_len(k)] <- og_q$nH[seq_len(k), seq_len(k)]
  info_q[seq_len(k), k + 1L] <- og_q$nH[seq_len(k), k + 1L] * inv_s
  info_q[k + 1L, seq_len(k)] <- info_q[seq_len(k), k + 1L]
  info_q[k + 1L, k + 1L] <- (og_q$nH[k + 1L, k + 1L] - og_q$ng[k + 1L]) * inv_s2
  cov_q <- solve(info_q)

  from_qr_cov <- function(cq) {
    m_mat <- cq
    m_mat[seq_len(k), ] <- solve(R_mat, cq[seq_len(k), , drop = FALSE])
    cz <- m_mat
    cz[, seq_len(k)] <- t(solve(R_mat, t(m_mat[, seq_len(k), drop = FALSE])))
    0.5 * (cz + t(cz))
  }

  cov_mat <- from_qr_cov(cov_q)
  se_beta <- sqrt(pmax(diag(cov_mat[seq_len(k), seq_len(k), drop = FALSE]), 0.0))
  se_sigma <- sqrt(max(cov_mat[k + 1L, k + 1L], 0.0))
  z_beta <- beta_hat / se_beta
  p_beta <- 2.0 * stats::pnorm(-abs(z_beta))

  # Tail-stable observation scores in Q-coordinates for HC1 sandwich
  zb <- as.vector(Q %*% gamma_hat)
  a <- (zb - c_val) * inv_s
  e <- (y - zb) * inv_s
  g_b_coef <- numeric(m)
  g_s_obs <- numeric(m)
  hi <- a >= -5.0
  if (any(hi)) {
    ah <- a[hi]
    eh <- e[hi]
    lam <- exp(-0.5 * log(2.0 * pi) - 0.5 * ah * ah - stats::pnorm(ah, log.p = TRUE))
    g_b_coef[hi] <- (eh - lam) * inv_s
    g_s_obs[hi] <- (eh * eh - 1.0 + ah * lam) * inv_s
  }
  for (idx in which(!hi)) {
    x <- -a[idx]
    d <- (y[idx] - c_val) * inv_s
    h1 <- laplace_tail_cf_r(x, 1L)
    g_b_coef[idx] <- (d - h1) * inv_s
    g_s_obs[idx] <- (d * d + 2.0 * d * x - 1.0 - x * h1) * inv_s
  }
  scores_q <- cbind(Q * g_b_coef, g_s_obs)
  hc1_scale <- as.numeric(m) / as.numeric(m - k - 1L)
  sandwich <- from_qr_cov(hc1_scale * (cov_q %*% crossprod(scores_q) %*% cov_q))
  rse_beta <- sqrt(pmax(diag(sandwich[seq_len(k), seq_len(k), drop = FALSE]), 0.0))
  rse_sigma <- sqrt(max(sandwich[k + 1L, k + 1L], 0.0))
  rz_beta <- beta_hat / rse_beta
  rp_beta <- 2.0 * stats::pnorm(-abs(rz_beta))

  n_params <- k + 1L
  aic <- -2.0 * ll + 2.0 * n_params
  bic <- -2.0 * ll + n_params * log(m)

  lr_stat <- NULL
  lr_p <- NULL
  ones_v <- rep(1.0, m)
  spans_int <- max(abs(ones_v - as.vector(Q %*% crossprod(Q, ones_v)))) <= 1e-10
  if (k > 1L && spans_int) {
    null_fit <- fit_left_truncated_normal_mle(
      y, matrix(1.0, nrow = m, ncol = 1L), c_val = c_val, compute_inference = FALSE
    )
    lr_stat <- max(2.0 * (ll - null_fit$log_likelihood), 0.0)
    lr_p <- stats::pchisq(lr_stat, df = as.numeric(k - 1L), lower.tail = FALSE)
  }

  out$aic <- aic
  out$bic <- bic
  out$lr_statistic <- lr_stat
  out$lr_p_value <- lr_p
  out$std_errors_beta <- json_array(as.numeric(se_beta))
  out$std_error_sigma <- se_sigma
  out$z_stats_beta <- json_array(as.numeric(z_beta))
  out$p_values_beta <- json_array(as.numeric(p_beta))
  out$robust_std_errors_beta <- json_array(as.numeric(rse_beta))
  out$robust_std_error_sigma <- rse_sigma
  out$robust_z_stats_beta <- json_array(as.numeric(rz_beta))
  out$robust_p_values_beta <- json_array(as.numeric(rp_beta))
  out
}

# ---------------------------------------------------------------------------
# Robert (1995) Exact Left-Truncated Normal Sampler & SW07 Algorithms #1 & #2
# ---------------------------------------------------------------------------

sample_left_trunc_normal <- function(mu, sigma, c_val = 1.0) {
  n <- length(mu)
  t_vec <- (c_val - mu) / sigma
  out <- numeric(n)

  neg_idx <- which(t_vec <= 0.0)
  for (i in neg_idx) {
    ti <- t_vec[i]
    repeat {
      z <- stats::rnorm(1L)
      if (z >= ti) {
        out[i] <- max(mu[i] + sigma * z, c_val)
        break
      }
    }
  }

  pos_idx <- which(t_vec > 0.0)
  for (i in pos_idx) {
    ti <- t_vec[i]
    alpha <- 0.5 * (ti + sqrt(ti * ti + 4.0))
    repeat {
      u1 <- stats::runif(1L)
      u2 <- stats::runif(1L)
      z <- ti - log(max(1.0 - u1, 1e-300)) / alpha
      diff_za <- z - alpha
      if (u2 <= exp(-0.5 * diff_za * diff_za)) {
        out[i] <- max(mu[i] + sigma * z, c_val)
        break
      }
    }
  }
  out
}

summarize_param_boot <- function(name, estimate, draws, alpha = 0.05) {
  mean_d <- mean(draws)
  bias <- mean_d - estimate
  se <- stats::sd(draws)
  p_lo <- 0.5 * alpha
  p_hi <- 1.0 - p_lo
  qs <- stats::quantile(draws, probs = c(p_lo, p_hi), type = 7, names = FALSE)
  reflected <- 2.0 * estimate - draws
  n_le <- sum(reflected <= 0.0)
  n_ge <- sum(reflected >= 0.0)
  p_val <- min(2.0 * (min(n_le, n_ge) + 1.0) / (length(draws) + 1.0), 1.0)
  list(
    name = name,
    estimate = as.numeric(estimate),
    bootstrap_mean = mean_d,
    bootstrap_bias = bias,
    bootstrap_std_err = se,
    ci_lower = 2.0 * estimate - qs[2L],
    ci_upper = 2.0 * estimate - qs[1L],
    quantile_lower = qs[1L],
    quantile_upper = qs[2L],
    p_value_two_sided = p_val
  )
}

parametric_trunc_bootstrap <- function(Z, beta_hat, sigma_hat, reps, seed) {
  k <- ncol(Z)
  mu <- as.vector(Z %*% beta_hat)
  set.seed(seed)
  b_draws <- matrix(NA_real_, nrow = reps, ncol = k)
  s_draws <- rep(NA_real_, reps)
  n_ok <- 0L
  for (b in seq_len(reps)) {
    y_star <- sample_left_trunc_normal(mu, sigma_hat, c_val = 1.0)
    fit <- fit_left_truncated_normal_mle(
      y_star, Z, c_val = 1.0, init_beta = beta_hat, init_sigma = sigma_hat,
      compute_inference = FALSE
    )
    if (isTRUE(fit$converged) && is.finite(fit$sigma)) {
      n_ok <- n_ok + 1L
      b_draws[n_ok, ] <- as.numeric(unclass(fit$beta))
      s_draws[n_ok] <- fit$sigma
    }
  }
  list(
    betas = b_draws[seq_len(n_ok), , drop = FALSE],
    sigmas = s_draws[seq_len(n_ok)]
  )
}

simar_wilson_2007_algorithm1 <- function(X, Y, Z, cov_names, reps, seed,
                                         alpha = 0.05, orientation = "input",
                                         rts = "vrs") {
  scores <- solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self = TRUE)
  deltas <- if (orientation == "input") (1.0 / scores) else scores
  interior <- which(deltas > 1.0 + 1e-9)
  y_int <- deltas[interior]
  Z_int <- Z[interior, , drop = FALSE]
  mle <- fit_left_truncated_normal_mle(y_int, Z_int, c_val = 1.0, compute_inference = TRUE)
  beta_hat <- as.numeric(unclass(mle$beta))
  sigma_hat <- mle$sigma
  pb <- parametric_trunc_bootstrap(Z_int, beta_hat, sigma_hat, reps, seed)
  coefs <- lapply(seq_len(ncol(Z)), function(j) {
    summarize_param_boot(cov_names[j], beta_hat[j], pb$betas[, j], alpha)
  })
  sig_inf <- summarize_param_boot("sigma", sigma_hat, pb$sigmas, alpha)
  list(
    n_total = as.integer(nrow(X)),
    n_interior = as.integer(length(interior)),
    valid_replications = as.integer(length(pb$sigmas)),
    log_likelihood = mle$log_likelihood,
    coefficients = json_array(coefs),
    sigma = sig_inf
  )
}

simar_wilson_2007_algorithm2 <- function(X, Y, Z, cov_names, l1_reps, l2_reps, seed,
                                         alpha = 0.05, orientation = "input",
                                         rts = "vrs") {
  n <- nrow(X)
  scores <- solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self = TRUE)
  orig_delta <- if (orientation == "input") (1.0 / scores) else scores
  interior <- which(orig_delta > 1.0 + 1e-9)
  s1_mle <- fit_left_truncated_normal_mle(
    orig_delta[interior], Z[interior, , drop = FALSE], c_val = 1.0, compute_inference = TRUE
  )
  beta_s1 <- as.numeric(unclass(s1_mle$beta))
  sigma_s1 <- s1_mle$sigma
  mu_all <- as.vector(Z %*% beta_s1)

  set.seed(seed)
  l1_deltas <- matrix(NA_real_, nrow = l1_reps, ncol = n)
  for (b in seq_len(l1_reps)) {
    d_star <- sample_left_trunc_normal(mu_all, sigma_s1, c_val = 1.0)
    if (orientation == "input") {
      Xb <- X * (d_star / orig_delta)
      Yb <- Y
    } else {
      Xb <- X
      Yb <- Y * (orig_delta / d_star)
    }
    sc_b <- solve_stage1_scores(X, Y, Xb, Yb, orientation, rts, clamp_self = FALSE)
    l1_deltas[b, ] <- if (orientation == "input") (1.0 / sc_b) else sc_b
  }

  bc_delta <- rep(NA_real_, n)
  for (i in seq_len(n)) {
    vals <- l1_deltas[, i]
    vals <- vals[is.finite(vals)]
    if (length(vals) > 0L) {
      bc_delta[i] <- 2.0 * orig_delta[i] - mean(vals)
    }
  }

  s2_idx <- which(is.finite(bc_delta) & bc_delta > 1.0 + 1e-12)
  s2_mle <- fit_left_truncated_normal_mle(
    bc_delta[s2_idx], Z[s2_idx, , drop = FALSE], c_val = 1.0,
    init_beta = beta_s1, init_sigma = sigma_s1, compute_inference = TRUE
  )
  beta_s2 <- as.numeric(unclass(s2_mle$beta))
  sigma_s2 <- s2_mle$sigma
  pb <- parametric_trunc_bootstrap(Z[s2_idx, , drop = FALSE], beta_s2, sigma_s2, l2_reps, seed + 1000L)
  coefs <- lapply(seq_len(ncol(Z)), function(j) {
    summarize_param_boot(cov_names[j], beta_s2[j], pb$betas[, j], alpha)
  })
  sig_inf <- summarize_param_boot("sigma", sigma_s2, pb$sigmas, alpha)
  list(
    n_total = as.integer(n),
    n_stage1_interior = as.integer(length(interior)),
    n_stage2_used = as.integer(length(s2_idx)),
    l1_replications = as.integer(l1_reps),
    l2_valid_replications = as.integer(length(pb$sigmas)),
    stage1_log_likelihood = s1_mle$log_likelihood,
    stage2_log_likelihood = s2_mle$log_likelihood,
    stage2_mle = s2_mle,
    bias_corrected_delta = json_array(as.numeric(bc_delta)),
    coefficients = json_array(coefs),
    sigma = sig_inf
  )
}

# ---------------------------------------------------------------------------
# Parity & Scale Benchmark Drivers
# ---------------------------------------------------------------------------

run_parity_suite <- function(data, reps, l1_reps, l2_reps, seed) {
  X <- data$x
  Y <- data$y
  Z <- data$z
  ids <- data$ids
  cov_names <- data$cov_names
  t0 <- proc.time()[["elapsed"]]

  t <- proc.time()[["elapsed"]]
  ccr_in <- solve_dea_full(X, Y, ids, "input", "crs", compute_slacks = TRUE, compute_rts = FALSE)
  ccr_in_ms <- elapsed_ms_since(t)

  t <- proc.time()[["elapsed"]]
  ccr_out <- solve_dea_full(X, Y, ids, "output", "crs", compute_slacks = TRUE, compute_rts = FALSE)
  ccr_out_ms <- elapsed_ms_since(t)

  t <- proc.time()[["elapsed"]]
  bcc_in <- solve_dea_full(X, Y, ids, "input", "vrs", compute_slacks = TRUE, compute_rts = TRUE)
  bcc_in_ms <- elapsed_ms_since(t)

  t <- proc.time()[["elapsed"]]
  bcc_out <- solve_dea_full(X, Y, ids, "output", "vrs", compute_slacks = TRUE, compute_rts = TRUE)
  bcc_out_ms <- elapsed_ms_since(t)

  t <- proc.time()[["elapsed"]]
  b_rts <- banker_rts_test(X, Y, "input")
  banker_rts_ms <- elapsed_ms_since(t)

  malm_out <- NULL
  malm_in <- NULL
  malm_ms <- 0.0
  if (!is.null(data$panel)) {
    t <- proc.time()[["elapsed"]]
    malm_out <- solve_malmquist(data$panel, data$periods, "output", decompose_vrs = TRUE)
    malm_in <- solve_malmquist(data$panel, data$periods, "input", decompose_vrs = TRUE)
    malm_ms <- elapsed_ms_since(t)
  }

  t <- proc.time()[["elapsed"]]
  sw98 <- simar_wilson_1998_bootstrap(
    X, Y, ids, reps = reps, seed = seed, alpha = 0.05,
    orientation = "input", rts = "vrs"
  )
  sw98_ms <- elapsed_ms_since(t)

  t <- proc.time()[["elapsed"]]
  deltas <- vapply(unclass(bcc_in$dmus), function(d) d$inefficiency_delta, numeric(1L))
  interior <- which(deltas > 1.0 + 1e-9)
  trunc_mle <- fit_left_truncated_normal_mle(
    deltas[interior], Z[interior, , drop = FALSE], c_val = 1.0, compute_inference = TRUE
  )
  sw07_a1 <- simar_wilson_2007_algorithm1(
    X, Y, Z, cov_names, reps = l2_reps, seed = seed + 1L
  )
  sw07_a2 <- simar_wilson_2007_algorithm2(
    X, Y, Z, cov_names, l1_reps = l1_reps, l2_reps = l2_reps, seed = seed + 2L
  )
  sw07_ms <- elapsed_ms_since(t)

  elapsed_ms <- elapsed_ms_since(t0)
  list(
    n_dmus = as.integer(length(ids)),
    n_inputs = as.integer(ncol(X)),
    n_outputs = as.integer(ncol(Y)),
    n_periods = as.integer(length(data$periods)),
    seed = as.integer(seed),
    deterministic_rng = FALSE,
    elapsed_ms = elapsed_ms,
    stage_ms = list(
      ccr_input_ms = ccr_in_ms,
      ccr_output_ms = ccr_out_ms,
      bcc_input_ms = bcc_in_ms,
      bcc_output_ms = bcc_out_ms,
      banker_rts_ms = banker_rts_ms,
      malmquist_both_ms = malm_ms,
      bootstrap_sw98_ms = sw98_ms,
      truncreg_sw07_ms = sw07_ms
    ),
    ccr_input = ccr_in,
    ccr_output = ccr_out,
    bcc_input = bcc_in,
    bcc_output = bcc_out,
    banker_rts_test = b_rts,
    malmquist_output = malm_out,
    malmquist_input = malm_in,
    bootstrap_sw98_vrs_input = sw98,
    trunc_reg_mle = trunc_mle,
    sw07_algorithm1 = sw07_a1,
    sw07_algorithm2 = sw07_a2
  )
}

run_scale_bench <- function(data, runs, boot_reps, l1_reps, l2_reps, seed,
                            t_global_start, max_total_s) {
  X <- data$x
  Y <- data$y
  Z <- data$z
  ids <- data$ids
  cov_names <- data$cov_names

  det_totals <- numeric(0L)
  ccr_list <- numeric(0L)
  bcc_list <- numeric(0L)
  banker_list <- numeric(0L)
  malm_list <- numeric(0L)
  last_ccr <- NULL
  last_bcc <- NULL
  last_malm <- NULL

  for (r in seq_len(runs)) {
    if (r > 1L) {
      # Cap to 1 run if a single run exceeded 15s or repeating risks > max_total_s
      if (det_totals[1L] > 15000.0) break
      if (elapsed_s_since(t_global_start) + det_totals[1L] / 1000.0 > max_total_s - 5.0) break
    }
    t_all <- proc.time()[["elapsed"]]

    t <- proc.time()[["elapsed"]]
    last_ccr <- solve_dea_full(X, Y, ids, "input", "crs", compute_slacks = TRUE, compute_rts = FALSE)
    ccr_ms <- elapsed_ms_since(t)

    t <- proc.time()[["elapsed"]]
    last_bcc <- solve_dea_full(X, Y, ids, "input", "vrs", compute_slacks = TRUE, compute_rts = TRUE)
    bcc_ms <- elapsed_ms_since(t)

    t <- proc.time()[["elapsed"]]
    invisible(banker_rts_test(X, Y, "input"))
    banker_ms <- elapsed_ms_since(t)

    t <- proc.time()[["elapsed"]]
    last_malm <- solve_malmquist(data$panel, data$periods, "output", decompose_vrs = TRUE)
    malm_ms <- elapsed_ms_since(t)

    det_totals <- c(det_totals, elapsed_ms_since(t_all))
    ccr_list <- c(ccr_list, ccr_ms)
    bcc_list <- c(bcc_list, bcc_ms)
    banker_list <- c(banker_list, banker_ms)
    malm_list <- c(malm_list, malm_ms)
  }

  # Optional SW98 & SW07 on scale.csv only if total runtime budget comfortably allows
  sw98_ms <- NULL
  sw98_reps_done <- 0L
  sw98_bw <- NULL
  sw98_mean_bc <- NULL
  sw98_mean_bias <- NULL
  proj_b1000_ms <- NULL
  if (boot_reps > 0L && elapsed_s_since(t_global_start) < max_total_s - 10.0) {
    t <- proc.time()[["elapsed"]]
    last_sw98 <- simar_wilson_1998_bootstrap(
      X, Y, ids, reps = boot_reps, seed = seed, alpha = 0.05,
      orientation = "input", rts = "vrs"
    )
    sw98_ms <- elapsed_ms_since(t)
    sw98_reps_done <- as.integer(boot_reps)
    sw98_bw <- last_sw98$bandwidth_used
    sw98_mean_bc <- last_sw98$mean_bias_corrected_score
    sw98_mean_bias <- last_sw98$mean_bias
    proj_b1000_ms <- (sw98_ms / as.numeric(boot_reps)) * 1000.0
  }

  sw07_ms <- NULL
  sw07_ll <- NULL
  sw07_coefs <- NULL
  sw07_l1_done <- 0L
  sw07_l2_done <- 0L
  if (l1_reps > 0L && l2_reps > 0L && elapsed_s_since(t_global_start) < max_total_s - 8.0) {
    t <- proc.time()[["elapsed"]]
    last_sw07 <- simar_wilson_2007_algorithm2(
      X, Y, Z, cov_names, l1_reps = l1_reps, l2_reps = l2_reps, seed = seed + 1L
    )
    sw07_ms <- elapsed_ms_since(t)
    sw07_l1_done <- as.integer(l1_reps)
    sw07_l2_done <- as.integer(l2_reps)
    sw07_ll <- last_sw07$stage2_log_likelihood
    sw07_coefs <- last_sw07$coefficients
  }

  list(
    n_dmus = as.integer(length(ids)),
    runs = as.integer(length(det_totals)),
    scale_runs_ms = json_array(as.numeric(det_totals)),
    scale_ms_median = stats::median(det_totals),
    stage_median_ms = list(
      ccr_ms = stats::median(ccr_list),
      bcc_ms = stats::median(bcc_list),
      banker_rts_ms = stats::median(banker_list),
      malmquist_ms = stats::median(malm_list),
      bootstrap_sw98_ms = sw98_ms,
      truncreg_sw07_ms = sw07_ms
    ),
    bootstrap_reps_measured = sw98_reps_done,
    bootstrap_projected_b1000_ms = proj_b1000_ms,
    sw07_l1_measured = sw07_l1_done,
    sw07_l2_measured = sw07_l2_done,
    estimates = list(
      ccr_mean_score = last_ccr$mean_score,
      ccr_n_strongly_efficient = last_ccr$n_strongly_efficient,
      bcc_mean_score = last_bcc$mean_score,
      bcc_n_strongly_efficient = last_bcc$n_strongly_efficient,
      malmquist_geom_mean_tfp = last_malm$overall_geom_mean_tfp,
      malmquist_geom_mean_ec = last_malm$overall_geom_mean_ec,
      malmquist_geom_mean_tc = last_malm$overall_geom_mean_tc,
      sw98_bandwidth = sw98_bw,
      sw98_mean_bias_corrected_score = sw98_mean_bc,
      sw98_mean_bias = sw98_mean_bias,
      sw07_stage2_log_likelihood = sw07_ll,
      sw07_coefficients = sw07_coefs
    )
  )
}

# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

main <- function() {
  t_global_start <- proc.time()[["elapsed"]]
  repo_root <- get_repo_root()
  cfg <- parse_cli_args(repo_root)

  parity_data <- load_panel_csv(cfg$parity_csv)
  parity_res <- run_parity_suite(
    parity_data,
    reps = cfg$parity_reps,
    l1_reps = cfg$parity_l1,
    l2_reps = cfg$parity_l2,
    seed = cfg$seed
  )

  scale_res <- NULL
  if (cfg$run_scale && file.exists(cfg$scale_csv)) {
    scale_data <- load_panel_csv(cfg$scale_csv)
    scale_res <- run_scale_bench(
      scale_data,
      runs = cfg$scale_runs,
      boot_reps = cfg$scale_reps,
      l1_reps = cfg$scale_l1,
      l2_reps = cfg$scale_l2,
      seed = cfg$seed,
      t_global_start = t_global_start,
      max_total_s = cfg$max_total_s
    )
  }

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    solver = "pure R base two-phase revised simplex (Ruiz/Sherman-Morrison/Harris/Bland) + QR damped Newton truncated MLE",
    parity_metrics = parity_res,
    parity_ms = parity_res$elapsed_ms,
    scale_ms_median = if (!is.null(scale_res)) scale_res$scale_ms_median else NULL,
    scale_runs_ms = if (!is.null(scale_res)) scale_res$scale_runs_ms else json_array(numeric(0L)),
    scale_n = if (!is.null(scale_res)) scale_res$n_dmus else 0L,
    scale_stage_median_ms = if (!is.null(scale_res)) scale_res$stage_median_ms else NULL,
    scale_estimates = if (!is.null(scale_res)) scale_res$estimates else NULL,
    scale_bootstrap_reps_measured = if (!is.null(scale_res)) scale_res$bootstrap_reps_measured else 0L,
    scale_sw07_l1_measured = if (!is.null(scale_res)) scale_res$sw07_l1_measured else 0L,
    scale_sw07_l2_measured = if (!is.null(scale_res)) scale_res$sw07_l2_measured else 0L
  )

  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  json_text <- paste0(to_json(payload), "\n")
  writeLines(json_text, con = cfg$output, sep = "", useBytes = TRUE)

  summary <- list(
    output = cfg$output,
    r_version = R.version.string,
    parity_ms = parity_res$elapsed_ms,
    parity_stage_ms = parity_res$stage_ms,
    scale_n = payload$scale_n,
    scale_runs = if (!is.null(scale_res)) scale_res$runs else 0L,
    scale_ms_median = payload$scale_ms_median,
    scale_stage_median_ms = payload$scale_stage_median_ms,
    total_elapsed_s = elapsed_s_since(t_global_start)
  )
  cat(to_json(summary), "\n", sep = "")
}

main()
