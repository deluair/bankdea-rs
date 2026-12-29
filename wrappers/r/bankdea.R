# Zero-extra-crate R wrapper for the compiled `bankdea` Rust CLI binary.
#
# Uses `data.table::fwrite` for fast, exact-precision CSV marshaling and returns
# tidy base-R `list` / `data.frame` objects. Parses JSON via `jsonlite` when
# available and falls back automatically to a built-in pure base-R RFC-8259
# JSON parser (zero extra CRAN dependencies beyond `data.table`).
#
# Usage:
#   source("wrappers/r/bankdea.R")
#   res  <- bankdea_dea(df, inputs = c("x1", "x2"), outputs = c("y1", "y2"), scale_rts = TRUE)
#   malm <- bankdea_malmquist(panel_df, inputs = c("x1", "x2"), outputs = c("y1", "y2"),
#                             id_col = "bank_id", period_col = "year")
#   boot <- bankdea_bootstrap(df, inputs = c("x1", "x2"), outputs = c("y1", "y2"), reps = 1000L)
#   reg  <- bankdea_truncreg(df, inputs = c("x1", "x2"), outputs = c("y1", "y2"),
#                            covariates = c("z1", "z2"), algorithm = 2L, l1 = 100L, l2 = 1000L)
#   est  <- bankdea_estimate("benchmarks/data/parity.csv", reps = 200L, l1 = 50L, l2 = 200L)
#   # Or unified entry point:
#   res  <- bankdea(df, inputs = c("x1", "x2"), outputs = c("y1", "y2"), mode = "dea")

.bankdea_env <- new.env(parent = emptyenv())
.bankdea_env$script_dir <- tryCatch({
  ofile <- NULL
  for (i in rev(seq_len(sys.nframe()))) {
    cand <- sys.frame(i)$ofile
    if (!is.null(cand) && nzchar(cand)) {
      ofile <- cand
      break
    }
  }
  if (is.null(ofile)) {
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      ofile <- sub("^--file=", "", file_arg[1L])
    }
  }
  if (!is.null(ofile) && nzchar(ofile)) {
    dirname(normalizePath(ofile, mustWork = FALSE))
  } else {
    NULL
  }
}, error = function(e) NULL)

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.bankdea_exe_names <- function() {
  if (.Platform$OS.type == "windows") {
    c("bankdea.exe", "bankdea-cli.exe", "bankdea", "bankdea-cli")
  } else {
    c("bankdea", "bankdea-cli")
  }
}

.bankdea_is_executable <- function(path) {
  if (is.null(path) || !nzchar(path) || !file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  file.access(path, mode = 1L) == 0L
}

#' Locate the compiled `bankdea` Rust CLI binary.
#'
#' @param binary Optional explicit path to the `bankdea` executable.
#' @return Normalized path to the executable.
bankdea_find_binary <- function(binary = NULL) {
  if (!is.null(binary)) {
    p <- normalizePath(path.expand(binary), mustWork = FALSE)
    if (.bankdea_is_executable(p)) {
      return(p)
    }
    stop(sprintf("Explicit bankdea binary is not executable: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("BANKDEA_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- normalizePath(path.expand(env_bin), mustWork = FALSE)
    if (.bankdea_is_executable(p)) {
      return(p)
    }
    stop(sprintf("BANKDEA_BIN points to a non-executable path: %s", p), call. = FALSE)
  }

  names_vec <- .bankdea_exe_names()
  candidates <- character(0L)

  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    ct <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(ct, prof, names_vec))
    }
  }

  roots <- getwd()
  sdir <- .bankdea_env$script_dir
  if (!is.null(sdir) && nzchar(sdir)) {
    repo_root <- normalizePath(file.path(sdir, "..", ".."), mustWork = FALSE)
    fleet_root <- normalizePath(file.path(repo_root, "..", ".."), mustWork = FALSE)
    roots <- unique(c(repo_root, roots, fleet_root))
  }
  for (rt in roots) {
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(rt, "target", prof, names_vec))
    }
  }

  for (cand in unique(candidates)) {
    p <- normalizePath(cand, mustWork = FALSE)
    if (.bankdea_is_executable(p)) {
      return(p)
    }
  }

  for (nm in names_vec) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .bankdea_is_executable(found)) {
      return(normalizePath(found, mustWork = FALSE))
    }
  }

  stop(
    paste0(
      "Compiled 'bankdea' Rust binary not found. Build it with `cargo build --release` ",
      "in bankdea-rs, add it to PATH, or set BANKDEA_BIN=/path/to/bankdea."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R RFC-8259 JSON parser (zero external CRAN deps)
# ---------------------------------------------------------------------------

.bankdea_json_unescape <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && (i + 5L) <= n) {
        hex <- paste0(chars[(i + 2L):(i + 5L)], collapse = "")
        out[k] <- intToUtf8(strtoi(hex, 16L))
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste0(out[seq_len(k)], collapse = "")
}

.bankdea_json_parse_value <- function(st) {
  if (st$pos > st$n) {
    stop("Unexpected end of JSON input", call. = FALSE)
  }
  tok <- st$tokens[st$pos]
  if (tok == "{") {
    return(.bankdea_json_parse_object(st))
  }
  if (tok == "[") {
    return(.bankdea_json_parse_array(st))
  }
  if (startsWith(tok, "\"")) {
    st$pos <- st$pos + 1L
    return(.bankdea_json_unescape(tok))
  }
  if (tok == "true") {
    st$pos <- st$pos + 1L
    return(TRUE)
  }
  if (tok == "false") {
    st$pos <- st$pos + 1L
    return(FALSE)
  }
  if (tok == "null") {
    st$pos <- st$pos + 1L
    return(NULL)
  }
  st$pos <- st$pos + 1L
  val <- suppressWarnings(as.numeric(tok))
  if (is.na(val)) {
    stop(sprintf("Invalid JSON token: %s", tok), call. = FALSE)
  }
  val
}

.bankdea_json_parse_array <- function(st) {
  st$pos <- st$pos + 1L
  if (st$pos <= st$n && st$tokens[st$pos] == "]") {
    st$pos <- st$pos + 1L
    return(list())
  }
  cap <- 16L
  buf <- vector("list", cap)
  k <- 0L
  repeat {
    val <- .bankdea_json_parse_value(st)
    k <- k + 1L
    if (k > cap) {
      cap <- cap * 2L
      length(buf) <- cap
    }
    # Single-bracket assignment preserves NULL elements without shrinking list.
    buf[k] <- list(val)
    if (st$pos > st$n) {
      stop("Unterminated JSON array", call. = FALSE)
    }
    sep <- st$tokens[st$pos]
    if (sep == ",") {
      st$pos <- st$pos + 1L
    } else if (sep == "]") {
      st$pos <- st$pos + 1L
      break
    } else {
      stop(sprintf("Expected ',' or ']' in JSON array, got '%s'", sep), call. = FALSE)
    }
  }
  length(buf) <- k
  buf
}

.bankdea_json_parse_object <- function(st) {
  st$pos <- st$pos + 1L
  if (st$pos <= st$n && st$tokens[st$pos] == "}") {
    st$pos <- st$pos + 1L
    return(stats::setNames(list(), character(0L)))
  }
  cap <- 16L
  keys <- character(cap)
  vals <- vector("list", cap)
  k <- 0L
  repeat {
    if (st$pos > st$n || !startsWith(st$tokens[st$pos], "\"")) {
      stop("Expected string key in JSON object", call. = FALSE)
    }
    key <- .bankdea_json_unescape(st$tokens[st$pos])
    st$pos <- st$pos + 1L
    if (st$pos > st$n || st$tokens[st$pos] != ":") {
      stop(sprintf("Expected ':' after JSON key '%s'", key), call. = FALSE)
    }
    st$pos <- st$pos + 1L
    val <- .bankdea_json_parse_value(st)
    k <- k + 1L
    if (k > cap) {
      cap <- cap * 2L
      length(keys) <- cap
      length(vals) <- cap
    }
    keys[k] <- key
    vals[k] <- list(val)
    if (st$pos > st$n) {
      stop("Unterminated JSON object", call. = FALSE)
    }
    sep <- st$tokens[st$pos]
    if (sep == ",") {
      st$pos <- st$pos + 1L
    } else if (sep == "}") {
      st$pos <- st$pos + 1L
      break
    } else {
      stop(sprintf("Expected ',' or '}' in JSON object, got '%s'", sep), call. = FALSE)
    }
  }
  length(keys) <- k
  length(vals) <- k
  names(vals) <- keys
  vals
}

.bankdea_parse_json_file <- function(json_path) {
  raw_text <- paste(readLines(json_path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(raw_text, simplifyVector = FALSE))
  }
  pat <- paste0(
    "\"(?:\\\\.|[^\"\\\\])*\"",
    "|-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?",
    "|true|false|null|[\\{\\}\\[\\]:,]"
  )
  m <- gregexpr(pat, raw_text, perl = TRUE)
  tokens <- regmatches(raw_text, m)[[1L]]
  if (length(tokens) == 0L) {
    stop("Empty JSON output from bankdea binary", call. = FALSE)
  }
  st <- new.env(parent = emptyenv())
  st$tokens <- tokens
  st$pos <- 1L
  st$n <- length(tokens)
  res <- .bankdea_json_parse_value(st)
  if (st$pos <= st$n) {
    stop(sprintf("Trailing JSON token '%s' at position %d", st$tokens[st$pos], st$pos), call. = FALSE)
  }
  res
}

# ---------------------------------------------------------------------------
# Marshaling & execution helpers
# ---------------------------------------------------------------------------

.bankdea_extract_df <- function(data, cols, numeric_cols, nonnegative_cols) {
  if (!is.data.frame(data)) {
    stop("`data` must be a data.frame or data.table", call. = FALSE)
  }
  missing_cols <- setdiff(cols, names(data))
  if (length(missing_cols) > 0L) {
    stop(
      sprintf("Missing column(s) in `data`: %s", paste(missing_cols, collapse = ", ")),
      call. = FALSE
    )
  }
  df <- as.data.frame(data)[, cols, drop = FALSE]
  if (nrow(df) == 0L) {
    stop("`data` has zero rows", call. = FALSE)
  }
  for (col in numeric_cols) {
    vec <- as.numeric(df[[col]])
    if (any(!is.finite(vec))) {
      stop(sprintf("Column '%s' contains NA, NaN, or non-finite values", col), call. = FALSE)
    }
    if (col %in% nonnegative_cols && any(vec < 0.0)) {
      stop(sprintf("Column '%s' contains negative values (DEA inputs/outputs must be >= 0)", col), call. = FALSE)
    }
    df[[col]] <- vec
  }
  df
}

.bankdea_write_csv <- function(df, csv_path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(
      df,
      file = csv_path,
      sep = ",",
      eol = "\n",
      quote = "auto",
      row.names = FALSE,
      col.names = TRUE
    )
  } else {
    # Exact-precision base-R fallback when data.table is not installed.
    quote_cols <- which(!vapply(df, is.numeric, logical(1L)))
    out_df <- df
    for (nm in names(out_df)) {
      if (is.numeric(out_df[[nm]]) && !is.integer(out_df[[nm]])) {
        out_df[[nm]] <- sprintf("%.17g", out_df[[nm]])
      }
    }
    utils::write.csv(
      out_df,
      file = csv_path,
      row.names = FALSE,
      quote = quote_cols
    )
  }
}

.bankdea_exec <- function(binary, cli_args, json_path) {
  bin_path <- bankdea_find_binary(binary)
  err_path <- tempfile("bankdea_err_", fileext = ".log")
  on.exit(unlink(err_path), add = TRUE)

  status <- system2(
    bin_path,
    args = c(cli_args, "--output", shQuote(json_path)),
    stdout = FALSE,
    stderr = err_path
  )
  if (!identical(status, 0L) || !file.exists(json_path)) {
    err_msg <- if (file.exists(err_path)) {
      paste(readLines(err_path, warn = FALSE), collapse = "\n")
    } else {
      "(no stderr captured)"
    }
    stop(
      sprintf("bankdea exited with status %s: %s", as.character(status), err_msg),
      call. = FALSE
    )
  }
  .bankdea_parse_json_file(json_path)
}

.bankdea_num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.bankdea_chr_or_na <- function(x) {
  if (is.null(x)) NA_character_ else as.character(x)
}

.bankdea_parse_dea <- function(payload, input_names, output_names) {
  dmus <- payload$dmus
  n <- length(dmus)
  has_se <- any(vapply(dmus, function(d) !is.null(d$scale_efficiency), logical(1L)))
  has_rts <- any(vapply(dmus, function(d) !is.null(d$rts_classification), logical(1L)))

  scores_df <- data.frame(
    dmu_index = vapply(dmus, function(d) as.integer(d$dmu_index) + 1L, integer(1L)),
    dmu_id = vapply(dmus, function(d) as.character(d$dmu_id), character(1L)),
    score = vapply(dmus, function(d) as.numeric(d$score), numeric(1L)),
    shephard_distance = vapply(dmus, function(d) as.numeric(d$shephard_distance), numeric(1L)),
    inefficiency_delta = vapply(dmus, function(d) as.numeric(d$inefficiency_delta), numeric(1L)),
    is_weakly_efficient = vapply(dmus, function(d) isTRUE(d$is_weakly_efficient), logical(1L)),
    is_strongly_efficient = vapply(dmus, function(d) isTRUE(d$is_strongly_efficient), logical(1L)),
    total_slack = vapply(dmus, function(d) as.numeric(d$total_slack), numeric(1L)),
    rts_intercept = vapply(dmus, function(d) as.numeric(d$rts_intercept), numeric(1L)),
    stringsAsFactors = FALSE
  )
  if (has_se) {
    scores_df$scale_efficiency <- vapply(
      dmus, function(d) .bankdea_num_or_na(d$scale_efficiency), numeric(1L)
    )
  }
  if (has_rts) {
    scores_df$rts_classification <- vapply(
      dmus, function(d) .bankdea_chr_or_na(d$rts_classification), character(1L)
    )
  }

  build_mat_df <- function(field, col_names) {
    m <- length(col_names)
    mat <- matrix(NA_real_, nrow = n, ncol = m)
    for (i in seq_len(n)) {
      vals <- unlist(dmus[[i]][[field]], use.names = FALSE)
      if (length(vals) == m) {
        mat[i, ] <- as.numeric(vals)
      }
    }
    df <- as.data.frame(mat, stringsAsFactors = FALSE)
    names(df) <- col_names
    cbind(data.frame(dmu_id = scores_df$dmu_id, stringsAsFactors = FALSE), df)
  }

  peer_rows <- lapply(dmus, function(d) {
    ps <- d$peers
    if (length(ps) == 0L) {
      return(NULL)
    }
    data.frame(
      dmu_index = rep.int(as.integer(d$dmu_index) + 1L, length(ps)),
      dmu_id = rep.int(as.character(d$dmu_id), length(ps)),
      peer_index = vapply(ps, function(p) as.integer(p$dmu_index) + 1L, integer(1L)),
      peer_id = vapply(ps, function(p) as.character(p$dmu_id), character(1L)),
      weight = vapply(ps, function(p) as.numeric(p$weight), numeric(1L)),
      stringsAsFactors = FALSE
    )
  })
  peer_rows <- Filter(Negate(is.null), peer_rows)
  peers_df <- if (length(peer_rows) > 0L) {
    do.call(rbind, peer_rows)
  } else {
    data.frame(
      dmu_index = integer(0L),
      dmu_id = character(0L),
      peer_index = integer(0L),
      peer_id = character(0L),
      weight = numeric(0L),
      stringsAsFactors = FALSE
    )
  }
  rownames(peers_df) <- NULL

  structure(
    list(
      scores = scores_df,
      input_slacks = build_mat_df("input_slacks", input_names),
      output_slacks = build_mat_df("output_slacks", output_names),
      input_multipliers = build_mat_df("input_multipliers", input_names),
      output_multipliers = build_mat_df("output_multipliers", output_names),
      peers = peers_df,
      summary = list(
        orientation = as.character(payload$orientation),
        rts = as.character(payload$rts),
        n_dmus = as.integer(n),
        mean_score = as.numeric(payload$mean_score),
        geometric_mean_score = as.numeric(payload$geometric_mean_score),
        n_weakly_efficient = as.integer(payload$n_weakly_efficient),
        n_strongly_efficient = as.integer(payload$n_strongly_efficient)
      ),
      raw = payload
    ),
    class = "bankdea_dea"
  )
}

.bankdea_parse_malmquist <- function(payload) {
  trs <- payload$transitions
  trans_df <- data.frame(
    from_period = vapply(trs, function(tr) as.character(tr$from_period), character(1L)),
    to_period = vapply(trs, function(tr) as.character(tr$to_period), character(1L)),
    n_feasible = vapply(trs, function(tr) as.integer(tr$n_feasible), integer(1L)),
    n_infeasible = vapply(trs, function(tr) as.integer(tr$n_infeasible), integer(1L)),
    geom_mean_ec = vapply(trs, function(tr) as.numeric(tr$geom_mean_ec), numeric(1L)),
    geom_mean_tc = vapply(trs, function(tr) as.numeric(tr$geom_mean_tc), numeric(1L)),
    geom_mean_tfp = vapply(trs, function(tr) as.numeric(tr$geom_mean_tfp), numeric(1L)),
    geom_mean_pec = vapply(trs, function(tr) .bankdea_num_or_na(tr$geom_mean_pec), numeric(1L)),
    geom_mean_sec = vapply(trs, function(tr) .bankdea_num_or_na(tr$geom_mean_sec), numeric(1L)),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      transitions = trans_df,
      summary = list(
        orientation = as.character(payload$orientation),
        decompose_vrs = isTRUE(payload$decompose_vrs),
        overall_geom_mean_ec = as.numeric(payload$overall_geom_mean_ec),
        overall_geom_mean_tc = as.numeric(payload$overall_geom_mean_tc),
        overall_geom_mean_tfp = as.numeric(payload$overall_geom_mean_tfp),
        overall_geom_mean_pec = .bankdea_num_or_na(payload$overall_geom_mean_pec),
        overall_geom_mean_sec = .bankdea_num_or_na(payload$overall_geom_mean_sec)
      ),
      raw = payload
    ),
    class = "bankdea_malmquist"
  )
}

.bankdea_parse_bootstrap <- function(payload, dmu_ids = NULL) {
  bc <- if (!is.null(payload$bias_corrected_scores)) {
    vapply(payload$bias_corrected_scores, as.numeric, numeric(1L))
  } else if (!is.null(payload$dmus)) {
    vapply(payload$dmus, function(d) as.numeric(d$bias_corrected_score), numeric(1L))
  } else {
    numeric(0L)
  }
  n <- length(bc)
  ids <- if (!is.null(dmu_ids) && length(dmu_ids) == n) {
    as.character(dmu_ids)
  } else {
    sprintf("DMU_%d", seq_len(n))
  }
  scores_df <- data.frame(
    dmu_index = seq_len(n),
    dmu_id = ids,
    bias_corrected_score = bc,
    stringsAsFactors = FALSE
  )

  structure(
    list(
      scores = scores_df,
      summary = list(
        orientation = as.character(payload$orientation),
        rts = as.character(payload$rts),
        bandwidth_used = as.numeric(payload$bandwidth_used),
        replications = as.integer(payload$replications),
        alpha = as.numeric(payload$alpha),
        seed = as.numeric(payload$seed),
        mean_original_score = as.numeric(payload$mean_original_score),
        mean_bias_corrected_score = as.numeric(payload$mean_bias_corrected_score),
        mean_bias = as.numeric(payload$mean_bias)
      ),
      raw = payload
    ),
    class = "bankdea_bootstrap"
  )
}

.bankdea_coef_df <- function(items) {
  data.frame(
    term = vapply(items, function(c) as.character(c$name), character(1L)),
    estimate = vapply(items, function(c) as.numeric(c$estimate), numeric(1L)),
    bootstrap_mean = vapply(items, function(c) as.numeric(c$bootstrap_mean), numeric(1L)),
    bootstrap_bias = vapply(items, function(c) as.numeric(c$bootstrap_bias), numeric(1L)),
    bootstrap_std_err = vapply(items, function(c) as.numeric(c$bootstrap_std_err), numeric(1L)),
    ci_lower = vapply(items, function(c) as.numeric(c$ci_lower), numeric(1L)),
    ci_upper = vapply(items, function(c) as.numeric(c$ci_upper), numeric(1L)),
    quantile_lower = vapply(items, function(c) as.numeric(c$quantile_lower), numeric(1L)),
    quantile_upper = vapply(items, function(c) as.numeric(c$quantile_upper), numeric(1L)),
    p_value_two_sided = vapply(items, function(c) as.numeric(c$p_value_two_sided), numeric(1L)),
    stringsAsFactors = FALSE
  )
}

.bankdea_parse_truncreg <- function(payload) {
  alg <- as.integer(payload$algorithm)
  coefs_df <- .bankdea_coef_df(payload$coefficients)
  sigma_df <- .bankdea_coef_df(list(payload$sigma))
  summary_list <- if (alg == 1L) {
    list(
      algorithm = 1L,
      n_total = as.integer(payload$n_total),
      n_interior = as.integer(payload$n_interior),
      n_stage2_used = NA_integer_,
      l1_replications = NA_integer_,
      valid_replications = as.integer(payload$valid_replications),
      log_likelihood = as.numeric(payload$log_likelihood)
    )
  } else {
    list(
      algorithm = 2L,
      n_total = if (!is.null(payload$n_total)) as.integer(payload$n_total) else as.integer(payload$n_stage2_used),
      n_interior = as.integer(payload$n_stage1_interior),
      n_stage2_used = as.integer(payload$n_stage2_used),
      l1_replications = as.integer(payload$l1_replications),
      valid_replications = as.integer(payload$l2_valid_replications),
      log_likelihood = as.numeric(payload$stage2_log_likelihood)
    )
  }

  structure(
    list(
      coefficients = coefs_df,
      sigma = sigma_df,
      summary = summary_list,
      raw = payload
    ),
    class = "bankdea_truncreg"
  )
}

# ---------------------------------------------------------------------------
# Public R API
# ---------------------------------------------------------------------------

#' Return `bankdea info` capability metadata as an R list.
bankdea_info <- function(binary = NULL) {
  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)
  .bankdea_exec(binary, c("info"), file.path(tmp_dir, "info.json"))
}

#' Solve exact two-stage CCR/BCC/NIRS/NDRS DEA via `bankdea-cli`.
bankdea_dea <- function(
  data,
  inputs,
  outputs,
  id_col = NULL,
  orientation = c("input", "output"),
  rts = c("vrs", "crs", "nirs", "ndrs"),
  compute_slacks = TRUE,
  scale_rts = FALSE,
  threads = 0L,
  binary = NULL
) {
  orientation <- match.arg(orientation)
  rts <- match.arg(rts)

  in_cols <- as.character(inputs)
  out_cols <- as.character(outputs)
  needed <- unique(c(if (!is.null(id_col)) id_col, in_cols, out_cols))
  df <- .bankdea_extract_df(data, needed, c(in_cols, out_cols), c(in_cols, out_cols))

  id_vec <- if (!is.null(id_col)) as.character(df[[id_col]]) else sprintf("DMU_%d", seq_len(nrow(df)))
  x_safe <- sprintf("__x_%d", seq_along(in_cols))
  y_safe <- sprintf("__y_%d", seq_along(out_cols))

  out_df <- data.frame(`__dmu_id` = id_vec, check.names = FALSE, stringsAsFactors = FALSE)
  for (j in seq_along(in_cols)) out_df[[x_safe[j]]] <- df[[in_cols[j]]]
  for (j in seq_along(out_cols)) out_df[[y_safe[j]]] <- df[[out_cols[j]]]

  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "dea_input.csv")
  json_path <- file.path(tmp_dir, "dea_output.json")
  .bankdea_write_csv(out_df, csv_path)

  cli_args <- c(
    "dea",
    "--input", shQuote(csv_path),
    "--id-col", shQuote("__dmu_id"),
    "--inputs", shQuote(paste(x_safe, collapse = ",")),
    "--outputs", shQuote(paste(y_safe, collapse = ",")),
    "--orientation", shQuote(orientation),
    "--rts", shQuote(rts),
    "--threads", as.character(as.integer(threads))
  )
  if (!isTRUE(compute_slacks)) cli_args <- c(cli_args, "--no-slacks")
  if (isTRUE(scale_rts)) cli_args <- c(cli_args, "--scale-rts")

  payload <- .bankdea_exec(binary, cli_args, json_path)
  .bankdea_parse_dea(payload, in_cols, out_cols)
}

#' Compute Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP indices via `bankdea-cli`.
bankdea_malmquist <- function(
  data,
  inputs,
  outputs,
  id_col,
  period_col,
  orientation = c("output", "input"),
  decompose_vrs = TRUE,
  threads = 0L,
  binary = NULL
) {
  orientation <- match.arg(orientation)
  in_cols <- as.character(inputs)
  out_cols <- as.character(outputs)
  needed <- unique(c(id_col, period_col, in_cols, out_cols))
  df <- .bankdea_extract_df(data, needed, c(in_cols, out_cols), c(in_cols, out_cols))

  x_safe <- sprintf("__x_%d", seq_along(in_cols))
  y_safe <- sprintf("__y_%d", seq_along(out_cols))

  out_df <- data.frame(
    `__dmu_id` = as.character(df[[id_col]]),
    `__period` = as.character(df[[period_col]]),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  for (j in seq_along(in_cols)) out_df[[x_safe[j]]] <- df[[in_cols[j]]]
  for (j in seq_along(out_cols)) out_df[[y_safe[j]]] <- df[[out_cols[j]]]

  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "malmquist_input.csv")
  json_path <- file.path(tmp_dir, "malmquist_output.json")
  .bankdea_write_csv(out_df, csv_path)

  cli_args <- c(
    "malmquist",
    "--input", shQuote(csv_path),
    "--id-col", shQuote("__dmu_id"),
    "--period-col", shQuote("__period"),
    "--inputs", shQuote(paste(x_safe, collapse = ",")),
    "--outputs", shQuote(paste(y_safe, collapse = ",")),
    "--orientation", shQuote(orientation),
    "--threads", as.character(as.integer(threads))
  )
  if (!isTRUE(decompose_vrs)) cli_args <- c(cli_args, "--no-vrs-decomp")

  payload <- .bankdea_exec(binary, cli_args, json_path)
  .bankdea_parse_malmquist(payload)
}

#' Run Simar & Wilson (1998) smoothed homogeneous bootstrap via `bankdea-cli`.
bankdea_bootstrap <- function(
  data,
  inputs,
  outputs,
  id_col = NULL,
  orientation = c("input", "output"),
  rts = c("vrs", "crs", "nirs", "ndrs"),
  reps = 1000L,
  bandwidth = "ref",
  alpha = 0.05,
  seed = 20260101L,
  threads = 0L,
  binary = NULL
) {
  orientation <- match.arg(orientation)
  rts <- match.arg(rts)
  in_cols <- as.character(inputs)
  out_cols <- as.character(outputs)
  needed <- unique(c(if (!is.null(id_col)) id_col, in_cols, out_cols))
  df <- .bankdea_extract_df(data, needed, c(in_cols, out_cols), c(in_cols, out_cols))

  id_vec <- if (!is.null(id_col)) as.character(df[[id_col]]) else sprintf("DMU_%d", seq_len(nrow(df)))
  x_safe <- sprintf("__x_%d", seq_along(in_cols))
  y_safe <- sprintf("__y_%d", seq_along(out_cols))

  out_df <- data.frame(`__dmu_id` = id_vec, check.names = FALSE, stringsAsFactors = FALSE)
  for (j in seq_along(in_cols)) out_df[[x_safe[j]]] <- df[[in_cols[j]]]
  for (j in seq_along(out_cols)) out_df[[y_safe[j]]] <- df[[out_cols[j]]]

  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "bootstrap_input.csv")
  json_path <- file.path(tmp_dir, "bootstrap_output.json")
  .bankdea_write_csv(out_df, csv_path)

  cli_args <- c(
    "bootstrap",
    "--input", shQuote(csv_path),
    "--id-col", shQuote("__dmu_id"),
    "--inputs", shQuote(paste(x_safe, collapse = ",")),
    "--outputs", shQuote(paste(y_safe, collapse = ",")),
    "--orientation", shQuote(orientation),
    "--rts", shQuote(rts),
    "--reps", as.character(as.integer(reps)),
    "--bandwidth", shQuote(as.character(bandwidth)),
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--seed", sprintf("%.0f", as.numeric(seed)),
    "--threads", as.character(as.integer(threads))
  )

  payload <- .bankdea_exec(binary, cli_args, json_path)
  .bankdea_parse_bootstrap(payload, dmu_ids = id_vec)
}

#' Run Simar & Wilson (2007) Algorithm #1 or #2 truncated regression via `bankdea-cli`.
bankdea_truncreg <- function(
  data,
  inputs,
  outputs,
  covariates,
  id_col = NULL,
  include_intercept = TRUE,
  orientation = c("input", "output"),
  rts = c("vrs", "crs", "nirs", "ndrs"),
  algorithm = 2L,
  reps = 2000L,
  l1 = 100L,
  l2 = 2000L,
  alpha = 0.05,
  seed = 20260101L,
  threads = 0L,
  binary = NULL
) {
  orientation <- match.arg(orientation)
  rts <- match.arg(rts)
  alg <- as.integer(algorithm)
  if (!(alg %in% c(1L, 2L))) {
    stop("`algorithm` must be 1 or 2", call. = FALSE)
  }

  in_cols <- as.character(inputs)
  out_cols <- as.character(outputs)
  cov_cols <- as.character(covariates)
  needed <- unique(c(if (!is.null(id_col)) id_col, in_cols, out_cols, cov_cols))
  df <- .bankdea_extract_df(data, needed, c(in_cols, out_cols, cov_cols), c(in_cols, out_cols))

  id_vec <- if (!is.null(id_col)) as.character(df[[id_col]]) else sprintf("DMU_%d", seq_len(nrow(df)))
  x_safe <- sprintf("__x_%d", seq_along(in_cols))
  y_safe <- sprintf("__y_%d", seq_along(out_cols))
  z_safe <- sprintf("__z_%d", seq_along(cov_cols))

  out_df <- data.frame(`__dmu_id` = id_vec, check.names = FALSE, stringsAsFactors = FALSE)
  for (j in seq_along(in_cols)) out_df[[x_safe[j]]] <- df[[in_cols[j]]]
  for (j in seq_along(out_cols)) out_df[[y_safe[j]]] <- df[[out_cols[j]]]
  for (j in seq_along(cov_cols)) out_df[[z_safe[j]]] <- df[[cov_cols[j]]]

  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  csv_path <- file.path(tmp_dir, "truncreg_input.csv")
  json_path <- file.path(tmp_dir, "truncreg_output.json")
  .bankdea_write_csv(out_df, csv_path)

  cli_args <- c(
    "truncreg",
    "--input", shQuote(csv_path),
    "--id-col", shQuote("__dmu_id"),
    "--inputs", shQuote(paste(x_safe, collapse = ",")),
    "--outputs", shQuote(paste(y_safe, collapse = ",")),
    "--covariates", shQuote(paste(z_safe, collapse = ",")),
    "--orientation", shQuote(orientation),
    "--rts", shQuote(rts),
    "--algorithm", as.character(alg),
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--seed", sprintf("%.0f", as.numeric(seed)),
    "--threads", as.character(as.integer(threads))
  )
  if (!isTRUE(include_intercept)) cli_args <- c(cli_args, "--no-intercept")
  if (alg == 1L) {
    cli_args <- c(cli_args, "--reps", as.character(as.integer(reps)))
  } else {
    cli_args <- c(cli_args, "--l1", as.character(as.integer(l1)), "--l2", as.character(as.integer(l2)))
  }

  payload <- .bankdea_exec(binary, cli_args, json_path)
  res <- .bankdea_parse_truncreg(payload)

  # Map sanitized covariate column names back to user-supplied column names.
  idx <- match(res$coefficients$term, z_safe)
  hit <- !is.na(idx)
  if (any(hit)) {
    res$coefficients$term[hit] <- cov_cols[idx[hit]]
  }
  res
}

#' Run the full end-to-end `bankdea estimate` pipeline on a data.frame or CSV path.
bankdea_estimate <- function(
  data,
  inputs = NULL,
  outputs = NULL,
  covariates = NULL,
  id_col = NULL,
  period_col = NULL,
  period = NULL,
  orientation = c("input", "output"),
  include_intercept = TRUE,
  compute_slacks = TRUE,
  decompose_vrs = TRUE,
  skip_malmquist = FALSE,
  skip_bootstrap = FALSE,
  skip_truncreg = FALSE,
  reps = 1000L,
  l1 = 100L,
  l2 = 1000L,
  bandwidth = "ref",
  alpha = 0.05,
  seed = 20260101L,
  threads = 0L,
  binary = NULL
) {
  orientation <- match.arg(orientation)
  tmp_dir <- tempfile("bankdea_r_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(data) && length(data) == 1L) {
    csv_path <- normalizePath(path.expand(data), mustWork = TRUE)
  } else if (is.data.frame(data)) {
    csv_path <- file.path(tmp_dir, "estimate_input.csv")
    .bankdea_write_csv(as.data.frame(data), csv_path)
  } else {
    stop("`data` must be a data.frame/data.table or a path to a CSV file", call. = FALSE)
  }

  json_path <- file.path(tmp_dir, "estimate_output.json")
  cli_args <- c(
    "estimate",
    "--input", shQuote(csv_path),
    "--orientation", shQuote(orientation),
    "--reps", as.character(as.integer(reps)),
    "--l1", as.character(as.integer(l1)),
    "--l2", as.character(as.integer(l2)),
    "--bandwidth", shQuote(as.character(bandwidth)),
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--seed", sprintf("%.0f", as.numeric(seed)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(inputs)) cli_args <- c(cli_args, "--inputs", shQuote(paste(inputs, collapse = ",")))
  if (!is.null(outputs)) cli_args <- c(cli_args, "--outputs", shQuote(paste(outputs, collapse = ",")))
  if (!is.null(covariates)) cli_args <- c(cli_args, "--covariates", shQuote(paste(covariates, collapse = ",")))
  if (!is.null(id_col)) cli_args <- c(cli_args, "--id-col", shQuote(id_col))
  if (!is.null(period_col)) cli_args <- c(cli_args, "--period-col", shQuote(period_col))
  if (!is.null(period)) cli_args <- c(cli_args, "--period", shQuote(as.character(period)))
  if (!isTRUE(include_intercept)) cli_args <- c(cli_args, "--no-intercept")
  if (!isTRUE(compute_slacks)) cli_args <- c(cli_args, "--no-slacks")
  if (!isTRUE(decompose_vrs)) cli_args <- c(cli_args, "--no-vrs-decomp")
  if (isTRUE(skip_malmquist)) cli_args <- c(cli_args, "--skip-malmquist")
  if (isTRUE(skip_bootstrap)) cli_args <- c(cli_args, "--skip-bootstrap")
  if (isTRUE(skip_truncreg)) cli_args <- c(cli_args, "--skip-truncreg")

  payload <- .bankdea_exec(binary, cli_args, json_path)
  n_dmus <- as.integer(payload$n_dmus)

  scores_df <- data.frame(
    dmu_index = seq_len(n_dmus),
    ccr_score = vapply(payload$ccr$scores, as.numeric, numeric(1L)),
    ccr_total_slack = vapply(payload$ccr$total_slacks, as.numeric, numeric(1L)),
    bcc_score = vapply(payload$bcc$scores, as.numeric, numeric(1L)),
    bcc_total_slack = vapply(payload$bcc$total_slacks, as.numeric, numeric(1L)),
    stringsAsFactors = FALSE
  )
  if (!is.null(payload$bcc$scale_efficiency)) {
    scores_df$scale_efficiency <- vapply(payload$bcc$scale_efficiency, .bankdea_num_or_na, numeric(1L))
  }

  structure(
    list(
      scores = scores_df,
      banker_rts_test = payload$banker_rts_test,
      malmquist = if (!is.null(payload$malmquist)) .bankdea_parse_malmquist(payload$malmquist) else NULL,
      bootstrap_sw98 = if (!is.null(payload$bootstrap_sw98)) .bankdea_parse_bootstrap(payload$bootstrap_sw98) else NULL,
      truncreg_sw07 = if (!is.null(payload$truncreg_sw07)) .bankdea_parse_truncreg(payload$truncreg_sw07) else NULL,
      timing_ms = c(
        list(load_ms = as.numeric(payload$load_ms), elapsed_ms = as.numeric(payload$elapsed_ms)),
        payload$stage_elapsed_ms
      ),
      summary = list(
        schema_mode = as.character(payload$schema_mode),
        n_dmus = n_dmus,
        n_inputs = as.integer(payload$n_inputs),
        n_outputs = as.integer(payload$n_outputs),
        n_periods = as.integer(payload$n_periods),
        n_covariates = as.integer(payload$n_covariates),
        threads_used = as.integer(payload$threads_used),
        ccr_mean_score = as.numeric(payload$ccr$mean_score),
        bcc_mean_score = as.numeric(payload$bcc$mean_score),
        rts_counts = payload$bcc$rts_counts
      ),
      raw = payload
    ),
    class = "bankdea_estimate"
  )
}

#' Unified convenience wrapper dispatching to DEA, Malmquist, SW98, SW07, or full estimate.
bankdea <- function(
  data,
  inputs = NULL,
  outputs = NULL,
  mode = c("dea", "malmquist", "bootstrap", "truncreg", "estimate"),
  ...
) {
  mode <- match.arg(mode)
  switch(
    mode,
    dea = bankdea_dea(data = data, inputs = inputs, outputs = outputs, ...),
    malmquist = bankdea_malmquist(data = data, inputs = inputs, outputs = outputs, ...),
    bootstrap = bankdea_bootstrap(data = data, inputs = inputs, outputs = outputs, ...),
    truncreg = bankdea_truncreg(data = data, inputs = inputs, outputs = outputs, ...),
    estimate = bankdea_estimate(data = data, inputs = inputs, outputs = outputs, ...)
  )
}

# ---------------------------------------------------------------------------
# Concise S3 print methods
# ---------------------------------------------------------------------------

print.bankdea_dea <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "<bankdea_dea: %s %s | N=%d | mean=%.6f | geom=%.6f | strong=%d/%d>\n",
    s$rts, s$orientation, s$n_dmus, s$mean_score, s$geometric_mean_score,
    s$n_strongly_efficient, s$n_dmus
  ))
  print(utils::head(x$scores, 6L), row.names = FALSE)
  invisible(x)
}

print.bankdea_malmquist <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "<bankdea_malmquist: %s | TFP=%.6f (EC=%.6f, TC=%.6f)>\n",
    s$orientation, s$overall_geom_mean_tfp, s$overall_geom_mean_ec, s$overall_geom_mean_tc
  ))
  print(x$transitions, row.names = FALSE)
  invisible(x)
}

print.bankdea_bootstrap <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "<bankdea_bootstrap: SW98 %s %s | B=%d | h=%.6f | orig=%.6f | bc=%.6f | bias=%+.6f>\n",
    s$rts, s$orientation, s$replications, s$bandwidth_used,
    s$mean_original_score, s$mean_bias_corrected_score, s$mean_bias
  ))
  invisible(x)
}

print.bankdea_truncreg <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "<bankdea_truncreg: SW07 Alg #%d | N=%d | interior=%d | LL=%.6f>\n",
    s$algorithm, s$n_total, s$n_interior, s$log_likelihood
  ))
  print(rbind(x$coefficients, x$sigma), row.names = FALSE)
  invisible(x)
}

print.bankdea_estimate <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "<bankdea_estimate: N=%d, m=%d, s=%d, T=%d | CCR=%.6f | BCC=%.6f | %.2f ms>\n",
    s$n_dmus, s$n_inputs, s$n_outputs, s$n_periods,
    s$ccr_mean_score, s$bcc_mean_score, x$timing_ms$elapsed_ms
  ))
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable example when invoked directly via `Rscript wrappers/r/bankdea.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  df_demo <- data.frame(
    bank = paste0("B", 1:5),
    deposits = c(100, 120, 80, 150, 110),
    equity = c(10, 14, 9, 18, 11),
    loans = c(75, 82, 60, 110, 72),
    securities = c(20, 22, 18, 28, 19),
    stringsAsFactors = FALSE
  )
  res <- bankdea_dea(
    df_demo,
    inputs = c("deposits", "equity"),
    outputs = c("loans", "securities"),
    id_col = "bank",
    rts = "vrs",
    scale_rts = TRUE,
    threads = 1L
  )
  print(res)
}
