#!/usr/bin/env Rscript

# ============================================================
# Reproducibility statistics - LaTeX summary table by method
# Reads the global TSV files written by stats_figures.R
# (label 0 is already excluded in those files)
# ============================================================

# ------------------------------------------------------------
# 0. Libraries, logging, Snakemake objects
# ------------------------------------------------------------

suppressPackageStartupMessages({
    library(dplyr)
    library(readr)
    library(tibble)
    library(knitr)
})

log_con <- file(snakemake@log[[1]], open = "wt")
sink(log_con, split = TRUE)
sink(log_con, type = "message")

cat("============================================================\n")
cat("Reproducibility statistics: summary table\n")
cat("============================================================\n\n")

input  <- snakemake@input
output <- snakemake@output
input  <- snakemake@input
params <- snakemake@params
output <- snakemake@output

# Sessions and overlap threshold (from config, via Snakemake params)
SESSION_TEST   <- as.character(unlist(params$session_test))
SESSION_RETEST <- as.character(unlist(params$session_retest))
THR_BASINS     <- as.numeric(unlist(params$thr_basins))

if (length(SESSION_TEST) != 1 || length(SESSION_RETEST) != 1 ||
    is.na(SESSION_TEST) || is.na(SESSION_RETEST)) {
    stop("params$session_test and params$session_retest must each be a single value.")
}
if (length(THR_BASINS) != 1 || is.na(THR_BASINS)) {
    stop("params$thr_basins must be a single numeric value.")
}

# Label column names as written in the global TSV files
LABEL_TEST   <- paste0("label_", SESSION_TEST)
LABEL_RETEST <- paste0("label_", SESSION_RETEST)

cat("Session test:  ", SESSION_TEST, "\n")
cat("Session retest:", SESSION_RETEST, "\n")
cat("Overlap threshold:", THR_BASINS, "\n\n")

# ------------------------------------------------------------
# 1. Helper functions
# ------------------------------------------------------------

#' Read a TSV file; subject/method cast to character.
read_tsv_safe <- function(file) {
    cat("Reading:", file, "\n")
    read_tsv(file, show_col_types = FALSE, progress = FALSE) %>%
        mutate(across(any_of(c("subject", "method")), as.character))
}

#' Split the descriptive table into TEST and RETEST sides, with
#' suffixed column names (_test / _retest) ready to be joined.
#' @return list(test = tibble, retest = tibble)
split_descriptive <- function(descriptive) {
    side_table <- function(session, suffix) {
        descriptive %>%
            filter(test == session) %>%
            transmute(
                method, subject, side,
                "label_{suffix}"       := basin,
                "IG_{suffix}"          := IG,
                "area_mesh_{suffix}"   := area_mesh,
                "volume_mesh_{suffix}" := volume_mesh,
                "nb_feuilles_{suffix}" := n_leaves_basin,
                "length_{suffix}"      := length_basin,
                "area_basin_{suffix}"  := area_basin,
                "n_cc_basin_{suffix}"  := n_cc_basin
            )
    }

    list(
        test   = side_table(SESSION_TEST, "test"),
        retest = side_table(SESSION_RETEST, "retest")
    )
}

#' Join Hausdorff + matching + descriptive (test / retest) tables.
#' Assumption: mean_nn is the former mean_dist.
build_all_dist <- function(hausdorff, matching, desc_split) {
    hausdorff %>%
        inner_join(
            matching,
            by = c("subject", "side", "label_test", "label_retest")
        ) %>%
        left_join(
            desc_split$test,
            by = c("method", "subject", "side", "label_test")
        ) %>%
        left_join(
            desc_split$retest,
            by = c("method", "subject", "side", "label_retest")
        ) %>%
        mutate(mean_dist = mean_nn)
}

#' Rename session-specific label columns to the generic internal names
#' label_test / label_retest.
standardize_labels <- function(df) {
    rename(df, any_of(c(label_test = LABEL_TEST, label_retest = LABEL_RETEST)))
}

# ------------------------------------------------------------
# 2. Load global tables and rebuild all_dist
# ------------------------------------------------------------

matching    <- standardize_labels(read_tsv_safe(input$matching))
hausdorff   <- standardize_labels(read_tsv_safe(input$hausdorff))
descriptive <- read_tsv_safe(input$desc)

all_dist <- build_all_dist(hausdorff, matching, split_descriptive(descriptive))

cat("\n--- all_dist check ---\n")
cat("Rows:", nrow(all_dist), "\n")
cat("Methods:", n_distinct(all_dist$method), "\n")

cat("\nMissing values:\n")
print(
    all_dist %>%
        summarise(
            mean_dist_NA     = sum(is.na(mean_dist)),
            area_test_NA     = sum(is.na(area_basin_test)),
            area_retest_NA   = sum(is.na(area_basin_retest)),
            length_test_NA   = sum(is.na(length_test)),
            length_retest_NA = sum(is.na(length_retest))
        )
)

cat("\nRows per method:\n")
print(count(all_dist, method))

# ------------------------------------------------------------
# 3. Per method / subject / side summary (pooled test + retest)
# ------------------------------------------------------------

all_dist_resume <- all_dist %>%
    group_by(method, subject, side) %>%
    summarise(
        nb_cc_moyen = mean(c(n_cc_basin_test, n_cc_basin_retest), na.rm = TRUE),
        length_moyenne = mean(c(length_test, length_retest), na.rm = TRUE),
        nb_feuilles_moyen = mean(c(nb_feuilles_test, nb_feuilles_retest),
                                 na.rm = TRUE),
        # share of basin area with no distance (mean_dist is NA)
        aire_non_couverte_pourc =
            sum(area_basin_test[is.na(mean_dist)] +
                    area_basin_retest[is.na(mean_dist)], na.rm = TRUE) /
            sum(area_basin_test + area_basin_retest, na.rm = TRUE) * 100,
        nb_bassins = n(),
        nb_bassins_mean_dist_NA = sum(is.na(mean_dist)),
        .groups = "drop"
    )

# ------------------------------------------------------------
# 4. Summary by method (distances only for overlap >= 0.7)
# ------------------------------------------------------------
dist_stats <- all_dist %>%
    filter(overlap >= THR_BASINS) %>%
    group_by(method) %>%
    summarise(
        mean_dist_mean   = mean(mean_dist, na.rm = TRUE),
        mean_dist_median = median(mean_dist, na.rm = TRUE),
        mean_dist_Q1     = quantile(mean_dist, 0.25, na.rm = TRUE),
        mean_dist_Q3     = quantile(mean_dist, 0.75, na.rm = TRUE),
        mean_dist_IQR    = IQR(mean_dist, na.rm = TRUE),
        mean_dist_range  = diff(range(mean_dist, na.rm = TRUE)),
        mean_dist_var    = var(mean_dist, na.rm = TRUE),
        mean_dist_sd     = sd(mean_dist, na.rm = TRUE),
        .groups = "drop"
    )

morpho_stats <- all_dist_resume %>%
    group_by(method) %>%
    summarise(
        across(
            c(nb_cc_moyen, length_moyenne, nb_feuilles_moyen,
              aire_non_couverte_pourc),
            ~ mean(.x, na.rm = TRUE)
        ),
        .groups = "drop"
    )

tableau_methodes <- left_join(dist_stats, morpho_stats, by = "method")

# ------------------------------------------------------------
# 5. LaTeX export
# ------------------------------------------------------------

writeLines(
    kable(
        tableau_methodes,
        format = "latex",
        booktabs = TRUE,
        digits = 3,
        caption = "Summary statistics by method",
        label = "tab:summary_methods"
    ),
    output$tab
)

cat("\nSummary table exported to:", output$tab, "\n")

sink(type = "message")
sink()
close(log_con)