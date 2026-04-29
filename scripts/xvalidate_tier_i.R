# Usage: Rscript scripts/xvalidate_tier_i.R <input.csv> <output.csv>
# Input cols: e_c, e_n, c_c, c_n (one row per study).
# Output: rd, rd_se, rd_ci_low, rd_ci_high, tau2, q
suppressPackageStartupMessages(library(meta))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
m <- metabin(event.e = d$e_c, n.e = d$e_n, event.c = d$c_c, n.c = d$c_n,
             sm = "RD", method = "Inverse", random = TRUE,
             method.tau = "DL")
out <- data.frame(rd = m$TE.random, rd_se = m$seTE.random,
                  rd_ci_low = m$lower.random, rd_ci_high = m$upper.random,
                  tau2 = m$tau2, q = m$Q)
write.csv(out, args[2], row.names = FALSE)
