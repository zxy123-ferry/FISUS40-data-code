source(Sys.getenv(
  "FISUS40_COMMON_R",
  unset = file.path("..", "common", "common.R")
))

output_dir <- Sys.getenv(
  "FISUS40_FIGURE_OUT",
  unset = file.path(getwd(), "figures")
)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

boxes <- data.frame(
  id = c(
    "discovery", "residual",
    "fisus", "validation",
    "spatial", "scale",
    "clinical", "paired",
    "interpretation"
  ),
  xmin = c(0.35, 5.35, 0.35, 5.35, 0.35, 5.35, 0.35, 5.35, 1.45),
  xmax = c(4.65, 9.65, 4.65, 9.65, 4.65, 9.65, 4.65, 9.65, 8.55),
  ymin = c(14.20, 14.20, 11.30, 11.30, 8.40, 8.40, 5.50, 5.50, 1.75),
  ymax = c(15.95, 15.95, 13.05, 13.05, 10.15, 10.15, 7.25, 7.25, 4.35),
  fill = c(
    pal[["light_blue"]], pal[["light_teal"]],
    pal[["light_brick"]], pal[["light_gold"]],
    pal[["light_teal"]], pal[["light_brick"]],
    pal[["light_gold"]], pal[["light_blue"]],
    pal[["very_light"]]
  ),
  outline = c(
    pal[["blue"]], pal[["teal"]],
    pal[["brick"]], pal[["gold"]],
    pal[["teal"]], pal[["brick"]],
    pal[["gold"]], pal[["blue"]],
    pal[["slate"]]
  ),
  title = c(
    "Discovery endpoints",
    "Residual programme",
    "Frozen FISUS index",
    "Holdout validation",
    "Spatial validation",
    "Tissue-scale test",
    "Clinical context",
    "Matched clinical scale",
    "Tissue-scale translational framework"
  ),
  body = c(
    "6 paired cohorts\n235 tumour-normal pairs\nG and C as co-primary endpoints",
    "9 discovery cohorts\n45 Hallmark programmes\nFOXM1 and single-cell context",
    "20 secretion + 20 UPR genes\nFISUS30/40/50 frozen before holdouts\nSHA-256 locked",
    "GSE84437, TCGA-STAD and GSE208099\ncomparator refits and matched nulls\nselection-aware calibration",
    "GSE270678: 20 donors\nGSE251950: 10 donors\ndonor-level and broad-cell-adjusted tests",
    "raw counts pooled over 1, 7, 19 or 37 spots\nmatched random patches and composition adjustment\ncross-signature and Hallmark rank controls",
    "TCGA-STAD and GSE84437\nsurvival, Lauren class, stage,\nmolecular subtype and first-course outcome",
    "GSE270678 + GSE270679\n12 matched donors\nspot-to-bulk Lauren and stage analysis",
    "FISUS40 captures a G-weighted bulk state and a G+C+-enriched local state.\nTissue coarsening attenuates the local advantage.\nComposition adjustment retains a positive local contrast; random patches\ndo not support composition-independent enrichment."
  ),
  stringsAsFactors = FALSE
)

box_titles <- data.frame(
  x = (boxes$xmin + boxes$xmax) / 2,
  y = boxes$ymax - 0.38,
  label = boxes$title
)

box_bodies <- data.frame(
  x = (boxes$xmin + boxes$xmax) / 2,
  y = boxes$ymin + 0.58,
  label = boxes$body
)
box_bodies$y[nrow(box_bodies)] <- boxes$ymin[nrow(boxes)] + 1.10

arrow_df <- data.frame(
  x = c(
    4.68, 4.68, 4.68,
    2.50, 7.50,
    2.50, 7.50,
    2.50, 7.50
  ),
  y = c(
    15.08, 12.18, 9.28,
    14.18, 14.18,
    11.28, 11.28,
    5.48, 5.48
  ),
  xend = c(
    5.32, 5.32, 5.32,
    2.50, 7.50,
    2.50, 7.50,
    3.55, 6.45
  ),
  yend = c(
    15.08, 12.18, 9.28,
    13.07, 13.07,
    10.17, 10.17,
    4.37, 4.37
  )
)

p1 <- ggplot() +
  geom_rect(
    data = boxes,
    aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
    fill = boxes$fill,
    color = boxes$outline,
    linewidth = 0.78
  ) +
  geom_text(
    data = box_titles,
    aes(x = x, y = y, label = label),
    family = base_family,
    fontface = "bold",
    size = 3.35,
    color = "#1E1E1E"
  ) +
  geom_text(
    data = box_bodies,
    aes(x = x, y = y, label = label),
    family = base_family,
    size = 2.55,
    lineheight = 1.08,
    color = "#343434"
  ) +
  geom_segment(
    data = arrow_df,
    aes(x = x, y = y, xend = xend, yend = yend),
    color = "#6C747B",
    linewidth = 0.62,
    arrow = grid::arrow(
      length = grid::unit(2.0, "mm"),
      type = "closed"
    )
  ) +
  coord_cartesian(xlim = c(0, 10), ylim = c(1.15, 16.35), clip = "off") +
  theme_schematic() +
  labs(
    title = "Tissue-scale study design and translational framework",
    subtitle = "Discovery, holdout validation, tissue coarsening and clinical-scale analysis"
  )

ggsave(
  file.path(output_dir, "Figure1.png"),
  plot = p1,
  width = 7.2,
  height = 9.2,
  units = "in",
  dpi = 600,
  bg = "white"
)

ggsave(
  file.path(output_dir, "Figure1.pdf"),
  plot = p1,
  width = 7.2,
  height = 9.2,
  units = "in",
  device = grDevices::cairo_pdf,
  bg = "white"
)
