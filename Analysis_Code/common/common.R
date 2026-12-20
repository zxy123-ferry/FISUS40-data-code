extra_lib <- Sys.getenv("FISUS40_R_LIB", unset = "")
if (nzchar(extra_lib)) {
  .libPaths(c(extra_lib, .libPaths()))
}
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

source_dir <- Sys.getenv("FISUS40_SOURCE_DIR", unset = getwd())
output_dir <- Sys.getenv("FISUS40_ANALYSIS_OUTPUT", unset = file.path(getwd(), "output"))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (.Platform$OS.type == "windows") {
  grDevices::windowsFonts(
    Arial = grDevices::windowsFont("Arial")
  )
  base_family <- "Arial"
} else {
  base_family <- "sans"
}

pal <- c(
  down = "#6C8494",
  neutral = "#D8DADB",
  up = "#B77B6B",
  teal = "#6E9188",
  brick = "#BE7E6D",
  blue = "#6B879B",
  gold = "#B9A06F",
  slate = "#6A747B",
  very_light = "#F3F4F4",
  light_blue = "#E6EDF1",
  light_teal = "#E8F0ED",
  light_brick = "#F5E9E5",
  light_gold = "#F4EEDE"
)

theme_pub <- function(base_size = 8.6, legend_position = "none") {
  theme_bw(base_size = base_size, base_family = base_family) +
    theme(
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      panel.border = element_rect(color = "#3D3D3D", linewidth = 0.48),
      panel.grid.major = element_line(color = "#ECECEC", linewidth = 0.28),
      panel.grid.minor = element_blank(),
      plot.title = element_text(
        face = "bold",
        size = base_size + 1.7,
        color = "#1E1E1E",
        hjust = 0,
        margin = margin(b = 4)
      ),
      plot.subtitle = element_text(
        size = base_size - 0.3,
        color = "#4A4A4A",
        hjust = 0,
        margin = margin(b = 5)
      ),
      axis.title = element_text(size = base_size, color = "#242424"),
      axis.text = element_text(size = base_size - 0.4, color = "#363636"),
      axis.ticks = element_line(color = "#555555", linewidth = 0.30),
      axis.ticks.length = unit(2.2, "pt"),
      legend.position = legend_position,
      legend.justification = "left",
      legend.direction = "horizontal",
      legend.title = element_blank(),
      legend.text = element_text(size = base_size - 0.5, color = "#313131"),
      legend.key.width = unit(10, "pt"),
      legend.key.height = unit(7, "pt"),
      legend.spacing.x = unit(4, "pt"),
      legend.box.spacing = unit(4, "pt"),
      strip.background = element_rect(
        fill = pal[["very_light"]],
        color = "#B8B8B8",
        linewidth = 0.35
      ),
      strip.text = element_text(
        face = "bold",
        size = base_size - 0.2,
        color = "#242424"
      ),
      plot.margin = margin(7, 8, 7, 7)
    )
}

theme_schematic <- function(base_size = 8.6) {
  theme_void(base_family = base_family, base_size = base_size) +
    theme(
      plot.background = element_rect(fill = "white", color = NA),
      plot.title = element_text(
        face = "bold",
        size = base_size + 4.5,
        color = "#1E1E1E",
        hjust = 0,
        margin = margin(b = 5)
      ),
      plot.subtitle = element_text(
        size = base_size,
        color = "#4F4F4F",
        hjust = 0,
        margin = margin(b = 10)
      ),
      plot.margin = margin(12, 12, 12, 12)
    )
}

finish_figure <- function(plot, filename, width = 7.25, height = 8.55) {
  ggsave(
    file.path(output_dir, paste0(filename, ".png")),
    plot = plot,
    width = width,
    height = height,
    units = "in",
    dpi = 600,
    bg = "white"
  )
  ggsave(
    file.path(output_dir, paste0(filename, ".pdf")),
    plot = plot,
    width = width,
    height = height,
    units = "in",
    device = grDevices::cairo_pdf,
    bg = "white"
  )
}

read_source <- function(filename) {
  read.delim(
    file.path(source_dir, filename),
    sep = "\t",
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
}

fmt_p <- function(p) {
  ifelse(
    is.na(p),
    "NA",
    ifelse(
      p < 0.001,
      formatC(p, format = "e", digits = 1),
      formatC(p, format = "f", digits = 3)
    )
  )
}

forest_ci <- function(
  plot,
  lwd = 0.45,
  cap_width = 0.10,
  color = "#5C6670"
) {
  plot +
    geom_errorbar(
      orientation = "y",
      width = cap_width,
      linewidth = lwd,
      color = color
    )
}
