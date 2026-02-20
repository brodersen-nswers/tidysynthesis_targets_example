# _targets.R
# Targets pipeline for synthetic data generation.
#
# High-level flow:
#   1) Configure {targets} (packages + function sourcing)
#   2) Build / load a DAG-derived parent map (parents_list)
#   3) Define a {targets} graph that synthesizes each variable using its parents
#   4) Assemble all synthesized columns into a final synthetic data.frame

# TLDR; if you want to see the finished synth_df, just source() this script,
#       run tar_make() in the console, and once it's finished run
#       tar_load(synth_df) in the console. The df 'synth_df' is now the
#       synthesized dataframe.


library(targets)
library(here)
library(dplyr)
library(tarchetypes)
library(visNetwork)

# Declare project root so here::here() paths are stable
here::i_am("_targets.R")

# -------------------------------------------------------------------
# Global targets configuration
# -------------------------------------------------------------------
# tar_option_set():
#   - Declares packages to load for each target
#   - Ensures consistent environments across workers / sessions
targets::tar_option_set(
  packages = c(
    "tidyverse",
    "renv",
    "here",
    "janitor",
    "tidysynthesis",
    "tidymodels",
    "parsnip",
    "recipes",
    "tictoc",
    "rlang",
    "igraph",
    "palmerpenguins"
  )
)

# tar_source():
#   - Sources R scripts under the default functions folder (usually R/)
#   - Makes helper functions available to targets (make_conf_data, synth_var_fun,)
tar_source()

# -------------------------------------------------------------------
# Dependency graph (parents_list) used to order / condition synthesis
# -------------------------------------------------------------------
# This script produces rds/parents_list.rds, which defines, for each variable:
#   variable -> vector of parent variable names
# If it already exists, it will simply load quickly; otherwise it will run.
source(here::here("R_other", "penguins_dag_creation_ilp.R"))

# Load the parent map created by penguins_dag_creation_ilp.R
parents_list <- readRDS(here::here("rds", "parents_list.rds"))


# -------------------------------------------------------------------
# Dynamically generate one target per variable to synthesize
# -------------------------------------------------------------------
# synth_targets:
#   - A list of tar_target_raw objects
#   - Each target "synth_var_<var>" synthesizes one column using its parents
#
# Important detail:
#   - We build a "start_data" data.frame that provides the synthesized parent
#     columns (synth_var_parent1, synth_var_parent2, ...)
#   - We subset the confidential data (conf_data) down to just parents + var so
#     the synthesizer only sees relevant columns
synth_targets <- lapply(names(parents_list), function(var) {

  parents <- parents_list[[var]]

  # If a variable has no parents, it will be handled separately (roots are sampled
  # directly below). Returning NULL here avoids creating duplicate targets.
  if (length(parents) == 0) {
    return(NULL)
  }

  # synth_var_ prefix is the naming convention for upstream synthesized targets
  synth_parents <- paste0("synth_var_", parents)

  # start_call:
  #   Builds an expression like:
  #     data.frame(parent1 = synth_var_parent1, parent2 = synth_var_parent2, ...)
  # This becomes the "start_data" argument passed into synth_var_fun().
  start_call <- str2lang(paste0(
    "data.frame(",
    paste0(parents, " = synth_var_", parents, collapse = ", "),
    ")"
  ))

  # Each synthesized variable target is named consistently so other targets can depend on it
  target_name <- paste0("synth_var_", var)

  # conf_call:
  #   Builds an expression that subsets the confidential data to:
  #     parents + var
  # This is what the synthesizer will learn from for this step.
  conf_call <- expr(conf_data |> dplyr::select(all_of(c(!!!parents, !!var))))

  # tar_target_raw():
  #   Creates a targets object using a prebuilt language object / expression.
  # substitute(..., env = ...) is used to inject:
  #   - start_data (the synthesized parents)
  #   - conf_data_sub (the training subset)
  #   - var_name (current variable name)
  targets::tar_target_raw(
    name = target_name,
    command = substitute(
      synth_var_fun(
        conf_data_sub,
        start_data = start_data,
        var_name = var_name,
        synth_spec = synth_spec_default
      ),
      env = list(
        start_data    = start_call,
        conf_data_sub = conf_call,
        var_name      = var
      )
    )
  )
})


# -------------------------------------------------------------------
# Declare the targets pipeline
# -------------------------------------------------------------------
list(
  # conf_data:
  #   - Creates the cleaned, modeling-ready confidential dataset from penguins_raw
  tar_target(conf_data, make_conf_data(penguins_raw)),

  # # nrow_conf_data:
  # #   - Convenience target so row counts are available downstream
  # tar_target(nrow_conf_data, conf_data |> tally() |> pull(n)),

  # nrow_synth_data:
  #   - Controls the number of synthetic rows generated
  tar_target(nrow_synth_data, 1e3),

  # reg_tree / class_tree:
  #   - Default learner definitions used by the synthesizer for regression vs classification variables
  tar_target(
    reg_tree,
    decision_tree() |>
      set_engine("rpart", control = rpart::rpart.control(minsplit = 15, minbucket = 5)) |>
      set_mode("regression")
  ),

  tar_target(
    class_tree,
    decision_tree() |>
      set_engine("rpart", control = rpart::rpart.control(minsplit = 15, minbucket = 5)) |>
      set_mode("classification")
  ),

  # synth_spec_default:
  #   - Central configuration for tidysynthesis, including which model and sampler to use
  tar_target(
    synth_spec_default,
    synth_spec(
      default_regression_model = reg_tree,
      default_classification_model = class_tree,
      default_regression_sampler = sample_rpart,
      default_classification_sampler = sample_rpart
    )
  ),

  # Root variables:
  #   - These are sampled directly (no conditioning parents) to seed the synthesis graph
  tar_target(
    synth_var_Species,
    sample(conf_data$Species, nrow_synth_data, replace = TRUE)
  ),

  # One synthesized target per non-root variable (generated above)
  synth_targets,

  # synth_df:
  #   - Final assembly step: bind all synthesized columns into one data.frame
  #   - Uses tar_target_raw so the column list can be generated programmatically
  tar_target_raw(
    "synth_df",
    str2lang(paste0(
      "data.frame(",
      paste0(names(parents_list), " = synth_var_", names(parents_list), collapse = ", "),
      ")"
    ))
  )
)
# net <- tar_visnetwork(targets_only = TRUE)
# net %>%
#   visHierarchicalLayout(
#     direction = "LR",
#     levelSeparation = 150,  # horizontal spacing between layers
#     nodeSpacing = .75,      # spacing between nodes vertically
#     treeSpacing = 200       # spacing between subtrees
#   )
