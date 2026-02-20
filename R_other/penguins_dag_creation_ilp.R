# -----------------------------
# Libraries
# -----------------------------
library(dplyr)
library(igraph)
library(tibble)
library(purrr)
library(ompr)
library(ompr.roi)
# remotes::install_github("dirkschumacher/ROI.plugin.cbc")
library(rcbc)
library(ROI.plugin.cbc)   # CBC plugin
library(here)
library(xgboost)
library(Matrix)
library(lightgbm)

# penguins_dag_creation.R
# Orchestrates end-to-end DAG construction from the Palmer Penguins dataset:
#   1) Data preparation
#   2) Variable-wise random forest modeling
#   3) Edge scoring from variable importance
#   4) Greedy DAG construction under structural constraints
#   5) Export of final parent list



# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

top_n <- 10L
max_parents <- 10L
roots <- c("Species", "ClutchCompletion")

dependency_rds <- here("rds", "dependency_list.rds")
parents_rds    <- here("rds", "parents_list.rds")


# -------------------------------------------------------------------
# Early exit if parents_list already exists
# -------------------------------------------------------------------

if (file.exists(parents_rds)) {
  message("parents_list.rds already exists. Skipping DAG reconstruction.")
} else{



  # If we reach here, we need to create the dependency list
  dependency_list <- list()
  rds_file <- "dependency_list_checkpoint.rds"


  # -------------------------------------------------------------------
  # Step 1: Prepare modeling dataset
  # -------------------------------------------------------------------

  # Sample 10k rows from your massive table
  set.seed(123)

  # make_conf_data():
  #   Cleans and standardizes the penguins dataset for modeling
  penguins <- make_conf_data(palmerpenguins::penguins_raw)

  # Downsample if desired
  sampled_data <- penguins %>% dplyr::slice_sample(prop = 1)



  # -----------------------------
  # LOOP OVER VARIABLES
  # -----------------------------
  vars_to_run <- setdiff(names(sampled_data), sapply(dependency_list, `[[`, "response"))

  start_time <- Sys.time()
  n_total <- length(vars_to_run)

  for (i in seq_along(vars_to_run)) {
    var <- vars_to_run[i]

    res <- get_top_predictors_lgb(
      sampled_data,
      response   = var,
      top_n      = top_n,
      i          = i,
      n_total    = n_total,
      start_time = start_time
    )

    dependency_list[[var]] <- res
    saveRDS(dependency_list, here::here("rds", rds_file))
  }


  # -----------------------------
  # Load dependency list
  # -----------------------------
  dep_list <- readRDS(here::here("rds", "dependency_list_checkpoint.rds"))

  # Define roots (no parents)
  roots <- "Species"

  # -----------------------------
  # Build candidate edge list with scores
  # -----------------------------
  edges <- purrr::map_dfr(dep_list, function(x) {
    tibble(
      from  = names(x$importance),
      to    = x$response,
      score = as.numeric(x$importance)
    )
  }) %>%
    filter(from != to) %>%         # remove self loops
    filter(!to %in% roots)         # roots cannot have parents

  # All unique nodes
  nodes <- unique(c(edges$from, edges$to))
  n_nodes <- length(nodes)
  node_idx <- setNames(seq_along(nodes), nodes)
  edges$to_idx   <- node_idx[edges$to]
  edges$from_idx <- node_idx[edges$from]

  # -----------------------------
  # Build ILP model
  # -----------------------------
  model <- MIPModel() %>%
    # Binary edge variables
    add_variable(x[i], i = 1:nrow(edges), type = "binary") %>%
    # Node ordering variables for DAG acyclicity
    add_variable(order[k], k = 1:n_nodes, type = "continuous", lb = 0, ub = n_nodes) %>%
    # Objective: maximize total edge score
    set_objective(sum_expr(edges$score[i] * x[i], i = 1:nrow(edges)), "max")

  # -----------------------------
  # Parent constraints
  # -----------------------------
  # Max 5 parents per node (already filtered edges, but we can still enforce)
  for (v in setdiff(nodes, roots)) {
    idx <- which(edges$to == v)
    if(length(idx) > 0){
      model <- model %>%
        add_constraint(sum_expr(x[i], i = idx) <= 5) %>%
        add_constraint(sum_expr(x[i], i = idx) >= 1)  # min 1 parent
    }
  }

  # -----------------------------
  # Big M acyclicity constraints
  # -----------------------------
  M <- n_nodes + 1
  for (e_idx in seq_len(nrow(edges))) {
    i_node <- edges$from_idx[e_idx]
    j_node <- edges$to_idx[e_idx]
    model <- model %>%
      add_constraint(order[i_node] + 1 <= order[j_node] + M * (1 - x[e_idx]))
  }

  # -----------------------------
  # Solve with CBC
  # -----------------------------
  # Control parameters:
  #   seconds: max runtime in seconds

  result <- model %>%
    solve_model(
      with_ROI(
        solver = "cbc",
        verbose = TRUE,
        control = list(
          seconds = 600    # stop after 10 minutes
        )
      )
    )

  # -----------------------------
  # Extract selected edges
  # -----------------------------
  sol <- get_solution(result, x[i]) %>% filter(value > 0.5)
  selected_edges <- edges[sol$i, c("from","to","score")]

  # -----------------------------
  # Build igraph DAG
  g_dag <- graph_from_data_frame(selected_edges, vertices = nodes, directed = TRUE)

  # Sanity checks
  stopifnot(is_dag(g_dag))
  stopifnot(all(degree(g_dag, mode = "in")[nodes %in% roots] == 0))
  stopifnot(all(degree(g_dag, mode = "in")[!nodes %in% roots] >= 1))

  # -----------------------------
  # Save parents list
  # -----------------------------
  parents_list <- lapply(V(g_dag)$name, function(v) neighbors(g_dag, v, mode = "in")$name)
  names(parents_list) <- V(g_dag)$name
  saveRDS(parents_list, here::here("rds", "parents_list.rds"))
}
