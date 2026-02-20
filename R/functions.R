
# Functions

synth_var_fun <- function(conf_data_sub, start_data, var_name, synth_spec) {

  # Build roadmap: conf data + already synthesized parents
  rm <- roadmap(
    conf_data  = conf_data_sub,
    start_data = start_data
  )

  # presynth object
  ps <- presynth(
    roadmap    = rm,
    synth_spec = synth_spec
  )

  # Run synthesis
  post <- synthesize(ps, progress = FALSE)

  # Return ONLY the newly synthesized variable
  post$synthetic_data[[var_name]]
}

make_conf_data <- function(penguins_raw){
  penguins_raw |>
    rename_with(~ gsub("[ .()_/]", "", .x)) |>
    select(-IndividualID) |>
    mutate(across(where(is.character), as.factor)) |>
    mutate(DateEgg = as.numeric(DateEgg))
}

get_top_predictors_lgb <- function(df, response, top_n = 10,
                                   i = NULL, n_total = NULL, start_time = NULL) {

  cat(sprintf("Processing variable: %s\n", response))

  predictors <- setdiff(names(df), response)
  df <- df %>% mutate(across(where(is.character), as.factor))

  y_raw <- df[[response]]

  # -----------------------------
  # Define task + label
  # -----------------------------
  if (is.factor(y_raw)) {

    y_raw <- forcats::fct_na_value_to_level(y_raw, level = "NA")
    num_class <- nlevels(y_raw)

    y <- as.integer(y_raw) - 1

    objective <- ifelse(num_class == 2, "binary", "multiclass")

  } else {

    y_raw[is.na(y_raw)] <- median(y_raw, na.rm = TRUE)
    y <- y_raw
    objective <- "regression"
  }

  # -----------------------------
  # Numeric matrix only
  # -----------------------------
  X <- data.matrix(df[, predictors])

  dtrain <- lgb.Dataset(
    data = X,
    label = y
  )

  params <- list(
    objective = objective,
    learning_rate = 0.05,
    num_leaves = 63,
    max_depth = -1,        # allow deeper trees
    min_data_in_leaf = 20,
    feature_fraction = 0.9,
    bagging_fraction = 0.9,
    bagging_freq = 1,
    verbosity = -1
  )

  if (objective == "multiclass") {
    params$num_class <- num_class
  }

  fit <- lgb.train(
    params = params,
    data = dtrain,
    nrounds = 200,
    verbose = -1
  )

  # -----------------------------
  # Gain importance
  # -----------------------------
  imp <- lgb.importance(fit)

  if (is.null(imp) || nrow(imp) == 0) {
    return(NULL)
  }

  imp$Gain <- imp$Gain / sum(imp$Gain)

  imp_named <- setNames(imp$Gain, imp$Feature)

  top <- names(sort(imp_named, decreasing = TRUE))[1:min(top_n, length(imp_named))]

  # -----------------------------
  # Progress reporting
  # -----------------------------
  if(!is.null(i) && !is.null(n_total) && !is.null(start_time)) {
    elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
    avg_per_var <- elapsed / i
    remaining <- avg_per_var * (n_total - i)

    cat(sprintf(
      "Completed %d / %d (%.1f%%) | Elapsed: %.1f min | ETA: %.1f min\n\n",
      i, n_total, 100 * i / n_total, elapsed / 60, remaining / 60
    ))
  }

  return(list(
    response = response,
    top_predictors = top,
    importance = imp_named
  ))
}

