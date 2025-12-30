################################################################################
#           CFB SCORE PREDICTION - FILTER FEATURES (POST-PROCESSING)            #
#                    Run this on already-generated CSV                          #
################################################################################

# This script filters an existing dataset to remove problematic features:
# - Single-game lagged stats (potential target leakage)
# - Merge artifacts (.x, .y suffixes)
# - Raw point columns that leak target info
# 
# Keeps only:
# - Rolling averages (_season_avg, _last3_avg, _last5_avg)
# - Static team features (talent, coaching, returning production)
# - Differential features based on rolling averages
# - Game context (neutral_site, conference_game)

library(tidyverse)
library(data.table)

################################################################################
#                           CONFIGURATION                                       #
################################################################################

INPUT_FILE <- "CFB_Score_Prediction_Dataset.csv"
OUTPUT_FILE <- "CFB_Score_Prediction_Clean.csv"

################################################################################
#                           LOAD DATA                                           #
################################################################################

cat("========== LOADING DATA ==========\n")
df <- fread(INPUT_FILE)
cat(paste0("Loaded: ", nrow(df), " rows x ", ncol(df), " columns\n\n"))

################################################################################
#                     IDENTIFY COLUMN TYPES                                     #
################################################################################

cat("========== ANALYZING COLUMNS ==========\n")

all_cols <- names(df)

# ID columns - always keep
id_cols <- c("game_id", "season", "week", "start_date", 
             "home_team", "away_team", "home_conference", "away_conference")
id_cols <- id_cols[id_cols %in% all_cols]

# Target columns - always keep
target_cols <- c("home_points.x", "away_points.x", "total_points", "point_spread")
target_cols <- target_cols[target_cols %in% all_cols]

# Context columns - keep as features
context_cols <- c("neutral_site", "conference_game")
context_cols <- context_cols[context_cols %in% all_cols]

# Vegas columns - keep for reference but NOT as features
vegas_cols <- c("spread", "over_under", "vegas_implied_home", 
                "vegas_implied_away", "home_is_favorite")
vegas_cols <- vegas_cols[vegas_cols %in% all_cols]

# Rolling average columns - KEEP (these are the good features)
rolling_avg_cols <- all_cols[grepl("(_season_avg|_last3_avg|_last5_avg)$", all_cols)]

# Static team features - KEEP
# Talent, coaching, returning production
static_patterns <- c("talent", "Scaled_Talent", "blue_chip", "avg_player_rating",
                     "five_star", "four_star", "Coach", "Total_Games_Coached",
                     "Years_Experience", "percent_ppa", "total_ppa", "usage",
                     "Winning_Pct")
static_cols <- all_cols[grepl(paste0("^(home_|away_)(", paste(static_patterns, collapse = "|"), ")"), all_cols)]

# Differential columns - FILTER to only those based on rolling averages
diff_cols <- all_cols[grepl("^diff_", all_cols)]
# Keep only diff columns that end with rolling average suffixes
diff_cols_clean <- diff_cols[grepl("(_season_avg|_last3_avg|_last5_avg)$", diff_cols)]
# Also keep diff columns for static features
diff_cols_static <- diff_cols[grepl(paste0("(", paste(static_patterns, collapse = "|"), ")"), diff_cols)]
diff_cols_keep <- unique(c(diff_cols_clean, diff_cols_static))

# PROBLEMATIC columns - REMOVE
# 1. Merge artifacts (.x, .y suffixes)
merge_artifact_cols <- all_cols[grepl("\\.(x|y)$", all_cols)]

# 2. Single-game raw stats (not rolling averages)
#    These are home_*/away_* columns that DON'T end in rolling avg suffixes
home_away_cols <- all_cols[grepl("^(home_|away_)", all_cols)]
home_away_raw <- home_away_cols[!grepl("(_season_avg|_last3_avg|_last5_avg)$", home_away_cols)]
# Exclude static features from the "raw" category
home_away_raw <- setdiff(home_away_raw, static_cols)

# 3. Raw diff columns (not based on rolling averages)
diff_cols_raw <- setdiff(diff_cols, diff_cols_keep)

################################################################################
#                           REPORT FINDINGS                                     #
################################################################################

cat("\n----- COLUMNS TO KEEP -----\n")
cat(paste0("ID columns: ", length(id_cols), "\n"))
cat(paste0("Target columns: ", length(target_cols), "\n"))
cat(paste0("Context columns: ", length(context_cols), "\n"))
cat(paste0("Vegas columns (reference): ", length(vegas_cols), "\n"))
cat(paste0("Rolling average features: ", length(rolling_avg_cols), "\n"))
cat(paste0("Static team features: ", length(static_cols), "\n"))
cat(paste0("Clean differential features: ", length(diff_cols_keep), "\n"))

cat("\n----- COLUMNS TO REMOVE -----\n")
cat(paste0("Merge artifacts (.x/.y): ", length(merge_artifact_cols), "\n"))
cat(paste0("Raw single-game stats: ", length(home_away_raw), "\n"))
cat(paste0("Raw differential columns: ", length(diff_cols_raw), "\n"))

# Show examples of problematic columns
if(length(merge_artifact_cols) > 0) {
  cat("\n  Examples of merge artifacts:\n")
  cat(paste0("    ", head(merge_artifact_cols, 5), collapse = "\n"))
  cat("\n")
}

if(length(home_away_raw) > 0) {
  cat("\n  Examples of raw single-game stats (LEAKY):\n")
  cat(paste0("    ", head(home_away_raw, 10), collapse = "\n"))
  cat("\n")
}

if(length(diff_cols_raw) > 0) {
  cat("\n  Examples of raw diff columns (LEAKY):\n")
  cat(paste0("    ", head(diff_cols_raw, 10), collapse = "\n"))
  cat("\n")
}

################################################################################
#                           FILTER DATASET                                      #
################################################################################

cat("\n========== FILTERING DATASET ==========\n")

# Columns to keep
keep_cols <- unique(c(
  id_cols,
  target_cols,
  context_cols,
  vegas_cols,
  rolling_avg_cols,
  static_cols,
  diff_cols_keep
))

# Filter to only existing columns
keep_cols <- keep_cols[keep_cols %in% all_cols]

cat(paste0("Keeping ", length(keep_cols), " columns out of ", length(all_cols), "\n"))

# Create filtered dataset
df_clean <- df %>%
  select(all_of(keep_cols))
names(df_clean) <- gsub("\\.x$", "", names(df_clean))
names(df_clean) <- gsub("\\.y$", "", names(df_clean))

# Handle any remaining NA/Inf values
df_clean[is.na(df_clean)] <- 0
df_clean <- df_clean %>%
  mutate(across(where(is.numeric), ~ifelse(is.infinite(.), 0, .)))
df_clean <- df_clean %>% 
  filter(week > 3) %>%
  arrange(
    week, season
  )
################################################################################
#                           FINAL VALIDATION                                    #
################################################################################

cat("\n========== VALIDATION ==========\n")

# Check for any remaining problematic patterns
remaining_cols <- names(df_clean)
remaining_artifacts <- remaining_cols[grepl("\\.(x|y)$", remaining_cols)]
remaining_raw_points <- remaining_cols[grepl("^(home_|away_|diff_).*points", remaining_cols) & 
                                         !grepl("(_season_avg|_last3_avg|_last5_avg)$", remaining_cols)]

if(length(remaining_artifacts) > 0) {
  cat(paste0("WARNING: Still have ", length(remaining_artifacts), " merge artifacts\n"))
} else {
  cat("✓ No merge artifacts (.x/.y)\n")
}

if(length(remaining_raw_points) > 0) {
  cat(paste0("WARNING: Still have ", length(remaining_raw_points), " raw point columns:\n"))
  cat(paste0("  ", remaining_raw_points, collapse = "\n"))
  cat("\n")
} else {
  cat("✓ No raw point columns (only rolling averages)\n")
}

# Feature breakdown
feature_cols <- setdiff(remaining_cols, c(id_cols, target_cols, vegas_cols))
cat(paste0("\nFinal feature count: ", length(feature_cols), "\n"))

# Show sample of rolling average features
sample_rolling <- head(rolling_avg_cols[rolling_avg_cols %in% remaining_cols], 10)
cat("\nSample rolling average features:\n")
cat(paste0("  ", sample_rolling, collapse = "\n"))
cat("\n")

################################################################################
#                           EXPORT                                              #
################################################################################

cat("\n========== EXPORTING ==========\n")

fwrite(df_clean, OUTPUT_FILE)

cat(paste0("Saved: ", OUTPUT_FILE, "\n"))
cat(paste0("Final dimensions: ", nrow(df_clean), " rows x ", ncol(df_clean), " columns\n"))

# Summary statistics
cat("\nTarget variable summary:\n")
cat(paste0("  home_points: mean=", round(mean(df_clean$home_points), 2), 
           ", sd=", round(sd(df_clean$home_points), 2), "\n"))
cat(paste0("  away_points: mean=", round(mean(df_clean$away_points), 2), 
           ", sd=", round(sd(df_clean$away_points), 2), "\n"))

cat("\nGames per season:\n")
print(df_clean %>% group_by(season) %>% summarise(n_games = n(), .groups = "drop"))

cat("\n========== DONE ==========\n")
cat(paste0("Use '", OUTPUT_FILE, "' for modeling in Python\n"))
cat("Remember to set INCLUDE_VEGAS = False in Python script\n")
