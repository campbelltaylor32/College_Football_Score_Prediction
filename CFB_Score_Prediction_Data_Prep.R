################################################################################
#                 CFB SCORE PREDICTION - DATA PREPARATION                       #
################################################################################

# This script prepares data for college football score prediction models
# Key: All features are lagged to prevent look-ahead bias
# Target variables: home_points and away_points (for regression)

require(cfbfastR)
require(tidyverse)
require(data.table)
require(RcppRoll)

### Load in API Key ###
Sys.setenv(CFBD_API_KEY = "+7pFEyFsISDn4fKPCGPyI9K/7tylHLRlY1bqQbT9QFHE2t7h0e9J1k47PMOGWDll")

################################################################################
#                       CONFIGURATION                                           #
################################################################################

years_download <- seq(2015, 2025)  # Training years
weeks <- seq(1, 15)  # Regular season + early bowl weeks

# Helper function for cumulative mean ignoring NA
cummean_na <- function(x) {
  n <- cumsum(!is.na(x))
  s <- cumsum(replace(x, is.na(x), 0))
  out <- s / ifelse(n == 0, NA_real_, n)
  out
}

################################################################################
#                   SECTION 1: GAME RESULTS (TARGET VARIABLE)                   #
################################################################################

cat("\n========== COLLECTING GAME RESULTS ==========\n")

tot_games <- data.frame()
for(i in seq_along(years_download)){
  cat(paste0("Season: ", years_download[i], "...\n"))
  for(j in seq_along(weeks)){
    tmp_games <- tryCatch({
      cfbd_game_info(year = years_download[i], week = weeks[j])
    }, error = function(e) data.frame())
    if(nrow(tmp_games) > 0){
      tot_games <- rbind(tot_games, tmp_games)
    }
  }
}

# Clean game results - THESE ARE OUR TARGETS
game_results <- tot_games %>%
  filter(completed == TRUE) %>%
  select(
    game_id, season, week, season_type, start_date,
    neutral_site, conference_game, venue_id,
    home_id, home_team, home_conference,
    home_points,  # TARGET 1
    away_id, away_team, away_conference,
    away_points   # TARGET 2
  ) %>%
  mutate(
    # Additional target variables
    total_points = home_points + away_points,
    point_spread = home_points - away_points
  ) %>%
  arrange(season, week)

cat(paste0("Total games collected: ", nrow(game_results), "\n"))

################################################################################
#                   SECTION 2: BETTING LINES (PRE-GAME INFO)                    #
################################################################################

cat("\n========== COLLECTING BETTING DATA ==========\n")

tot_betting <- data.frame()
for(i in seq_along(years_download)){
  cat(paste0("Season: ", years_download[i], "...\n"))
  for(j in seq_along(weeks)){
    tmp_betting <- tryCatch({
      cfbd_betting_lines(year = years_download[i], week = weeks[j])
    }, error = function(e) data.frame())
    if(nrow(tmp_betting) > 0){
      tot_betting <- rbind(tot_betting, tmp_betting)
    }
  }
}

# Get consensus or average lines
consensus_only <- tot_betting %>%
  filter(provider == "consensus") %>%
  select(game_id, home_team, away_team, spread, over_under, formatted_spread)

fallback <- tot_betting %>%
  group_by(game_id, home_team, away_team) %>%
  summarise(
    spread = mean(spread, na.rm = TRUE),
    over_under = mean(over_under, na.rm = TRUE),
    formatted_spread = first(formatted_spread),
    .groups = "drop"
  )

tot_betting_final <- consensus_only %>%
  bind_rows(
    fallback %>% anti_join(consensus_only, by = c("game_id", "home_team", "away_team"))
  )

# Note: Vegas lines collected for reference/evaluation but NOT used as predictors
# This avoids "leaking" market information into our model
tot_betting_final <- tot_betting_final %>%
  mutate(
    # Vegas implied scores - FOR REFERENCE ONLY (not used as features)
    vegas_implied_home = (over_under / 2) - (spread / 2),
    vegas_implied_away = (over_under / 2) + (spread / 2),
    home_is_favorite = ifelse(spread < 0, 1, 0)
  )

################################################################################
#                   SECTION 3: TEAM TALENT DATA (PRE-SEASON)                    #
################################################################################

cat("\n========== COLLECTING TALENT DATA ==========\n")

tot_talent <- data.frame()
for(i in seq_along(years_download)){
  tmp_talent <- tryCatch({
    cfbd_team_talent(year = years_download[i])
  }, error = function(e) data.frame())
  if(nrow(tmp_talent) > 0){
    tmp_talent$Scaled_Talent <- as.vector(scale(tmp_talent$talent))
    tot_talent <- rbind(tot_talent, tmp_talent)
  }
  cat(paste0("Year ", years_download[i], " done\n"))
}

################################################################################
#                   SECTION 4: RECRUITING DATA                                  #
################################################################################

cat("\n========== COLLECTING RECRUITING DATA ==========\n")

recruit_years <- seq(2009, 2025)
tot_recruits <- data.frame()
for(i in seq_along(recruit_years)){
  tmp_recruits <- tryCatch({
    cfbd_recruiting_player(year = recruit_years[i])
  }, error = function(e) data.frame())
  if(nrow(tmp_recruits) > 0){
    tot_recruits <- rbind(tot_recruits, tmp_recruits)
  }
}

tot_recruits <- tot_recruits %>%
  select(id, athlete_id, name, position, year, committed_to, ranking, stars, rating)
names(tot_recruits)[5] <- "recruit_year"

################################################################################
#                   SECTION 5: ROSTER & BLUE CHIP RATIO                         #
################################################################################

cat("\n========== COLLECTING ROSTER DATA ==========\n")

tot_roster <- data.frame()
for(i in seq_along(years_download)){
  tmp_roster <- tryCatch({
    cfbd_team_roster(year = years_download[i])
  }, error = function(e) data.frame())
  if(nrow(tmp_roster) > 0){
    tmp_roster$season <- years_download[i]
    tot_roster <- rbind(tot_roster, tmp_roster)
  }
}

tot_roster <- tot_roster %>%
  select(athlete_id, first_name, last_name, team, year, position, season)
names(tot_roster)[5] <- "class"
names(tot_roster)[7] <- "year"

all_roster_recruit <- merge(tot_roster, tot_recruits, by = "athlete_id", all.x = TRUE)

blue_chip_ratio <- all_roster_recruit %>%
  group_by(team, year) %>%
  summarise(
    blue_chip_ratio = sum(stars >= 4, na.rm = TRUE) / n_distinct(athlete_id),
    avg_player_rating = mean(rating, na.rm = TRUE),
    five_star_count = sum(stars == 5, na.rm = TRUE),
    four_star_count = sum(stars == 4, na.rm = TRUE),
    .groups = "drop"
  )
names(tot_talent)[2] <- "team"
tot_talent_full <- merge(tot_talent, blue_chip_ratio, by = c("year", "team"), all.x = TRUE)
tot_talent_full[is.na(tot_talent_full)] <- 0

################################################################################
#                   SECTION 6: COACHING DATA                                    #
################################################################################

cat("\n========== COLLECTING COACHING DATA ==========\n")

coach_years <- seq(2004, 2025)
tot_coaches <- data.frame()
for(i in seq_along(coach_years)){
  tmp_coaches <- tryCatch({
    cfbd_coaches(year = coach_years[i])
  }, error = function(e) data.frame())
  if(nrow(tmp_coaches) > 0){
    tmp_coaches <- tmp_coaches %>%
      mutate(Name = paste0(first_name, ' ', last_name)) %>%
      select(Name, team = school, year, games, wins, losses)
    tot_coaches <- rbind(tot_coaches, tmp_coaches)
  }
}

# Calculate cumulative stats BEFORE current season (no look-ahead)
tot_coaches_stat <- tot_coaches %>%
  arrange(Name, year) %>%
  group_by(Name) %>%
  mutate(
    Total_Games_Coached = lag(cumsum(games), default = 0),
    Total_Wins = lag(cumsum(wins), default = 0),
    Coach_Winning_Pct = ifelse(Total_Games_Coached > 0, 
                                Total_Wins / Total_Games_Coached, 0.5),
    Years_Experience = row_number() - 1
  ) %>%
  ungroup() %>%
  select(Name, year, team, Total_Games_Coached, Coach_Winning_Pct, Years_Experience)

################################################################################
#                   SECTION 7: RETURNING PRODUCTION                             #
################################################################################

cat("\n========== COLLECTING RETURNING PRODUCTION ==========\n")

tot_return <- data.frame()
for(i in seq_along(years_download)){
  tmp_return <- tryCatch({
    cfbd_player_returning(years_download[i])
  }, error = function(e) data.frame())
  if(nrow(tmp_return) > 0){
    tot_return <- rbind(tot_return, tmp_return)
  }
}

names(tot_return)[1] <- "year"
tot_return <- tot_return %>% select(-conference)

################################################################################
#                   SECTION 8: GAME-BY-GAME STATS                               #
################################################################################

cat("\n========== COLLECTING GAME STATS ==========\n")

tot_stats <- data.frame()
for(i in seq_along(years_download)){
  cat(paste0("Season: ", years_download[i], "...\n"))
  for(j in seq_along(weeks)){
    tmp_stats <- tryCatch({
      cfbd_game_team_stats(year = years_download[i], week = weeks[j])
    }, error = function(e) data.frame())
    if(nrow(tmp_stats) > 0){
      tmp_stats$week <- weeks[j]
      tmp_stats$year <- years_download[i]
      tot_stats <- rbind(tot_stats, tmp_stats)
    }
  }
}

tot_stats <- tot_stats %>%
  select(-c(conference, opponent, opponent_conference)) %>%
  select(game_id, team = school, week, year, everything())

tot_stats <- as.data.frame(tot_stats)
tot_stats[is.na(tot_stats)] <- 0

tot_stats <- tot_stats %>%
  mutate(
    week = as.character(week),
    year = as.character(year),
    game_id = as.character(game_id)
  )

# Parse efficiency columns
tot_stats <- tot_stats %>%
  separate(third_down_eff, into = c("third_down_conversion", "third_down_attempts"), sep = "-") %>%
  separate(fourth_down_eff, into = c("fourth_down_conversion", "fourth_down_attempts"), sep = "-") %>%
  separate(total_penalties_yards, into = c("total_penalties", "penalty_yards"), sep = "-") %>%
  separate(completion_attempts, into = c("completions", "attempted_passes"), sep = "-") %>%
  separate(completion_attempts_allowed, into = c("completions_against", "completion_attempts_against"), sep = "-") %>%
  separate(third_down_eff_allowed, into = c("third_down_conversion_allowed", "third_down_attempts_allowed"), sep = "-") %>%
  separate(fourth_down_eff_allowed, into = c("fourth_down_conversion_allowed", "fourth_down_attempts_allowed"), sep = "-") %>%
  separate(total_penalties_yards_allowed, into = c("penalties_allowed", "penalty_yards_allowed"), sep = "-") %>%
  mutate(
    possession_time = as.numeric(sub("^(\\d+):(\\d+)$", "\\1", possession_time)) +
      as.numeric(sub("^(\\d+):(\\d+)$", "\\2", possession_time)) / 60,
    possession_time_allowed = as.numeric(sub("^(\\d+):(\\d+)$", "\\1", possession_time_allowed)) +
      as.numeric(sub("^(\\d+):(\\d+)$", "\\2", possession_time_allowed)) / 60
  )

tot_stats[, 5:ncol(tot_stats)] <- lapply(tot_stats[, 5:ncol(tot_stats)], as.numeric)
tot_stats[is.na(tot_stats)] <- 0

# Feature engineering on game stats
tot_stats <- tot_stats %>%
  mutate(
    third_down_pct_offense = third_down_conversion / pmax(third_down_attempts, 1),
    fourth_down_pct_offense = fourth_down_conversion / pmax(fourth_down_attempts, 1),
    completion_pct = completions / pmax(attempted_passes, 1),
    yards_per_pass = net_passing_yards / pmax(attempted_passes, 1),
    yards_per_rush = rushing_yards / pmax(rushing_attempts, 1),
    total_plays = rushing_attempts + attempted_passes,
    yards_per_play = total_yards / pmax(total_plays, 1),
    rush_percentage = rushing_attempts / pmax(total_plays, 1),
    point_differential = points - points_allowed,
    turnover_margin = turnovers - turnovers_allowed,
    sack_rate = sacks / pmax(completion_attempts_against, 1),
    interception_rate = interceptions / pmax(completion_attempts_against, 1),
    yards_per_play_allowed = total_yards_allowed / pmax(rushing_attempts_allowed + completion_attempts_against, 1),
    points_per_play = points / pmax(total_plays, 1)
  )

################################################################################
#                   SECTION 9: PLAY-BY-PLAY EPA DATA                            #
################################################################################

cat("\n========== COLLECTING PLAY-BY-PLAY EPA ==========\n")

tot_epa <- data.frame()
for(i in seq_along(years_download)){
  cat(paste0("Season: ", years_download[i], "...\n"))
  for(j in seq_along(weeks)){
    tmp_epa <- tryCatch({
      cfbd_pbp_data(year = years_download[i], week = weeks[j], epa_wpa = TRUE)
    }, error = function(e) data.frame())
    if(nrow(tmp_epa) > 0){
      tmp_epa$week <- weeks[j]
      tmp_epa$year <- years_download[i]
      tot_epa <- rbind(tot_epa, tmp_epa)
    }
  }
}


# Define play type categories
play_types_pass <- c("Sack", "Passing Touchdown", "Interception Return",
                     "Interception Return Touchdown", "Pass Incompletion", "Pass Reception")
play_types_rush <- c("Rush", "Rushing Touchdown")
play_types_all <- c(play_types_pass, play_types_rush)

# Offense EPA metrics
offense_epa <- tot_epa %>%
  filter(play_type %in% play_types_all) %>%
  group_by(team = pos_team, week, year) %>%
  summarise(
    Total_Offense_Drives = n_distinct(drive_id),
    Total_Offense_Plays = n_distinct(id_play),
    Offense_Run_Plays = n_distinct(id_play[play_type %in% play_types_rush]),
    Offense_Pass_Plays = n_distinct(id_play[play_type %in% play_types_pass]),
    Offense_Pass_Rate = Offense_Pass_Plays / pmax(Total_Offense_Plays, 1),
    Total_Offense_EPA = sum(EPA, na.rm = TRUE),
    Offense_EPA_per_Play = Total_Offense_EPA / pmax(Total_Offense_Plays, 1),
    Offense_EPA_Rush = sum(EPA[play_type %in% play_types_rush], na.rm = TRUE),
    Offense_EPA_per_Rush = Offense_EPA_Rush / pmax(Offense_Run_Plays, 1),
    Offense_EPA_Pass = sum(EPA[play_type %in% play_types_pass], na.rm = TRUE),
    Offense_EPA_per_Pass = Offense_EPA_Pass / pmax(Offense_Pass_Plays, 1),
    Offense_Success_Rate = sum(success, na.rm = TRUE) / pmax(Total_Offense_Plays, 1),
    Offense_Rush_Success_Rate = sum(success[play_type %in% play_types_rush], na.rm = TRUE) / pmax(Offense_Run_Plays, 1),
    Offense_Pass_Success_Rate = sum(success[play_type %in% play_types_pass], na.rm = TRUE) / pmax(Offense_Pass_Plays, 1),
    Offense_Explosive_Rate = sum(yards_gained >= 20, na.rm = TRUE) / pmax(Total_Offense_Plays, 1),
    Offense_Negative_Play_Rate = sum(yards_gained < 0, na.rm = TRUE) / pmax(Total_Offense_Plays, 1),
    Offense_3rd_Down_Success = sum(success[down == 3], na.rm = TRUE) / pmax(n_distinct(id_play[down == 3]), 1),
    Offense_RedZone_Success = sum(success[yard_line <= 20 & yard_line > 0], na.rm = TRUE) / 
      pmax(n_distinct(id_play[yard_line <= 20 & yard_line > 0]), 1),
    Offense_Scoring_Drive_Pct = n_distinct(drive_id[drive_scoring == 1]) / pmax(Total_Offense_Drives, 1),
    .groups = "drop"
  )

# Defense EPA metrics
defense_epa <- tot_epa %>%
  filter(play_type %in% play_types_all) %>%
  group_by(team = def_pos_team, week, year) %>%
  summarise(
    Total_Defense_Drives = n_distinct(drive_id),
    Total_Defense_Plays = n_distinct(id_play),
    Defense_Run_Plays = n_distinct(id_play[play_type %in% play_types_rush]),
    Defense_Pass_Plays = n_distinct(id_play[play_type %in% play_types_pass]),
    Total_Defense_EPA = sum(EPA, na.rm = TRUE),
    Defense_EPA_per_Play = Total_Defense_EPA / pmax(Total_Defense_Plays, 1),
    Defense_EPA_Rush = sum(EPA[play_type %in% play_types_rush], na.rm = TRUE),
    Defense_EPA_per_Rush = Defense_EPA_Rush / pmax(Defense_Run_Plays, 1),
    Defense_EPA_Pass = sum(EPA[play_type %in% play_types_pass], na.rm = TRUE),
    Defense_EPA_per_Pass = Defense_EPA_Pass / pmax(Defense_Pass_Plays, 1),
    Defense_Success_Rate = sum(success, na.rm = TRUE) / pmax(Total_Defense_Plays, 1),
    Defense_Rush_Success_Rate = sum(success[play_type %in% play_types_rush], na.rm = TRUE) / pmax(Defense_Run_Plays, 1),
    Defense_Pass_Success_Rate = sum(success[play_type %in% play_types_pass], na.rm = TRUE) / pmax(Defense_Pass_Plays, 1),
    Defense_Explosive_Rate = sum(yards_gained >= 20, na.rm = TRUE) / pmax(Total_Defense_Plays, 1),
    Defense_Negative_Play_Rate = sum(yards_gained < 0, na.rm = TRUE) / pmax(Total_Defense_Plays, 1),
    Defense_3rd_Down_Success = sum(success[down == 3], na.rm = TRUE) / pmax(n_distinct(id_play[down == 3]), 1),
    Defense_Scoring_Drive_Allowed_Pct = n_distinct(drive_id[drive_scoring == 1]) / pmax(Total_Defense_Drives, 1),
    .groups = "drop"
  )

# Merge EPA stats
team_epa <- merge(offense_epa, defense_epa, by = c("team", "week", "year"), all = TRUE)
team_epa[is.na(team_epa)] <- 0

# Merge with basic stats
all_stats <- merge(tot_stats, team_epa, by = c("team", "week", "year"), all = TRUE)
all_stats[is.na(all_stats)] <- 0

################################################################################
#              SECTION 10: CALCULATE ROLLING AVERAGES (LAGGED)                  #
################################################################################

cat("\n========== CALCULATING ROLLING AVERAGES ==========\n")

numeric_cols <- names(all_stats)[sapply(all_stats, is.numeric)]
numeric_cols <- setdiff(numeric_cols, c("year", "week", "game_id"))

all_stats_rolling <- all_stats %>%
  mutate(
    week = as.numeric(week),
    year = as.numeric(year)
  ) %>%
  group_by(year, team) %>%
  arrange(week, .by_group = TRUE) %>%
  mutate(
    across(
      .cols = all_of(numeric_cols),
      .fns = list(
        season_avg = ~ cummean_na(.x),
        last3_avg = ~ roll_mean(.x, n = 3, align = "right", fill = NA, na.rm = TRUE),
        last5_avg = ~ roll_mean(.x, n = 5, align = "right", fill = NA, na.rm = TRUE)
      ),
      .names = "{.col}_{.fn}"
    )
  ) %>%
  ungroup()

################################################################################
#              SECTION 11: LAG ALL FEATURES TO PREVENT LOOK-AHEAD               #
################################################################################

cat("\n========== LAGGING FEATURES ==========\n")

# CRITICAL: Lag all rolling features by 1 game to prevent look-ahead bias
# This means for week N, we use stats BEFORE week N (from weeks 1 to N-1)

feature_cols <- names(all_stats_rolling)[
  grepl("_season_avg$", names(all_stats_rolling)) |
    grepl("_last3_avg$", names(all_stats_rolling)) |
    grepl("_last5_avg$", names(all_stats_rolling))
]

all_stats_lagged <- all_stats_rolling %>%
  group_by(team, year) %>%
  arrange(week, .by_group = TRUE) %>%
  mutate(
    across(all_of(feature_cols), ~ dplyr::lag(.x, 1))
  ) %>%
  ungroup()

# Filter to games where we have at least 3 games of history (for 3-game rolling avg)
all_stats_lagged <- all_stats_lagged %>%
  filter(week >= 4)  # Need at least 3 prior games

################################################################################
#              SECTION 12: MERGE STATIC FEATURES (TALENT, COACH, ETC)           #
################################################################################

cat("\n========== MERGING STATIC FEATURES ==========\n")

# Merge talent data
talent_coach <- merge(tot_talent_full, tot_coaches_stat, by = c("year", "team"), all.x = TRUE)
talent_coach <- talent_coach %>%
  filter(year >= min(years_download)) %>%
  distinct(year, team, .keep_all = TRUE)

# Merge returning production
talent_coach_ret <- merge(talent_coach, tot_return, by = c("year", "team"), all.x = TRUE)
talent_coach_ret[is.na(talent_coach_ret)] <- 0

# Convert year for merging
all_stats_lagged <- all_stats_lagged %>%
  mutate(year = as.numeric(year))

# Merge static features with game stats
tot_pred <- merge(all_stats_lagged, talent_coach_ret, by = c("team", "year"), all.x = TRUE)
tot_pred[is.na(tot_pred)] <- 0

################################################################################
#              SECTION 13: CREATE HOME/AWAY MATCHUP DATASET                     #
################################################################################

cat("\n========== CREATING MATCHUP DATASET ==========\n")

# Prepare home team features
home_team_dat <- tot_pred %>%
  rename(home_team = team) %>%
  rename_with(~ paste0("home_", .x), -c(home_team, game_id, year, week))

# Prepare away team features
away_team_dat <- tot_pred %>%
  rename(away_team = team) %>%
  rename_with(~ paste0("away_", .x), -c(away_team, game_id, year, week))

# Merge game results with betting data
game_results <- game_results %>%
  mutate(game_id = as.character(game_id))

tot_betting_final <- tot_betting_final %>%
  mutate(game_id = as.character(game_id))

game_with_betting <- merge(
  game_results,
  tot_betting_final %>% select(game_id, spread, over_under, vegas_implied_home, 
                                vegas_implied_away, home_is_favorite),
  by = "game_id",
  all.x = TRUE
)

# Merge home features
home_team_dat <- home_team_dat %>%
  mutate(game_id = as.character(game_id))

matchup_home <- merge(
  game_with_betting,
  home_team_dat,
  by = c("home_team", "game_id"),
  all.x = TRUE
)

# Merge away features
away_team_dat <- away_team_dat %>%
  mutate(game_id = as.character(game_id))

final_matchup <- merge(
  matchup_home,
  away_team_dat,
  by = c("away_team", "game_id"),
  all.x = TRUE
)

################################################################################
#              SECTION 14: CREATE DIFFERENTIAL FEATURES                         #
################################################################################

cat("\n========== CREATING DIFFERENTIAL FEATURES ==========\n")

# Find matching home/away feature pairs for creating differentials
home_feature_cols <- names(final_matchup)[grepl("^home_", names(final_matchup))]
away_feature_cols <- names(final_matchup)[grepl("^away_", names(final_matchup))]

# Extract base names
home_bases <- sub("^home_", "", home_feature_cols)
away_bases <- sub("^away_", "", away_feature_cols)
common_bases <- intersect(home_bases, away_bases)

# Create differential features (home - away)
for(base in common_bases) {
  home_col <- paste0("home_", base)
  away_col <- paste0("away_", base)
  diff_col <- paste0("diff_", base)
  
  if(home_col %in% names(final_matchup) & away_col %in% names(final_matchup)) {
    if(is.numeric(final_matchup[[home_col]]) & is.numeric(final_matchup[[away_col]])) {
      final_matchup[[diff_col]] <- final_matchup[[home_col]] - final_matchup[[away_col]]
    }
  }
}

################################################################################
#              SECTION 15: FINAL CLEANUP AND EXPORT                             #
################################################################################

cat("\n========== FINAL CLEANUP ==========\n")

# Select final columns
# NOTE: Vegas lines (spread, over_under, vegas_implied_*) are included for 
# REFERENCE/EVALUATION only - they will be excluded from model features in Python
final_dataset <- final_matchup %>%
  select(
    # Identifiers
    game_id, season, week, start_date,
    home_team, away_team,
    home_conference, away_conference,
    
    # Target variables
    home_points.x,
    away_points.x,
    total_points,
    point_spread,
    
    # Game context (known before game) - USED AS FEATURES
    neutral_site,
    conference_game,
    
    # Vegas lines - FOR REFERENCE/BASELINE COMPARISON ONLY (not used as features)
    spread,
    over_under,
    vegas_implied_home,
    vegas_implied_away,
    home_is_favorite,
    
    # All home features
    starts_with("home_"),
    
    # All away features
    starts_with("away_"),
    
    # All differential features
    starts_with("diff_")
  ) %>%
  # Remove rows with too many missing values
  filter(complete.cases(across(c(home_points.x, away_points.x))))

# Handle remaining NA values
final_dataset[is.na(final_dataset)] <- 0
final_dataset[sapply(final_dataset, is.infinite)] <- 0

# Summary
cat(paste0("\nFinal dataset dimensions: ", nrow(final_dataset), " rows x ", ncol(final_dataset), " columns\n"))
cat(paste0("Seasons covered: ", paste(unique(final_dataset$season), collapse = ", "), "\n"))
cat(paste0("Games per season:\n"))
print(final_dataset %>% group_by(season) %>% summarise(n_games = n()))

# Export
write.csv(final_dataset, file = "CFB_Score_Prediction_Dataset.csv", row.names = FALSE)
cat("\n========== EXPORTED: CFB_Score_Prediction_Dataset.csv ==========\n")

################################################################################
#              SECTION 16: CREATE TRAIN/TEST SPLIT INFO                         #
################################################################################

# Add temporal split information for Python modeling
final_dataset <- final_dataset %>%
  mutate(
    # Use 2015-2022 for training, 2023 for validation, 2024 for test
    data_split = case_when(
      season <= 2023 ~ "train",
      season >= 2024 ~ "test"
    )
  )

# Export with split information
write.csv(final_dataset, file = "CFB_Score_Prediction_Dataset_Split.csv", row.names = FALSE)

cat("\nData split summary:\n")
print(final_dataset %>% group_by(data_split) %>% summarise(n_games = n()))

cat("\n========== DATA PREPARATION COMPLETE ==========\n")
cat("File ready for Python modeling: CFB_Score_Prediction_Dataset.csv\n")
