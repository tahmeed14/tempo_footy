"""Create features from Gradient Sports event data."""

import polars as pl

from tempoctrl.gradient_sports.event_eligibility import (
    disallowed_event_expression,
)


# GAME STATE FEATURES
def create_team_scores(df_in: pl.DataFrame) -> pl.DataFrame:
    """Compute cumulative home and away scores for each event.

    Calculate running scores independently within each game in
    ``event_number`` order. Preserve the input rows and their order.

    Args:
        df_in: Event data containing ``gameid``, ``event_number``, and
            ``ge_outtype``.

    Returns:
        All input events with cumulative home and away score columns.

    """
    score_expressions = [
        pl.when(pl.col("ge_outtype") == team_code)
        .then(1)
        .otherwise(0)
        .cum_sum()
        .over("gameid", order_by="event_number")
        .alias(score_column)
        for team_code, score_column in (
            ("H", "home_score"),
            ("A", "away_score"),
        )
    ]

    return df_in.with_columns(score_expressions)


def create_match_scores(df_in: pl.DataFrame) -> pl.DataFrame:
    """Calculate game state from the in-possession team's perspective.

    Calculate the goal difference for the in-possession team, then label
    that team as winning, drawing, or losing. Rows without a home-team
    indicator retain null values for both game-state columns.
    Accept Boolean and entirely Null-typed home-team columns.

    Gradient Sports uses homeTeam to specify which team is associated
    with the possession event. The game-state columns are computed from
    the perspective of the in-possession team, so the home-team
    indicator is used to determine whether the home or away score should
    be used to calculate the goal difference.

    Args:
        df_in: Event data containing ``home_score``, ``away_score``, and
            ``ge_hometeam``.

    Returns:
        Event data with ``game_state_goal_diff`` and ``game_state``
        columns.

    """
    home_goal_difference = pl.col("home_score") - pl.col("away_score")
    home_team = pl.col("ge_hometeam").cast(pl.Boolean)
    goal_difference = (
        pl.when(home_team)
        .then(home_goal_difference)
        .when(~home_team)
        .then(-home_goal_difference)
        .otherwise(None)
    )

    return df_in.with_columns(
        goal_difference.alias("game_state_goal_diff")
    ).with_columns(
        pl.when(pl.col("game_state_goal_diff") > 0)
        .then(pl.lit("Winning"))
        .when(pl.col("game_state_goal_diff") == 0)
        .then(pl.lit("Drawing"))
        .when(pl.col("game_state_goal_diff") < 0)
        .then(pl.lit("Losing"))
        .otherwise(None)
        .alias("game_state")
    )


def add_game_state_features(df_in: pl.DataFrame) -> pl.DataFrame:
    """Add team score and game-state context to an events DataFrame.

    Calls `create_team_scores` and then `create_match_scores` to attach
    running scores and game-state labels to each event.

    Args:
        df_in: Event data game state variables.

    Returns:
        Event data with game state variables added.

    """
    return create_match_scores(create_team_scores(df_in))


# Possession Player Features
def create_num_challenges(df_in: pl.DataFrame) -> pl.DataFrame:
    """Count challenges per match and identified player possession.

    Count across game events within each player possession. Rows with a
    null player-possession ID retain a null count because their
    possession is unknown. Preserve every input row and its order.
    """
    return df_in.with_columns(
        pl.when(pl.col("match_team_player_possession_id").is_not_null())
        .then(
            (
                pl.col("pe_possessioneventtype").eq("CH")
                & ~disallowed_event_expression(df_in)
            )
            .sum()
            .over("gameid", "match_team_player_possession_id")
        )
        .otherwise(None)
        .alias("defender_num_challenges"),
    )


def create_pass_outcome(df_in: pl.DataFrame) -> pl.DataFrame:
    """Identify successful passes and crosses in each event."""
    return df_in.with_columns(
        pl.when(
            pl.col("pe_possessioneventtype").is_in(["PA", "CR"])
            & ~disallowed_event_expression(df_in)
        )
        .then(
            pl.coalesce(["pe_passoutcometype", "pe_crossoutcometype"]) == "C"
        )
        .otherwise(None)
        .alias("successful_pass_or_cross"),
    ).select(pl.exclude("pe_passoutcometype", "pe_crossoutcometype"))


def add_possession_player_features(df_in: pl.DataFrame) -> pl.DataFrame:
    """Add player-possession context features."""
    return df_in.pipe(create_num_challenges).pipe(create_pass_outcome)


def features_events(df_in: pl.DataFrame) -> pl.DataFrame:
    """Add all derived event features."""
    return df_in.pipe(add_game_state_features).pipe(
        add_possession_player_features
    )
