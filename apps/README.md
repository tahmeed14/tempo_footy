# Player possession viewer

From the repository root:

```sh
uv sync --extra viewer
uv run --extra viewer streamlit run apps/possession_viewer.py
```

Select **Player Name**, **Opponent Team**, and a possession. Use Play/Pause,
the previous/next frame buttons, the frame slider, and playback speed.
Every available tracking frame is included; gaps retain their elapsed time.
Download a standalone interactive HTML file to share or reopen offline.

Orange identifies the selected player by their match roster shirt number and
home/away team. Teammates are blue, opponents red, and the ball white. Orange
stays on the selected player through pass flight and the shared receiver
endpoint. It does not imply physical ball contact in every frame. Estimated
positions are included by default and can be hidden. Missing positions are
omitted and reported in the viewer status. The pitch uses provider coordinates
in meters and is not rotated to a common attacking direction.

The Streamlit entry point lives in `apps/`. Reusable rendering functions
live in `tempoctrl.visualize.player_possession`; Gradient Sports data
loaders live in `tempoctrl.gradient_sports.viewer_data`:

```python
from IPython.display import HTML
from tempoctrl.gradient_sports.viewer_data import load_possession_frames
from tempoctrl.visualize.player_possession import (
    visualize_player_possession,
)

# Use the match, possession ID, roster shirt number, team side, and FPS
# from the selected row returned by load_possession_index(repo_root).
frames = load_possession_frames(match_path, possession_id)
html = visualize_player_possession(
    frames,
    shirt_number=shirt_number,
    home_team=home_team,
    frame_rate=frame_rate,
)
HTML(html)
```

Required existing pipeline outputs:

- `data/analysis/player_possessions.parquet` (all spells, not the model subset)
- `data/processed/gradient_sports/events/*.parquet`
- `data/curated/gradient_sports/metadata_lookup/player_game_lookup.parquet`
- `data/integrated/gradient_sports/<game_id>.parquet`

Only matches with local integrated tracking files are offered. The viewer
reuses production possession gap filling and synthetic pass endpoints before
selecting a spell, without writing or modifying pipeline outputs. Catalogue
and tracking selections are cached for five minutes; **Refresh data** reloads
them after a pipeline run.
