# Player possession viewer

From the repository root:

```sh
uv sync --extra viewer
uv run --extra viewer streamlit run apps/possession_viewer.py
```

Set **Data directory** in the sidebar to the folder containing `analysis/`,
`processed/`, `curated/`, and `integrated/`. It defaults to this repository's
`data/` folder, but you can use data stored elsewhere, for example
`/Volumes/SoccerData` or `~/soccer-data`. Select the data folder itself,
rather than its parent repository folder. File schemas and subfolder names
must still match the pipeline outputs listed below.

Relative paths are resolved from the working directory where Streamlit was
launched. Changing the field loads that directory's catalogue and tracking
data; cached selections are separated by their resolved paths. If the folder
or required files are missing, the app displays an error. A blank field asks
you to enter a directory.

Select **Player Name**, **Opponent Team**, and a possession. Use Play/Pause,
the previous/next frame buttons, the frame slider, and playback speed.
Each possession option includes tempo in m/s and **Measured duration** in
seconds, both rounded to two decimal places. Measured duration is
`elapsed_frames / frame_rate`: the time contributing to the tempo
calculation. It can differ from the full start-to-end frame duration.
Missing or invalid metrics display as unavailable.
Every available tracking frame is included; gaps retain their elapsed time.
Download a standalone interactive HTML file to share or reopen offline.
The frame status line also shows **Possession ball-speed tempo** in m/s,
rounded to two decimal places. It uses `ball_speed_tempo_player` from the
possession summary and stays constant during playback. Missing or invalid
values show as unavailable.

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
# from the selected row returned by load_possession_index(data_dir).
frames = load_possession_frames(match_path, possession_id)
html = visualize_player_possession(
    frames,
    shirt_number=shirt_number,
    home_team=home_team,
    frame_rate=frame_rate,
)
HTML(html)
```

Required existing pipeline outputs, relative to **Data directory**:

- `analysis/player_possessions.parquet` (all spells, not the model subset)
- `processed/gradient_sports/events/*.parquet`
- `curated/gradient_sports/metadata_lookup/player_game_lookup.parquet`
- `integrated/gradient_sports/<game_id>.parquet`

For direct Python use, `load_possession_index(data_dir)` takes this same data
directory. It previously took the repository root; update direct calls to
pass the `data/` folder instead. `load_possession_frames()` still takes the
full path to a single integrated match file.

Only matches with local integrated tracking files are offered. The viewer
reuses production possession gap filling and synthetic pass endpoints before
selecting a spell, without writing or modifying pipeline outputs. Catalogue
and tracking selections are cached for five minutes; **Refresh data** reloads
them after a pipeline run.
