# Copyright (c) 2026 Isao Kurosawa. Released under the MIT License (see LICENSE).
# SPDX-License-Identifier: MIT

"""
================================================================================
[2026-03-17] src/09_national_bias_animation.py

Purpose:
    Generate a publication-quality animated video (MP4 + fallback GIF) of the
    national seismic site bias spatial distribution, evolving month-by-month
    from 2023-04 to 2025-10.

    Each frame shows:
      - Smooth cubic-interpolated contour map of mean station bias
      - Actual station scatter dots (sized by record count)
      - Regional highlight bbox (Hokuriku-Tohoku, matching script 52)
      - Month counter and overall statistics bar
      - Color-locked colorbar across all frames for temporal comparability

    Output:
      PDF/09_national_bias_animation.mp4   (primary, H.264 via ffmpeg)
      PDF/09_national_bias_animation.gif   (fallback if ffmpeg unavailable)
      PDF/09_national_bias_frames/         (individual PNG frames, always saved)

Dependencies:
    pip install matplotlib cartopy scipy pandas numpy pillow
    ffmpeg must be installed for MP4 output:
      macOS  : brew install ffmpeg
      Ubuntu : sudo apt install ffmpeg

Script relations:
    - Shares the common station-normalisation logic
    - Shares region bbox / path config with 05_seasonal_bias_trends.py
================================================================================
"""

import os
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/batch use
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# Path configuration
# ==========================================
PROJECT_ROOT     = Path(__file__).resolve().parent.parent
CSV_DIR          = PROJECT_ROOT / "data" / "hazard_analysis" / "monthly_results"
STATION_LIST_CSV = PROJECT_ROOT / "data" / "hazard_analysis" / "station_list.csv"
SNAPSHOT_CSV     = PROJECT_ROOT / "data" / "hazard_analysis" / "snapshot_55_temp.csv"
OUTPUT_DIR       = PROJECT_ROOT / "PDF"
FRAME_DIR        = OUTPUT_DIR / "09_national_bias_frames"

# ==========================================
# Analysis parameters
# ==========================================
START_MONTH = "2023-04"
END_MONTH   = "2025-10"

# Japan bounding box
LON_MIN, LON_MAX = 128.0, 146.0
LAT_MIN, LAT_MAX = 30.0,  46.0

# Interpolation grid resolution (higher = smoother but slower)
GRID_RES = 300  # 300j × 300j grid points

# Colormap settings (fixed across all frames for comparability)
BIAS_VMIN   = -0.4
BIAS_VMAX   =  0.4
CMAP        = "RdBu_r"
CONTOUR_LEVELS = np.linspace(BIAS_VMIN, BIAS_VMAX, 25)

# Regional highlight (Hokuriku-Tohoku, same as script 52)
REGION_LAT = (36.0, 41.0)
REGION_LON = (136.0, 142.0)
REGION_NAME = "Hokuriku-Tohoku"

# Notable events {month: (label, marker_lon, marker_lat)}
NOTABLE_EVENTS = {
    "2024-01": ("Noto EQ Mw7.5", 137.2, 37.5),
}

# Animation settings
FPS         = 2     # frames per second (slow enough to read each month)
DPI         = 150   # output DPI
INTERVAL_MS = 700   # ms per frame in animation writer
# ==========================================


# ──────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────

def load_station_list() -> pd.DataFrame:
    """
    Load station metadata with snapshot guard.
    Normalizes 'N.WNNH' -> 'WNNH' to match monthly CSV station keys.
    (Same logic as scripts 52 and 54.)
    """
    if not STATION_LIST_CSV.exists():
        raise FileNotFoundError(f"Station list not found: {STATION_LIST_CSV}")
    shutil.copy2(STATION_LIST_CSV, SNAPSHOT_CSV)
    df = pd.read_csv(SNAPSHOT_CSV)
    df['station'] = df['name'].apply(
        lambda x: x.split('.')[-1] if '.' in str(x) else str(x)
    )
    return df


def get_target_files() -> list:
    """Return sorted monthly CSV paths within [START_MONTH, END_MONTH]."""
    return [
        f for f in sorted(CSV_DIR.glob("20*.csv"))
        if START_MONTH <= f.stem <= END_MONTH
    ]


def load_all_monthly_data(files: list, st_list: pd.DataFrame) -> dict:
    """
    Load and preprocess all monthly CSVs.
    Returns dict: {month_str -> DataFrame with columns
                   [station, latitude, longitude, mean_bias, record_count]}
    """
    monthly_data = {}
    print(f"[09] Loading {len(files)} monthly files...")

    for f in files:
        month = f.stem
        try:
            df = pd.read_csv(f)
            df = pd.merge(df, st_list[['station', 'latitude', 'longitude']],
                          on='station', how='inner')
            if df.empty:
                print(f"  [warn] {month}: merge empty.")
                continue

            df['bias'] = df['actual'] - df['pred']
            # Aggregate to station level (mean bias per station per month)
            agg = (df.groupby('station')
                     .agg(latitude=('latitude',  'first'),
                          longitude=('longitude', 'first'),
                          mean_bias=('bias',      'mean'),
                          record_count=('bias',   'count'))
                     .reset_index())
            monthly_data[month] = agg
            print(f"  [ok] {month}: {len(agg)} stations, "
                  f"mean_bias={agg['mean_bias'].mean():.4f}")
        except Exception as e:
            print(f"  [error] {month}: {e}")

    print(f"[09] Loaded {len(monthly_data)} months successfully.")
    return monthly_data


# ──────────────────────────────────────────
# Interpolation
# ──────────────────────────────────────────

def interpolate_month(plot_df: pd.DataFrame):
    """
    Perform cubic spatial interpolation of mean_bias onto Japan grid.
    Returns (grid_x, grid_y, grid_z) where grid_z may contain NaN outside
    the convex hull of station points.
    """
    grid_x, grid_y = np.mgrid[
        LON_MIN:LON_MAX:complex(0, GRID_RES),
        LAT_MIN:LAT_MAX:complex(0, GRID_RES)
    ]
    points = plot_df[['longitude', 'latitude']].values
    values = plot_df['mean_bias'].values

    # Cubic for smooth gradients; fall back to linear if cubic fails
    try:
        grid_z = griddata(points, values, (grid_x, grid_y), method='cubic')
    except Exception:
        grid_z = griddata(points, values, (grid_x, grid_y), method='linear')

    return grid_x, grid_y, grid_z


# ──────────────────────────────────────────
# Single-frame renderer
# ──────────────────────────────────────────

def draw_frame(ax, month: str, plot_df: pd.DataFrame,
               grid_x, grid_y, grid_z,
               global_stats: dict):
    """
    Draw one animation frame onto ax (Cartopy PlateCarree axes).
    Clears previous content before drawing.
    """
    ax.clear()

    # ── Map extent and features ──
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN,     facecolor='#d6eaf8', zorder=1)
    ax.add_feature(cfeature.LAND,      facecolor='#f5f5f0', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor='#555', zorder=4)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.4, edgecolor='#888',
                   linestyle=':', zorder=4)
    ax.add_feature(cfeature.LAKES,     alpha=0.4, zorder=4)
    ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                 alpha=0.5, linestyle='--', zorder=3,
                 xlocs=range(128, 148, 4), ylocs=range(30, 47, 4))

    # ── Contour fill ──
    if grid_z is not None and not np.all(np.isnan(grid_z)):
        cf = ax.contourf(
            grid_x, grid_y, grid_z,
            levels=CONTOUR_LEVELS,
            cmap=CMAP,
            vmin=BIAS_VMIN, vmax=BIAS_VMAX,
            extend='both',
            transform=ccrs.PlateCarree(),
            zorder=2, alpha=0.82
        )
        # Contour lines (thin)
        ax.contour(
            grid_x, grid_y, grid_z,
            levels=CONTOUR_LEVELS[::4],
            colors='k', linewidths=0.25, alpha=0.25,
            transform=ccrs.PlateCarree(), zorder=3
        )
    else:
        cf = None

    # ── Station scatter (size ∝ record count) ──
    sizes = np.clip(plot_df['record_count'] / plot_df['record_count'].max() * 40, 2, 40)
    sc = ax.scatter(
        plot_df['longitude'], plot_df['latitude'],
        c=plot_df['mean_bias'], cmap=CMAP,
        vmin=BIAS_VMIN, vmax=BIAS_VMAX,
        s=sizes, linewidths=0.3, edgecolors='k',
        transform=ccrs.PlateCarree(), zorder=5, alpha=0.85
    )

    # ── Regional highlight (Hokuriku-Tohoku) ──
    import matplotlib.patches as mpatches
    rect = mpatches.FancyArrowPatch  # just using Rectangle
    from matplotlib.patches import Rectangle
    rect = Rectangle(
        (REGION_LON[0], REGION_LAT[0]),
        REGION_LON[1] - REGION_LON[0],
        REGION_LAT[1] - REGION_LAT[0],
        linewidth=1.8, edgecolor='#f39c12', facecolor='none',
        linestyle='--', transform=ccrs.PlateCarree(), zorder=6
    )
    ax.add_patch(rect)
    ax.text(REGION_LON[0] + 0.2, REGION_LAT[1] + 0.15,
            REGION_NAME, fontsize=7, color='#e67e22',
            transform=ccrs.PlateCarree(), zorder=7,
            path_effects=[pe.withStroke(linewidth=2, foreground='white')])

    # ── Notable event marker ──
    if month in NOTABLE_EVENTS:
        label, elon, elat = NOTABLE_EVENTS[month]
        ax.plot(elon, elat, marker='*', markersize=16,
                color='#8e44ad', transform=ccrs.PlateCarree(),
                zorder=8, markeredgecolor='white', markeredgewidth=0.8)
        ax.text(elon + 0.5, elat + 0.3, label, fontsize=8,
                color='#8e44ad', fontweight='bold',
                transform=ccrs.PlateCarree(), zorder=8,
                path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])

    # ── Month label (top-left) ──
    ax.text(0.02, 0.97, month,
            transform=ax.transAxes, fontsize=20, fontweight='bold',
            va='top', ha='left', color='#2c3e50',
            path_effects=[pe.withStroke(linewidth=3, foreground='white')],
            zorder=9)

    # ── Stats annotation (bottom) ──
    n_st   = len(plot_df)
    m_bias = plot_df['mean_bias'].mean()
    n_rec  = plot_df['record_count'].sum()
    stats_txt = (f"Stations: {n_st}  |  "
                 f"Mean Bias: {m_bias:+.3f} log₁₀  |  "
                 f"Records: {n_rec:,}")
    ax.text(0.5, 0.01, stats_txt,
            transform=ax.transAxes, fontsize=8.5,
            va='bottom', ha='center', color='#2c3e50',
            path_effects=[pe.withStroke(linewidth=2.5, foreground='white')],
            zorder=9)

    return cf, sc


# ──────────────────────────────────────────
# Frame saving (PNG)
# ──────────────────────────────────────────

def save_all_frames(monthly_data: dict) -> list:
    """
    Pre-render and save all frames as PNG to FRAME_DIR.
    Returns list of saved frame paths (sorted by month).
    """
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    months = sorted(monthly_data.keys())

    # Compute global stats for progress bar reference
    all_biases = pd.concat(monthly_data.values())['mean_bias']
    global_stats = {'vmin': all_biases.min(), 'vmax': all_biases.max(),
                    'overall_mean': all_biases.mean()}
    print(f"[09] Global bias range: {global_stats['vmin']:.3f} – "
          f"{global_stats['vmax']:.3f} log₁₀")

    print(f"[09] Rendering {len(months)} frames...")
    for i, month in enumerate(months):
        plot_df = monthly_data[month]
        grid_x, grid_y, grid_z = interpolate_month(plot_df)

        fig = plt.figure(figsize=(12, 11))
        ax  = plt.axes(projection=ccrs.PlateCarree())

        cf, sc = draw_frame(ax, month, plot_df, grid_x, grid_y, grid_z,
                            global_stats)

        # Colorbar (shared scale)
        if cf is not None:
            cbar = plt.colorbar(cf, ax=ax, orientation='vertical',
                                pad=0.03, aspect=35, shrink=0.85,
                                extend='both')
            cbar.set_label("Mean Site Bias  (Actual − Predicted)  [log₁₀]",
                           fontsize=10)
            cbar.ax.tick_params(labelsize=9)
        else:
            plt.colorbar(sc, ax=ax, orientation='vertical',
                         pad=0.03, aspect=35, shrink=0.85)

        # Master title
        ax.set_title(
            "National Seismic Site Bias Distribution\n"
            f"Monthly Animation  ({START_MONTH} → {END_MONTH})",
            fontsize=13, pad=8
        )

        # Progress indicator
        progress = f"Frame {i+1}/{len(months)}"
        ax.text(0.98, 0.97, progress,
                transform=ax.transAxes, fontsize=7,
                va='top', ha='right', color='gray')

        frame_path = FRAME_DIR / f"frame_{i:03d}_{month}.png"
        fig.savefig(frame_path, dpi=DPI, bbox_inches='tight',
                    facecolor='white')
        plt.close(fig)
        frame_paths.append(frame_path)
        print(f"  [frame {i+1:02d}/{len(months)}] {month} saved.")

    print(f"[09] All frames saved to: {FRAME_DIR}")
    return frame_paths


# ──────────────────────────────────────────
# MP4 assembly
# ──────────────────────────────────────────

def assemble_mp4(frame_paths: list) -> Path | None:
    """
    Assemble PNG frames into MP4 using matplotlib's FFMpegWriter.
    Returns output path or None if ffmpeg unavailable.
    """
    try:
        writer = animation.FFMpegWriter(fps=FPS, bitrate=2500,
                                        metadata={'title': 'National Bias Animation'})
    except Exception as e:
        print(f"[09] FFmpeg not available: {e}")
        return None

    out_path = OUTPUT_DIR / "09_national_bias_animation.mp4"

    # Create a dummy figure to drive the writer
    fig_dummy = plt.figure(figsize=(12, 11))
    ax_dummy  = plt.axes(projection=ccrs.PlateCarree())

    print("[09] Assembling MP4 from frames...")
    try:
        with writer.saving(fig_dummy, str(out_path), dpi=DPI):
            for fp in frame_paths:
                img = plt.imread(str(fp))
                ax_dummy.clear()
                ax_dummy.imshow(img, aspect='auto',
                                extent=[LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
                                transform=ccrs.PlateCarree())
                writer.grab_frame()
        plt.close(fig_dummy)
        print(f"[09] MP4 saved → {out_path}")
        return out_path
    except Exception as e:
        plt.close(fig_dummy)
        print(f"[09] MP4 assembly failed: {e}")
        return None


def assemble_mp4_via_ffmpeg_cli(frame_paths: list) -> Path | None:
    """
    Alternative: use ffmpeg CLI directly (more reliable than matplotlib writer).
    Requires ffmpeg in PATH.
    """
    import subprocess
    out_path = OUTPUT_DIR / "09_national_bias_animation.mp4"

    # Write frame list file
    list_file = FRAME_DIR / "frames.txt"
    with open(list_file, 'w') as fh:
        for fp in frame_paths:
            fh.write(f"file '{fp.resolve()}'\n")
            fh.write(f"duration {1/FPS:.4f}\n")
        # repeat last frame
        fh.write(f"file '{frame_paths[-1].resolve()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-vf", f"scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print(f"[09] MP4 saved (ffmpeg CLI) → {out_path}")
            return out_path
        else:
            print(f"[09] ffmpeg CLI error:\n{result.stderr[-500:]}")
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"[09] ffmpeg CLI unavailable: {e}")
        return None


# ──────────────────────────────────────────
# GIF fallback assembly
# ──────────────────────────────────────────

def assemble_gif(frame_paths: list) -> Path:
    """
    Assemble PNG frames into an animated GIF using Pillow.
    Always available as fallback when ffmpeg is missing.
    """
    from PIL import Image
    out_path = OUTPUT_DIR / "09_national_bias_animation.gif"

    print("[09] Assembling GIF (Pillow fallback)...")
    imgs = []
    for fp in frame_paths:
        img = Image.open(fp).convert("RGB")
        # Resize to keep GIF manageable
        w, h = img.size
        img = img.resize((w // 2, h // 2), Image.LANCZOS)
        imgs.append(img)

    imgs[0].save(
        out_path,
        save_all=True,
        append_images=imgs[1:],
        loop=0,
        duration=int(1000 / FPS),
        optimize=True
    )
    print(f"[09] GIF saved → {out_path}")
    return out_path


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = get_target_files()
    if not files:
        print(f"[09] No CSV files for {START_MONTH}–{END_MONTH} in {CSV_DIR}")
        return

    try:
        st_list = load_station_list()
        print(f"[09] Station list: {len(st_list)} stations")

        monthly_data = load_all_monthly_data(files, st_list)
        if not monthly_data:
            print("[09] No data loaded. Aborting.")
            return

        # Step 1: Save individual PNG frames
        frame_paths = save_all_frames(monthly_data)

        # Step 2: Try ffmpeg CLI first (best quality), then matplotlib, then GIF
        mp4_path = assemble_mp4_via_ffmpeg_cli(frame_paths)
        if mp4_path is None:
            mp4_path = assemble_mp4(frame_paths)
        if mp4_path is None:
            print("[09] Falling back to GIF output.")
            assemble_gif(frame_paths)
        else:
            # Also save GIF as supplementary output
            assemble_gif(frame_paths)

        # Summary
        print("\n[09] ===== Output Summary =====")
        print(f"  Months animated : {len(monthly_data)}")
        print(f"  PNG frames      : {FRAME_DIR}")
        mp4 = OUTPUT_DIR / "09_national_bias_animation.mp4"
        gif = OUTPUT_DIR / "09_national_bias_animation.gif"
        if mp4.exists(): print(f"  MP4 video       : {mp4}")
        if gif.exists(): print(f"  GIF animation   : {gif}")

    finally:
        if SNAPSHOT_CSV.exists():
            SNAPSHOT_CSV.unlink()


if __name__ == "__main__":
    main()
